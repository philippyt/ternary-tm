#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <string>
#include <vector>
#include "utm_bench_diag.hpp"
#include "utm_datasets.hpp"
#include "utm_layered_model.hpp"
#include "utm_model.hpp"
#include "utm_sparse_tm.hpp"

using namespace utm;

static void save_score_table(const std::string& path, int N, int n_cls, const std::vector<int32_t>& scores) {
    std::ofstream os(path, std::ios::binary);
    if (!os) throw std::runtime_error("Cannot write score table: " + path);
    int32_t hdr[2] = {N, n_cls};
    os.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    os.write(reinterpret_cast<const char*>(scores.data()), scores.size() * sizeof(int32_t));
}

static int run_merge_scores(const std::string& test_path, bool is_sparse, int val_split,
                            const std::string& train_path,
                            const std::vector<std::string>& score_paths) {
    std::vector<int> labels;
    int n_cls = 0;
    if (val_split > 0 && !train_path.empty()) {
        if (is_sparse) {
            auto tr = SparseDataset::load_utms(train_path);
            n_cls = tr.num_classes;
            labels.assign(tr.labels.end() - val_split, tr.labels.end());
        } else {
            auto tr = ImageDataset::load_utmi(train_path);
            n_cls = tr.num_classes;
            for (int i = static_cast<int>(tr.items.size()) - val_split; i < static_cast<int>(tr.items.size()); ++i)
                labels.push_back(tr.items[i].label);
        }
    } else {
        if (is_sparse) {
            auto te = SparseDataset::load_utms(test_path);
            n_cls = te.num_classes;
            labels.assign(te.labels.begin(), te.labels.end());
        } else {
            auto te = ImageDataset::load_utmi(test_path);
            n_cls = te.num_classes;
            for (const auto& it : te.items) labels.push_back(it.label);
        }
    }

    const int N = static_cast<int>(labels.size());
    std::vector<std::vector<int32_t>> tables(score_paths.size());
    std::vector<int64_t> spans(score_paths.size(), 1);
    for (size_t m = 0; m < score_paths.size(); ++m) {
        std::ifstream is(score_paths[m], std::ios::binary);
        if (!is) throw std::runtime_error("Cannot open score table: " + score_paths[m]);
        int32_t hdr[2] = {0, 0};
        is.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        int sn = hdr[0], sc = hdr[1];
        if (sn != N || sc != n_cls) throw std::runtime_error("Shape mismatch in score table: " + score_paths[m]);
        tables[m].resize(static_cast<size_t>(sn) * sc);
        is.read(reinterpret_cast<char*>(tables[m].data()), tables[m].size() * sizeof(int32_t));
        int ok = 0;
        int64_t sp_sum = 0;
        for (int i = 0; i < N; ++i) {
            const int32_t* r = tables[m].data() + static_cast<size_t>(i) * n_cls;
            int by = 0; int32_t mn = r[0], mx = r[0];
            for (int y = 0; y < n_cls; ++y) {
                if (r[y] > r[by]) by = y;
                if (r[y] < mn) mn = r[y];
                if (r[y] > mx) mx = r[y];
            }
            sp_sum += static_cast<int64_t>(mx - mn);
            if (by == labels[i]) ++ok;
        }
        spans[m] = std::max<int64_t>(1, sp_sum / std::max(1, N));
        std::cout << "  [" << score_paths[m] << "] solo=" << std::fixed << std::setprecision(2)
                  << (100.0 * ok / N) << "% (span=" << spans[m] << ")\n";
    }

    int ok_raw = 0, ok_norm = 0, top2 = 0, top5 = 0;
    std::vector<int64_t> rsum(n_cls), nsum(n_cls);
    std::vector<int> ord(n_cls);
    for (int i = 0; i < N; ++i) {
        std::fill(rsum.begin(), rsum.end(), 0);
        std::fill(nsum.begin(), nsum.end(), 0);
        for (size_t m = 0; m < tables.size(); ++m) {
            const int32_t* r = tables[m].data() + static_cast<size_t>(i) * n_cls;
            for (int y = 0; y < n_cls; ++y) {
                rsum[y] += r[y];
                nsum[y] += (static_cast<int64_t>(r[y]) * 1024LL) / spans[m];
            }
        }
        int br = 0;
        for (int y = 1; y < n_cls; ++y) if (rsum[y] > rsum[br]) br = y;
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return nsum[a] > nsum[b]; });
        if (br == labels[i]) ++ok_raw;
        if (ord[0] == labels[i]) ++ok_norm;
        for (int k = 0; k < std::min(2, n_cls); ++k) if (ord[k] == labels[i]) { ++top2; break; }
        for (int k = 0; k < std::min(5, n_cls); ++k) if (ord[k] == labels[i]) { ++top5; break; }
    }
    std::cout << "Pure-Integer Composite (" << tables.size() << " models, N=" << N << "):\n"
              << "  Direct int-sum Top-1 : " << std::fixed << std::setprecision(2) << (100.0 * ok_raw / N) << "%\n"
              << "  Span-balanced Top-1  : " << (100.0 * ok_norm / N) << "%\n"
              << "  Top-2 / Top-5        : " << (100.0 * top2 / N) << "% / " << (100.0 * top5 / N) << "%\n";
    return 0;
}

int main(int argc, char** argv) {
    std::string task = "vision"; // vision | sparse
    std::string train_path, test_path;
    std::string preset = "base"; // tiny | small | base | large
    std::string save_path, save_tr_path, load_path, save_scores_path;
    std::string save_scores_1x_path, save_val_scores_1x_path, save_val_scores_path;
    std::string curve_csv_path, diag_json_path, rules_json_path, bench_json_path;
    std::vector<std::string> merge_paths;

    int val_split = 0;
    double train_frac = 1.0;
    int final_only = 0; // 1 = strict pre-fixed final round (no peak picking), evaluates val AND test separately
    int epochs = 10;
    int jr_epochs = 4;
    int recycle_ep = 0;
    int threads = 8;
    uint64_t seed = 42;

    // Vision knobs
    int allow_flip = -1; // -1 = auto (0 for grayscale, 1 for RGB; override explicitly for F-MNIST!)
    int max_shift = 2;
    int max_deg = 8;
    int allow_jitter = -1;
    int cutout = 5;
    int tta_views = 1;
    int t_margin_ov = -1;
    int s_den_ov = -1;
    int max_inc_ov = -1;
    int drop_den_ov = -1;
    int neg_hard_ov = -1;
    int subspace_ov = 1;
    int view_mode = 0;
    int dense_k5 = 0;
    int jt_margin_ov = -1;
    int w_max_jr = 1024;
    int p_den_jr = 3;
    int jr_swa_mode = 0;  // 0 = warm Q4 EMA (alpha=1/8); 1 = reset to exact equal-weight SWA over JR
    int jr_drop_den = 0;  // 0 = off during JR; e.g. 8 = drop 1/8 clauses during JR
    int jr_tm_mode = 0;   // 0 = legacy margin JR; 1 = pure Tsetlin stochastic ±1 feedback JR
    int eval_tta_jr = 0;  // If >0, also log TTA every N JR epochs (for validation round-count tuning!)
    int bit_max_mis = -1; // -1 = bit-exact CSA graded; 0..3 = Two-Stage Bit-Parallel bounded-mismatch Kleene!
    int batch_ov = 0;     // 0 = auto (threads * 4)
    int comb_tr_ep = 0;   // Epoch to enable combined-vote TR feedback (0 = off; e.g. 5 = warm up Ep 1..4)
    int comb_tr_pct = 75; // Combined-vote blend % during combined TR (100 = pure combined, 75 = 75% comb + 25% head)
    int comb_tr_mult = 5; // T_comb = cfg.T_margin * comb_tr_mult
    int clauses_ov = -1; // For sparse task OR scaling vision heads

    // Sparse knobs
    int sp_grade_cap = 16;
    int sp_min_match = 1;
    int sp_fdrop_den = 8;
    int sp_wmax = 128;

    // Layered whitened ternary knobs
    int l1_p1 = 4, l1_m1 = 128;
    int l1_p2 = 6, l1_m2 = 0;
    int l1_tau = 115;
    double l1_eps = 0.1;
    int l1_mis = 2;
    int l1_max_inc = 24;
    int l1_iters = 300000;
    int l1_pos_pct = 22;
    int l1_neg_pct = 43;
    int use_skip = 1;
    int skip_scale = 2;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--task" && i + 1 < argc) task = argv[++i];
        else if (a == "--train" && i + 1 < argc) train_path = argv[++i];
        else if (a == "--test" && i + 1 < argc) test_path = argv[++i];
        else if (a == "--preset" && i + 1 < argc) preset = argv[++i];
        else if (a == "--save" && i + 1 < argc) save_path = argv[++i];
        else if (a == "--save-tr" && i + 1 < argc) save_tr_path = argv[++i];
        else if (a == "--load" && i + 1 < argc) load_path = argv[++i];
        else if (a == "--save-scores" && i + 1 < argc) save_scores_path = argv[++i];
        else if (a == "--save-scores-1x" && i + 1 < argc) save_scores_1x_path = argv[++i];
        else if (a == "--save-val-scores-1x" && i + 1 < argc) save_val_scores_1x_path = argv[++i];
        else if (a == "--save-val-scores" && i + 1 < argc) save_val_scores_path = argv[++i];
        else if (a == "--curve-csv" && i + 1 < argc) curve_csv_path = argv[++i];
        else if (a == "--diag" && i + 1 < argc) diag_json_path = argv[++i];
        else if (a == "--dump-rules" && i + 1 < argc) rules_json_path = argv[++i];
        else if (a == "--bench-json" && i + 1 < argc) bench_json_path = argv[++i];
        else if (a == "--merge-scores") {
            while (i + 1 < argc && argv[i + 1][0] != '-') merge_paths.push_back(argv[++i]);
        }
        else if (a == "--val-split" && i + 1 < argc) val_split = std::stoi(argv[++i]);
        else if (a == "--train-frac" && i + 1 < argc) train_frac = std::stod(argv[++i]);
        else if (a == "--final-only" && i + 1 < argc) final_only = std::stoi(argv[++i]);
        else if (a == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (a == "--jr-epochs" && i + 1 < argc) jr_epochs = std::stoi(argv[++i]);
        else if (a == "--recycle-ep" && i + 1 < argc) recycle_ep = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--flip" && i + 1 < argc) allow_flip = std::stoi(argv[++i]);
        else if (a == "--max-shift" && i + 1 < argc) max_shift = std::stoi(argv[++i]);
        else if (a == "--max-deg" && i + 1 < argc) max_deg = std::stoi(argv[++i]);
        else if (a == "--jitter" && i + 1 < argc) allow_jitter = std::stoi(argv[++i]);
        else if (a == "--cutout" && i + 1 < argc) cutout = std::stoi(argv[++i]);
        else if (a == "--tta" && i + 1 < argc) tta_views = std::stoi(argv[++i]);
        else if (a == "--T" && i + 1 < argc) t_margin_ov = std::stoi(argv[++i]);
        else if (a == "--S" && i + 1 < argc) s_den_ov = std::stoi(argv[++i]);
        else if (a == "--max-inc" && i + 1 < argc) max_inc_ov = std::stoi(argv[++i]);
        else if (a == "--drop-den" && i + 1 < argc) drop_den_ov = std::stoi(argv[++i]);
        else if (a == "--neg-hard" && i + 1 < argc) neg_hard_ov = std::stoi(argv[++i]);
        else if (a == "--subspace" && i + 1 < argc) subspace_ov = std::stoi(argv[++i]);
        else if (a == "--view" && i + 1 < argc) view_mode = std::stoi(argv[++i]);
        else if (a == "--k5" && i + 1 < argc) dense_k5 = std::stoi(argv[++i]);
        else if (a == "--jt-margin" && i + 1 < argc) jt_margin_ov = std::stoi(argv[++i]);
        else if (a == "--w-max-jr" && i + 1 < argc) w_max_jr = std::stoi(argv[++i]);
        else if (a == "--p-den-jr" && i + 1 < argc) p_den_jr = std::stoi(argv[++i]);
        else if (a == "--jr-swa-mode" && i + 1 < argc) jr_swa_mode = std::stoi(argv[++i]);
        else if (a == "--jr-drop-den" && i + 1 < argc) jr_drop_den = std::stoi(argv[++i]);
        else if (a == "--jr-tm" && i + 1 < argc) jr_tm_mode = std::stoi(argv[++i]);
        else if (a == "--eval-tta-jr" && i + 1 < argc) eval_tta_jr = std::stoi(argv[++i]);
        else if (a == "--bit-mis" && i + 1 < argc) bit_max_mis = std::stoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch_ov = std::stoi(argv[++i]);
        else if (a == "--comb-tr-ep" && i + 1 < argc) comb_tr_ep = std::stoi(argv[++i]);
        else if (a == "--comb-tr-pct" && i + 1 < argc) comb_tr_pct = std::stoi(argv[++i]);
        else if (a == "--comb-tr-mult" && i + 1 < argc) comb_tr_mult = std::stoi(argv[++i]);
        else if (a == "--clauses" && i + 1 < argc) clauses_ov = std::stoi(argv[++i]);
        else if (a == "--grade-cap" && i + 1 < argc) sp_grade_cap = std::stoi(argv[++i]);
        else if (a == "--min-match" && i + 1 < argc) sp_min_match = std::stoi(argv[++i]);
        else if (a == "--fdrop-den" && i + 1 < argc) sp_fdrop_den = std::stoi(argv[++i]);
        else if (a == "--w-max" && i + 1 < argc) sp_wmax = std::stoi(argv[++i]);
        else if (a == "--l1-p1" && i + 1 < argc) l1_p1 = std::stoi(argv[++i]);
        else if (a == "--l1-m1" && i + 1 < argc) l1_m1 = std::stoi(argv[++i]);
        else if (a == "--l1-p2" && i + 1 < argc) l1_p2 = std::stoi(argv[++i]);
        else if (a == "--l1-m2" && i + 1 < argc) l1_m2 = std::stoi(argv[++i]);
        else if (a == "--tau" && i + 1 < argc) l1_tau = std::stoi(argv[++i]);
        else if (a == "--eps-zca" && i + 1 < argc) l1_eps = std::stod(argv[++i]);
        else if (a == "--l1-mis" && i + 1 < argc) l1_mis = std::stoi(argv[++i]);
        else if (a == "--l1-max-inc" && i + 1 < argc) l1_max_inc = std::stoi(argv[++i]);
        else if (a == "--l1-iters" && i + 1 < argc) l1_iters = std::stoi(argv[++i]);
        else if (a == "--l1-pos-pct" && i + 1 < argc) l1_pos_pct = std::stoi(argv[++i]);
        else if (a == "--l1-neg-pct" && i + 1 < argc) l1_neg_pct = std::stoi(argv[++i]);
        else if (a == "--use-skip" && i + 1 < argc) use_skip = std::stoi(argv[++i]);
        else if (a == "--skip-scale" && i + 1 < argc) skip_scale = std::stoi(argv[++i]);
    }

    omp_set_num_threads(threads);

    if (!merge_paths.empty()) {
        return run_merge_scores(test_path, task == "sparse", val_split, train_path, merge_paths);
    }

    if (task == "sparse") {
        auto tr_all = SparseDataset::load_utms(train_path);
        auto te_ds = SparseDataset::load_utms(test_path);

        int n_train_full = tr_all.N;
        int val_start = 0, val_n = 0;
        if (val_split > 0 && val_split < tr_all.N) {
            n_train_full = tr_all.N - val_split;
            val_start = n_train_full;
            val_n = val_split;
        }
        std::vector<int> train_pool(n_train_full);
        std::iota(train_pool.begin(), train_pool.end(), 0);
        if (train_frac > 0.0 && train_frac < 0.9999) {
            FastRNG srng(12345ULL);
            for (int i = n_train_full - 1; i > 0; --i) std::swap(train_pool[i], train_pool[srng.bounded(static_cast<uint32_t>(i + 1))]);
            int keep = std::max(tr_all.num_classes * 2, static_cast<int>(n_train_full * train_frac));
            train_pool.resize(std::min(n_train_full, keep));
        }
        const int n_train = static_cast<int>(train_pool.size());
        const SparseDataset* eval_ds = (val_n > 0 && !final_only) ? &tr_all : &te_ds;
        int eval_start = (val_n > 0 && !final_only) ? val_start : 0;
        int eval_n = (val_n > 0 && !final_only) ? val_n : te_ds.N;

        int K = clauses_ov > 0 ? clauses_ov : 400;
        int T = t_margin_ov > 0 ? t_margin_ov : 200;
        int S = s_den_ov > 0 ? s_den_ov : 32;
        int max_inc = max_inc_ov > 0 ? max_inc_ov : 200;
        int d_den = drop_den_ov >= 0 ? drop_den_ov : 4;

        FastRNG rng(seed);
        SparseFuzzyTM model;
        model.init(tr_all.num_classes, K, tr_all.D, rng, T, sp_wmax, max_inc,
                   sp_grade_cap, sp_min_match, static_cast<uint32_t>(S),
                   d_den > 1 ? 1U : 0U, static_cast<uint32_t>(d_den),
                   sp_fdrop_den > 1 ? 1U : 0U, static_cast<uint32_t>(sp_fdrop_den));

        std::cout << "[UTM-Sparse] N_tr=" << n_train << " N_val=" << val_n << " N_te=" << te_ds.N
                  << " D=" << tr_all.D << " cls=" << tr_all.num_classes
                  << " K=" << K << " T=" << T << " S=" << S << " L=" << max_inc
                  << " cap=" << sp_grade_cap << " mm=" << sp_min_match
                  << " drop=1/" << d_den << " fdrop=1/" << sp_fdrop_den << "\n" << std::flush;

        std::vector<int> order = train_pool;
        SparseFuzzyTM::Workspace ws;
        std::vector<SparseFuzzyTM::Workspace> ev_ws(threads);

        auto eval_sparse_ds = [&](const SparseDataset& ds, int start, int cnt, bool use_swa,
                                  std::vector<int32_t>* sc_out = nullptr) -> double {
            int ok = 0;
            if (sc_out) sc_out->assign(static_cast<size_t>(cnt) * ds.num_classes, 0);
            #pragma omp parallel for reduction(+:ok) schedule(static)
            for (int i = 0; i < cnt; ++i) {
                int tid = omp_get_thread_num();
                int idx = start + i;
                int64_t p0 = ds.indptr[idx], p1 = ds.indptr[idx + 1];
                int pred = model.forward(ds.indices.data() + p0, static_cast<int>(p1 - p0),
                                         ev_ws[tid], 0ULL, use_swa);
                if (pred == ds.labels[idx]) ++ok;
                if (sc_out) {
                    for (int y = 0; y < ds.num_classes; ++y)
                        (*sc_out)[static_cast<size_t>(i) * ds.num_classes + y] = ev_ws[tid].scores[y];
                }
            }
            return 100.0 * ok / std::max(1, cnt);
        };

        std::ofstream curve_os;
        if (!curve_csv_path.empty()) {
            curve_os.open(curve_csv_path);
            curve_os << "epoch,phase,train_eval_1x,val_1x,test_1x,elapsed_s,stripped_mb\n";
        }
        const int tr_eval_n = std::min(2000, n_train);

        double best_acc = 0.0;
        std::vector<int32_t> best_scores;
        double total_train_s = 0.0;
        auto t0 = std::chrono::steady_clock::now();

        for (int ep = 1; ep <= epochs + jr_epochs; ++ep) {
            auto tep0 = std::chrono::steady_clock::now();
            bool is_jr = (ep > epochs);
            if (ep == epochs + 1) {
                model.reset_swa();
                model.drop_num = 0;
            }
            for (int i = n_train - 1; i > 0; --i) {
                int j = static_cast<int>(rng.bounded(static_cast<uint32_t>(i + 1)));
                std::swap(order[i], order[j]);
            }
            for (int i = 0; i < n_train; ++i) {
                int idx = order[i];
                int64_t p0 = tr_all.indptr[idx], p1 = tr_all.indptr[idx + 1];
                uint64_t s = rng.next_u64() | 1ULL;
                model.train_sample(tr_all.indices.data() + p0, static_cast<int>(p1 - p0),
                                   tr_all.labels[idx], ws, rng, s, !is_jr);
            }
            if (is_jr) model.decay_weights(24);
            else model.decay_weights(64);
            if (ep >= std::max(1, epochs / 2) || is_jr) model.accumulate_swa();
            total_train_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tep0).count();

            const bool use_swa_now = (model.swa_count > 0);
            if (curve_os.is_open()) {
                double tr_ev = eval_sparse_ds(tr_all, 0, tr_eval_n, use_swa_now);
                double val_ev = (val_n > 0) ? eval_sparse_ds(tr_all, val_start, val_n, use_swa_now) : -1.0;
                double te_ev = eval_sparse_ds(te_ds, 0, te_ds.N, use_swa_now);
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                curve_os << ep << "," << (is_jr ? "JR" : "TR") << "," << std::fixed << std::setprecision(4)
                         << tr_ev << "," << val_ev << "," << te_ev << "," << el << ","
                         << (model.compact_inference_bytes() / 1048576.0) << "\n" << std::flush;
            }

            if (ep == 1 || ep == epochs || ep == epochs + jr_epochs || (ep % 5 == 0)) {
                double acc_raw = eval_sparse_ds(*eval_ds, eval_start, eval_n, false);
                std::vector<int32_t> sc;
                double acc_swa = eval_sparse_ds(*eval_ds, eval_start, eval_n, true, (!final_only && !save_scores_path.empty()) ? &sc : nullptr);
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (acc_swa >= best_acc) {
                    best_acc = acc_swa;
                    if (!final_only && !save_scores_path.empty()) best_scores = sc;
                }
                std::cout << "  Ep " << std::setw(2) << ep << (is_jr ? " [JR]" : " [TR]")
                          << " | raw=" << std::fixed << std::setprecision(2) << acc_raw << "%"
                          << " | swa=" << acc_swa << "%"
                          << " | lits=" << model.active_literals()
                          << " | stripped=" << std::setprecision(1) << (model.compact_inference_bytes() / 1024.0) << " KB"
                          << " | " << elapsed << "s\n" << std::flush;
            }
        }

        if (!save_path.empty()) model.save_checkpoint(save_path);

        if (final_only) {
            std::vector<int32_t> sc_val, sc_te;
            double val_acc = (val_n > 0) ? eval_sparse_ds(tr_all, val_start, val_n, true, &sc_val) : -1.0;
            auto ti0 = std::chrono::steady_clock::now();
            double te_acc = eval_sparse_ds(te_ds, 0, te_ds.N, true, &sc_te);
            double inf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ti0).count();
            if (!save_val_scores_1x_path.empty() && !sc_val.empty()) save_score_table(save_val_scores_1x_path, val_n, tr_all.num_classes, sc_val);
            if (!save_scores_1x_path.empty()) save_score_table(save_scores_1x_path, te_ds.N, te_ds.num_classes, sc_te);
            if (!save_scores_path.empty()) save_score_table(save_scores_path, te_ds.N, te_ds.num_classes, sc_te);
            write_sparse_diagnostics_and_rules(diag_json_path, rules_json_path, model, te_ds, 0, te_ds.N, true);
            if (!bench_json_path.empty()) {
                std::ofstream bos(bench_json_path);
                int tot_ep = std::max(1, epochs + jr_epochs);
                bos << std::fixed << std::setprecision(4)
                    << "{\n"
                    << "  \"task\": \"sparse\", \"seed\": " << seed << ", \"threads\": " << threads << ",\n"
                    << "  \"n_train\": " << n_train << ", \"n_val\": " << val_n << ", \"n_test\": " << te_ds.N << ",\n"
                    << "  \"K\": " << model.K << ", \"avg_lits\": " << (static_cast<double>(model.active_literals()) / std::max(1, model.K)) << ",\n"
                    << "  \"train_ta_bytes\": " << model.train_state_bytes() << ",\n"
                    << "  \"stripped_bytes\": " << model.compact_inference_bytes() << ",\n"
                    << "  \"stripped_bits\": " << (model.compact_inference_bytes() * 8ULL) << ",\n"
                    << "  \"total_train_s\": " << total_train_s << ", \"sec_per_ep\": " << (total_train_s / tot_ep) << ",\n"
                    << "  \"peak_rss_mb\": " << get_peak_rss_mb() << ",\n"
                    << "  \"val_1x\": " << val_acc << ", \"test_1x\": " << te_acc << ",\n"
                    << "  \"inf_1x_s\": " << inf_s << ", \"inf_1x_ips\": " << (te_ds.N / std::max(1e-6, inf_s))
                    << ", \"inf_1x_ms\": " << (1000.0 * inf_s / std::max(1, te_ds.N)) << "\n}\n";
            }
            std::cout << "[FINAL] val=" << std::fixed << std::setprecision(2) << val_acc
                      << "% | test=" << te_acc << "% | stripped=" << std::setprecision(1)
                      << (model.compact_inference_bytes() / 1024.0) << " KB | PeakRSS=" << get_peak_rss_mb() << " MB\n";
        } else {
            std::cout << "Best SWA Acc: " << std::fixed << std::setprecision(2) << best_acc
                      << "% | Compact Inference: " << std::setprecision(1) << (model.compact_inference_bytes() / 1024.0) << " KB\n";
            if (!save_scores_path.empty() && !best_scores.empty()) {
                save_score_table(save_scores_path, eval_n, eval_ds->num_classes, best_scores);
            }
        }
        return 0;
    }

    if (task == "layered") {
        auto tr_ds = ImageDataset::load_utmi(train_path);
        auto te_ds = ImageDataset::load_utmi(test_path);

        int n_train_full = static_cast<int>(tr_ds.items.size());
        std::vector<Image> val_pool;
        if (val_split > 0 && val_split < n_train_full) {
            val_pool.assign(tr_ds.items.end() - val_split, tr_ds.items.end());
            n_train_full -= val_split;
        }
        std::vector<int> train_indices(n_train_full);
        std::iota(train_indices.begin(), train_indices.end(), 0);
        if (train_frac > 0.0 && train_frac < 0.9999) {
            FastRNG srng(12345ULL);
            for (int i = n_train_full - 1; i > 0; --i)
                std::swap(train_indices[i], train_indices[srng.bounded(static_cast<uint32_t>(i + 1))]);
            int keep = std::max(tr_ds.num_classes * 2, static_cast<int>(n_train_full * train_frac));
            train_indices.resize(std::min(n_train_full, keep));
        }
        const int n_train = static_cast<int>(train_indices.size());
        const std::vector<Image>& eval_pool = (!val_pool.empty()) ? val_pool : te_ds.items;
        const bool is_gray = (tr_ds.C == 1);
        const bool flip = (allow_flip >= 0) ? (allow_flip != 0) : (!is_gray);
        const bool jitter = (allow_jitter >= 0) ? (allow_jitter != 0) : (!is_gray);
        const bool zero_border = is_gray;

        LayeredConfig lc;
        lc.H = tr_ds.H; lc.W = tr_ds.W; lc.C = tr_ds.C;
        lc.num_classes = tr_ds.num_classes;
        lc.seed = seed;
        lc.l1_p1 = l1_p1; lc.l1_m1 = l1_m1;
        lc.l1_p2 = l1_p2; lc.l1_m2 = l1_m2;
        lc.tau_q8 = l1_tau; lc.eps_zca = l1_eps;
        lc.l1_mis_pen = l1_mis; lc.l1_max_inc = l1_max_inc;
        lc.l1_iters = l1_iters;
        lc.l1_pos_pct = l1_pos_pct; lc.l1_neg_pct = l1_neg_pct;
        lc.use_skip = (use_skip != 0);
        lc.skip_scale = skip_scale;
        lc.use_subspace_routing = (subspace_ov != 0);
        lc.cutout_size = cutout;

        if (clauses_ov > 0) {
            double r = static_cast<double>(clauses_ov) / 28000.0;
            lc.k_mid   = std::max(lc.num_classes * 2, static_cast<int>(7000 * r));
            lc.k_d2    = std::max(lc.num_classes * 2, static_cast<int>(6000 * r));
            lc.k_k5    = std::max(lc.num_classes * 2, static_cast<int>(6000 * r));
            lc.k_wide  = std::max(lc.num_classes * 2, static_cast<int>(4000 * r));
            lc.k_wide2 = std::max(lc.num_classes * 2, static_cast<int>(3000 * r));
            lc.k_pyr   = std::max(lc.num_classes * 2, static_cast<int>(2000 * r));
        }
        if (t_margin_ov > 0) lc.T_margin = t_margin_ov;
        if (s_den_ov > 1) lc.spec_den = static_cast<uint32_t>(s_den_ov);
        if (max_inc_ov > 0) lc.max_inc = max_inc_ov;
        if (drop_den_ov >= 0) { lc.drop_den = static_cast<uint32_t>(drop_den_ov); lc.drop_num = (drop_den_ov > 1) ? 1U : 0U; }
        if (neg_hard_ov >= 0) lc.neg_hard_pct = neg_hard_ov;

        auto t_l1_0 = std::chrono::steady_clock::now();
        LayeredVisionTM model;
        model.fit_layer1_and_init(lc, tr_ds.items, train_indices);
        double l1_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l1_0).count();

        const int jt_margin = (jt_margin_ov > 0) ? jt_margin_ov : (lc.T_margin * 5);
        const int comb_T = lc.T_margin * std::max(1, comb_tr_mult);
        std::cout << "[UTM-Layered] " << lc.H << "x" << lc.W << "x" << lc.C << " (" << lc.num_classes << " cls)"
                  << " | N_tr=" << n_train << " N_ev=" << eval_pool.size() << (val_split > 0 ? " [VAL]" : " [TEST]")
                  << " | L1(P" << lc.l1_p1 << ":" << lc.l1_m1 << "+P" << lc.l1_p2 << ":" << lc.l1_m2
                  << " -> M=" << model.M_tot << ", fit=" << std::fixed << std::setprecision(1) << l1_s << "s)"
                  << " | L2_K=" << (model.total_clauses() - model.M_tot)
                  << " | skip=" << lc.use_skip << "(x" << lc.skip_scale << ")"
                  << " | T=" << lc.T_margin << " T_jr=" << jt_margin
                  << " combTR(ep>=" << comb_tr_ep << "," << comb_tr_pct << "%,Tc=" << comb_T << ")"
                  << " jrTM(w=" << w_max_jr << ",swa=" << (jr_swa_mode ? "eq" : "ema")
                  << ",drop=" << (jr_drop_den > 1 ? ("1/" + std::to_string(jr_drop_den)) : "0") << ")"
                  << " | threads=" << threads << "\n" << std::flush;

        std::vector<int> order = train_indices;
        FastRNG master_rng(seed + 1337ULL);
        const int batch_sz = (batch_ov > 0) ? batch_ov : std::max(16, threads * 4);
        std::vector<LayeredVisionTM::Workspace> tr_ws(batch_sz);
        std::vector<Image> batch_imgs(batch_sz);
        std::vector<uint64_t> batch_seeds(batch_sz), batch_cseeds(batch_sz);
        std::vector<LayeredVisionTM::Workspace> ev_ws(threads);

        auto eval_pool_fn = [&](const std::vector<Image>& pool, bool use_swa, int views,
                                std::vector<int32_t>* sc_out = nullptr) -> double {
            if (pool.empty()) return -1.0;
            if (use_swa) model.prepare_swa_weights();
            const int np = static_cast<int>(pool.size());
            int ok = 0;
            if (sc_out) sc_out->assign(static_cast<size_t>(np) * lc.num_classes, 0);
            #pragma omp parallel for reduction(+:ok) schedule(static)
            for (int i = 0; i < np; ++i) {
                int tid = omp_get_thread_num();
                std::vector<int32_t> row_sc;
                int pred = model.forward_tta(pool[i], ev_ws[tid], use_swa, views, flip, zero_border, sc_out ? &row_sc : nullptr);
                if (pred == pool[i].label) ++ok;
                if (sc_out) std::copy(row_sc.begin(), row_sc.end(), sc_out->data() + static_cast<size_t>(i) * lc.num_classes);
            }
            return 100.0 * ok / std::max(1, np);
        };

        auto t0 = std::chrono::steady_clock::now();
        for (int ep = 1; ep <= epochs + jr_epochs; ++ep) {
            const bool is_jr = (ep > epochs);
            if (ep == epochs + 1) {
                if (jr_drop_den > 1) model.set_drop(1U, static_cast<uint32_t>(jr_drop_den));
                else model.set_drop(0, 0);
                if (jr_swa_mode == 1) model.reset_swa(true);
            }
            for (int i = n_train - 1; i > 0; --i)
                std::swap(order[i], order[static_cast<int>(master_rng.bounded(static_cast<uint32_t>(i + 1)))]);

            int cur_sh = is_jr ? std::max(1, max_shift - 1) : max_shift;
            int cur_dg = is_jr ? (max_deg / 2) : max_deg;
            int cur_cut = is_jr ? std::max(0, lc.cutout_size - 1) : lc.cutout_size;

            int tr_ok = 0;
            std::vector<uint64_t> aug_seeds(batch_sz);
            const bool need_tr_seed = (!is_jr) || (jr_drop_den > 1);
            for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
                int bN = std::min(batch_sz, n_train - b0);
                for (int b = 0; b < bN; ++b) {
                    aug_seeds[b] = master_rng.next_u64() | 1ULL;
                    batch_seeds[b] = need_tr_seed ? (master_rng.next_u64() | 1ULL) : 0ULL;
                    batch_cseeds[b] = cur_cut > 0 ? (master_rng.next_u64() | 1ULL) : 0ULL;
                }
                #pragma omp parallel for schedule(static) reduction(+:tr_ok)
                for (int b = 0; b < bN; ++b) {
                    FastRNG arng(aug_seeds[b]);
                    batch_imgs[b] = augment_image(tr_ds.items[order[b0 + b]], arng, flip, cur_sh, cur_dg, jitter, zero_border);
                    int pred = model.forward(batch_imgs[b], tr_ws[b], batch_seeds[b], false, cur_cut, batch_cseeds[b]);
                    if (pred == batch_imgs[b].label) ++tr_ok;
                }
                if (!is_jr) {
                    int cur_comb_pct = (comb_tr_ep > 0 && ep >= comb_tr_ep) ? comb_tr_pct : 0;
                    model.backward_batch_tr(batch_imgs.data(), tr_ws.data(), bN, master_rng,
                                            cur_comb_pct > 0 ? comb_T : 0, cur_comb_pct);
                } else {
                    model.backward_batch_tm_jr(batch_imgs.data(), tr_ws.data(), bN, master_rng,
                                               jt_margin, w_max_jr);
                }
                if ((b0 + bN) % 10000 < batch_sz && (ep >= 2 || is_jr)) model.accumulate_swa();
            }
            if (is_jr) model.decay_weights(64);
            if (ep >= 2 || is_jr) model.accumulate_swa();

            const bool swa_now = (model.joint_swa_count > 0);
            double acc_1x = eval_pool_fn(eval_pool, swa_now, 1);
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  Ep " << std::setw(2) << ep << (is_jr ? " [JR-TM]" : " [TR]")
                      << " | tr=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train) << "%"
                      << " | 1x=" << acc_1x << "%"
                      << " | stripped=" << (model.compact_inference_bytes() / 1048576.0) << " MB"
                      << " | " << std::setprecision(1) << elapsed << "s\n" << std::flush;
        }

        const bool swa_fin = (model.joint_swa_count > 0);
        if (swa_fin) model.prepare_swa_weights();
        std::vector<int32_t> sc_val, sc_te;
        double val_1x = !val_pool.empty() ? eval_pool_fn(val_pool, swa_fin, 1) : -1.0;
        double val_tta = (!val_pool.empty() && tta_views > 1)
                       ? eval_pool_fn(val_pool, swa_fin, tta_views, !save_val_scores_path.empty() ? &sc_val : nullptr)
                       : val_1x;
        if (!save_val_scores_path.empty() && !sc_val.empty()) save_score_table(save_val_scores_path, static_cast<int>(val_pool.size()), lc.num_classes, sc_val);

        double te_1x = -1.0, te_tta = -1.0;
        if (final_only || val_pool.empty()) {
            te_1x = eval_pool_fn(te_ds.items, swa_fin, 1);
            te_tta = (tta_views > 1)
                   ? eval_pool_fn(te_ds.items, swa_fin, tta_views, !save_scores_path.empty() ? &sc_te : nullptr)
                   : te_1x;
            if (!save_scores_path.empty() && !sc_te.empty()) save_score_table(save_scores_path, static_cast<int>(te_ds.items.size()), lc.num_classes, sc_te);
        }
        std::cout << "\n[FINAL-LAYERED] VAL 1x=" << std::fixed << std::setprecision(2) << val_1x
                  << "% / TTA(" << tta_views << "x)=" << val_tta
                  << "% | TEST 1x=" << te_1x << "% / TTA(" << tta_views << "x)=" << te_tta
                  << "% | L1_M=" << model.M_tot << " | TotalK=" << model.total_clauses()
                  << " | Stripped=" << (model.compact_inference_bytes() / 1048576.0)
                  << " MB | PeakRSS=" << std::setprecision(1) << get_peak_rss_mb() << " MB\n";
        return 0;
    }

    // ==================== UNIFIED VISION TASK ====================
    auto tr_ds = ImageDataset::load_utmi(train_path);
    auto te_ds = ImageDataset::load_utmi(test_path);

    int n_train_full = static_cast<int>(tr_ds.items.size());
    std::vector<Image> val_pool;
    if (val_split > 0 && val_split < n_train_full) {
        val_pool.assign(tr_ds.items.end() - val_split, tr_ds.items.end());
        n_train_full -= val_split;
    }
    std::vector<int> train_indices(n_train_full);
    std::iota(train_indices.begin(), train_indices.end(), 0);
    if (train_frac > 0.0 && train_frac < 0.9999) {
        FastRNG srng(12345ULL);
        for (int i = n_train_full - 1; i > 0; --i) {
            std::swap(train_indices[i], train_indices[srng.bounded(static_cast<uint32_t>(i + 1))]);
        }
        int keep = std::max(tr_ds.num_classes * 2, static_cast<int>(n_train_full * train_frac));
        train_indices.resize(std::min(n_train_full, keep));
    }
    const int n_train = static_cast<int>(train_indices.size());
    const std::vector<Image>& eval_pool = (!val_pool.empty()) ? val_pool : te_ds.items;
    const int n_eval = static_cast<int>(eval_pool.size());
    const bool is_gray = (tr_ds.C == 1);
    const bool flip = (allow_flip >= 0) ? (allow_flip != 0) : (!is_gray);
    const bool jitter = (allow_jitter >= 0) ? (allow_jitter != 0) : (!is_gray);
    const bool zero_border = is_gray;

    VisionConfig cfg;
    cfg.H = tr_ds.H; cfg.W = tr_ds.W; cfg.C = tr_ds.C;
    cfg.num_classes = tr_ds.num_classes;
    cfg.seed = seed;
    cfg.cutout_size = cutout;
    cfg.use_subspace_routing = (subspace_ov != 0);
    cfg.view_mode = view_mode;
    cfg.dense_k5 = (dense_k5 != 0);
    cfg.bit_max_mis = bit_max_mis;

    if (preset == "tiny") {
        cfg.hires_clauses = 1200; cfg.hires2_clauses = 1200; cfg.mid_clauses = 1200;
        cfg.coarse_clauses = 1000; cfg.wide_clauses = 700;   cfg.pyr_clauses = 700;  cfg.T_margin = 1600;
    } else if (preset == "small") {
        cfg.hires_clauses = 2800; cfg.hires2_clauses = 2800; cfg.mid_clauses = 2800;
        cfg.coarse_clauses = 2400; cfg.wide_clauses = 1600;  cfg.pyr_clauses = 1600; cfg.T_margin = 2600;
    } else if (preset == "large") {
        cfg.hires_clauses = 9000; cfg.hires2_clauses = 9000; cfg.mid_clauses = 9000;
        cfg.coarse_clauses = 8000; cfg.wide_clauses = 5000;  cfg.pyr_clauses = 6000; cfg.T_margin = 5200;
    } else { // base (~27k clauses, balanced toward sharp full-res hires + hires_d2!)
        cfg.hires_clauses = 5500; cfg.hires2_clauses = 5500; cfg.mid_clauses = 5500;
        cfg.coarse_clauses = 4500; cfg.wide_clauses = 3000;  cfg.pyr_clauses = 3000; cfg.T_margin = 4000;
    }
    if (clauses_ov > 0) {
        double r = static_cast<double>(clauses_ov) / std::max(1, cfg.hires_clauses + cfg.hires2_clauses + cfg.mid_clauses + cfg.coarse_clauses + cfg.wide_clauses + cfg.pyr_clauses);
        cfg.hires_clauses  = std::max(cfg.num_classes * 2, static_cast<int>(cfg.hires_clauses * r));
        cfg.hires2_clauses = std::max(cfg.num_classes * 2, static_cast<int>(cfg.hires2_clauses * r));
        cfg.mid_clauses    = std::max(cfg.num_classes * 2, static_cast<int>(cfg.mid_clauses * r));
        cfg.coarse_clauses = std::max(cfg.num_classes * 2, static_cast<int>(cfg.coarse_clauses * r));
        cfg.wide_clauses   = std::max(cfg.num_classes * 2, static_cast<int>(cfg.wide_clauses * r));
        cfg.pyr_clauses    = std::max(cfg.num_classes * 2, static_cast<int>(cfg.pyr_clauses * r));
    }
    if (t_margin_ov > 0) cfg.T_margin = t_margin_ov;
    if (s_den_ov > 1) cfg.spec_den = static_cast<uint32_t>(s_den_ov);
    if (max_inc_ov > 0) cfg.max_inc = max_inc_ov;
    if (drop_den_ov >= 0) { cfg.drop_den = static_cast<uint32_t>(drop_den_ov); cfg.drop_num = (drop_den_ov > 1) ? 1U : 0U; }
    if (neg_hard_ov >= 0) cfg.neg_hard_pct = neg_hard_ov;

    UnifiedVisionTM model;
    model.init(cfg);
    if (!load_path.empty()) {
        model.load_checkpoint(load_path);
        std::cout << "Loaded checkpoint: " << load_path << "\n";
    }

    std::cout << "[UTM-Vision] " << cfg.H << "x" << cfg.W << "x" << cfg.C << " (" << cfg.num_classes << " cls)"
              << " | N_tr=" << n_train << " N_ev=" << n_eval << (val_split > 0 ? " [VAL]" : " [TEST]")
              << " | view=";
    if (cfg.view_mode == 2 && model.branches.size() == 2) {
        std::cout << "dual(V0:" << model.branches[0].total_clauses() << "/T=" << model.branches[0].T_branch
                  << "+V1:" << model.branches[1].total_clauses() << "/T=" << model.branches[1].T_branch << ")";
    } else {
        std::cout << cfg.view_mode;
    }
    const int jt_margin = (jt_margin_ov > 0) ? jt_margin_ov : (cfg.T_margin * 4);
    const int comb_T = cfg.T_margin * std::max(1, comb_tr_mult);
    std::cout << (cfg.dense_k5 ? "+k5" : "");
    if (cfg.bit_max_mis >= 0) std::cout << "+bitM" << cfg.bit_max_mis;
    std::cout << " L0=" << model.l0_C << "ch | K=" << model.total_clauses()
              << " | TrainTA=" << std::fixed << std::setprecision(2) << (model.train_state_bytes() / 1048576.0) << " MB"
              << " | T=" << cfg.T_margin << " jm=" << jt_margin;
    if (comb_tr_ep > 0) std::cout << " combTR(ep>=" << comb_tr_ep << "," << comb_tr_pct << "%,Tc=" << comb_T << ")";
    if (jr_epochs > 0) std::cout << " jr(w=" << w_max_jr << ",swa=" << (jr_swa_mode ? "eq" : "ema") << ",drop=" << (jr_drop_den > 1 ? ("1/" + std::to_string(jr_drop_den)) : "0") << ")";
    std::cout << " S=" << cfg.spec_den << " drop=" << cfg.drop_num << "/" << cfg.drop_den
              << " | aug(flip=" << flip << ",sh=" << max_shift << ",deg=" << max_deg << ",jit=" << jitter << ",cut=" << cutout << ")"
              << " | subspace=" << cfg.use_subspace_routing << " | threads=" << threads << "\n" << std::flush;

    std::vector<int> order = train_indices;
    FastRNG master_rng(seed + 1337ULL);

    const int batch_sz = (batch_ov > 0) ? batch_ov : std::max(16, threads * 8);
    std::vector<UnifiedVisionTM::Workspace> tr_ws(batch_sz);
    std::vector<Image> batch_imgs(batch_sz);
    std::vector<uint64_t> batch_seeds(batch_sz), batch_cseeds(batch_sz);
    std::vector<UnifiedVisionTM::Workspace> ev_ws(threads);

    auto eval_vision_pool = [&](const std::vector<Image>& pool, bool use_swa, int views,
                                std::vector<int32_t>* sc_out = nullptr, double* top5_out = nullptr) -> double {
        if (pool.empty()) return -1.0;
        if (use_swa) model.prepare_swa_weights();
        const int np = static_cast<int>(pool.size());
        int ok = 0, ok5 = 0;
        if (sc_out) sc_out->assign(static_cast<size_t>(np) * cfg.num_classes, 0);
        #pragma omp parallel for reduction(+:ok,ok5) schedule(static)
        for (int i = 0; i < np; ++i) {
            int tid = omp_get_thread_num();
            std::vector<int32_t> row_sc;
            int pred = model.forward_tta(pool[i], ev_ws[tid], use_swa, views, flip, zero_border, &row_sc);
            int lbl = pool[i].label;
            if (pred == lbl) ++ok;
            if (top5_out && cfg.num_classes >= 20) {
                int higher = 0;
                int32_t ls = row_sc[lbl];
                for (int y = 0; y < cfg.num_classes; ++y) if (row_sc[y] > ls) ++higher;
                if (higher < 5) ++ok5;
            }
            if (sc_out) {
                std::copy(row_sc.begin(), row_sc.end(), sc_out->data() + static_cast<size_t>(i) * cfg.num_classes);
            }
        }
        if (top5_out) *top5_out = 100.0 * ok5 / std::max(1, np);
        return 100.0 * ok / std::max(1, np);
    };
    auto eval_vision = [&](bool use_swa, int views, std::vector<int32_t>* sc_out = nullptr, double* top5_out = nullptr) -> double {
        return eval_vision_pool(eval_pool, use_swa, views, sc_out, top5_out);
    };

    // Deterministic train-eval subset (2000 images, eval mode = no augmentation/dropout) for learning curves
    std::vector<Image> tr_eval_sub;
    std::ofstream curve_os;
    if (!curve_csv_path.empty()) {
        curve_os.open(curve_csv_path);
        curve_os << "epoch,phase,train_eval_1x,val_1x,test_1x,elapsed_s,stripped_mb\n";
        int nsub = std::min(2000, n_train);
        tr_eval_sub.reserve(nsub);
        for (int i = 0; i < nsub; ++i) tr_eval_sub.push_back(tr_ds.items[train_indices[i]]);
    }

    auto t0 = std::chrono::steady_clock::now();
    double total_train_s = 0.0;
    double best_1x = 0.0;

    for (int ep = 1; ep <= epochs + jr_epochs; ++ep) {
        auto tep0 = std::chrono::steady_clock::now();
        const bool is_jr = (ep > epochs);
        if (ep == epochs + 1) {
            if (jr_drop_den > 1) model.set_drop(1U, static_cast<uint32_t>(jr_drop_den));
            else model.set_drop(0, 0);
            if (jr_swa_mode == 1) model.reset_swa(true);
        }

        for (int i = n_train - 1; i > 0; --i) {
            int j = static_cast<int>(master_rng.bounded(static_cast<uint32_t>(i + 1)));
            std::swap(order[i], order[j]);
        }

        // Gentle augmentation anneal in JR phase
        int cur_sh = is_jr ? std::max(1, max_shift - 1) : max_shift;
        int cur_dg = is_jr ? (max_deg / 2) : max_deg;
        int cur_cut = is_jr ? std::max(0, cutout - 2) : cutout;

        int tr_ok = 0;
        std::vector<uint64_t> aug_seeds(batch_sz);
        const bool need_tr_seed = (!is_jr) || (jr_drop_den > 1);
        for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
            int bN = std::min(batch_sz, n_train - b0);
            for (int b = 0; b < bN; ++b) {
                aug_seeds[b] = master_rng.next_u64() | 1ULL;
                batch_seeds[b] = need_tr_seed ? (master_rng.next_u64() | 1ULL) : 0ULL;
                batch_cseeds[b] = cur_cut > 0 ? (master_rng.next_u64() | 1ULL) : 0ULL;
            }
            #pragma omp parallel for schedule(static) reduction(+:tr_ok)
            for (int b = 0; b < bN; ++b) {
                FastRNG arng(aug_seeds[b]);
                batch_imgs[b] = augment_image(tr_ds.items[order[b0 + b]], arng, flip, cur_sh, cur_dg, jitter, zero_border);
                int pred = model.forward(batch_imgs[b], tr_ws[b], batch_seeds[b], false, cur_cut, batch_cseeds[b]);
                if (pred == batch_imgs[b].label) ++tr_ok;
            }
            if (!is_jr) {
                int cur_comb_pct = (comb_tr_ep > 0 && ep >= comb_tr_ep) ? comb_tr_pct : 0;
                model.backward_batch_and_update(batch_imgs.data(), tr_ws.data(), bN, master_rng,
                                                cur_comb_pct > 0 ? comb_T : 0, cur_comb_pct);
            } else {
                if (jr_tm_mode) {
                    model.backward_batch_tm_refine(batch_imgs.data(), tr_ws.data(), bN, master_rng,
                                                   jt_margin, w_max_jr);
                } else {
                    model.backward_batch_joint_refine(batch_imgs.data(), tr_ws.data(), bN, master_rng,
                                                      jt_margin, 1U, static_cast<uint32_t>(p_den_jr), w_max_jr);
                }
            }
            if ((b0 + bN) % 10000 < batch_sz && (ep >= 2 || is_jr)) {
                model.accumulate_swa();
            }
        }

        if (recycle_ep > 0 && ep == recycle_ep) {
            int rcnt = model.recycle_dead_clauses(master_rng, 4);
            std::cout << "  [Recycled " << rcnt << " dead clauses at ep " << ep << "]\n";
        }
        if (is_jr) model.decay_weights(64);
        if (ep >= 2 || is_jr) model.accumulate_swa();
        total_train_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tep0).count();

        if (ep == epochs && !save_tr_path.empty()) {
            model.save_checkpoint(save_tr_path);
        }

        // Always report 1x (no-TTA) Top-1 on eval_pool (val if val_split>0 else test)
        const bool swa_now = (model.joint_swa_count > 0);
        double ep_top5 = 0.0;
        double acc_1x = eval_vision(swa_now, 1, nullptr, cfg.num_classes >= 20 ? &ep_top5 : nullptr);
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (curve_os.is_open()) {
            double tr_ev = eval_vision_pool(tr_eval_sub, swa_now, 1);
            double val_ev = !val_pool.empty() ? acc_1x : -1.0;
            double te_ev = !val_pool.empty() ? eval_vision_pool(te_ds.items, swa_now, 1) : acc_1x;
            curve_os << ep << "," << (is_jr ? "JR" : "TR") << "," << std::fixed << std::setprecision(4)
                     << tr_ev << "," << val_ev << "," << te_ev << "," << elapsed << ","
                     << (model.compact_inference_bytes() / 1048576.0) << "\n" << std::flush;
        }
        std::cout << "  Ep " << std::setw(2) << ep << (is_jr ? " [JR]" : " [TR]")
                  << " | tr=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train) << "%"
                  << " | 1x=" << acc_1x << "%";
        if (is_jr && eval_tta_jr > 0 && tta_views > 1 && ((ep - epochs) % eval_tta_jr == 0)) {
            double jr_tta = eval_vision(swa_now, tta_views);
            std::cout << " | " << tta_views << "x=" << jr_tta << "%";
        }
        if (cfg.num_classes >= 20) std::cout << " (Top5=" << ep_top5 << "%)";
        std::cout << " | stripped=" << (model.compact_inference_bytes() / 1048576.0) << " MB"
                  << " | " << std::setprecision(1) << elapsed << "s\n" << std::flush;

        if (!final_only && acc_1x > best_1x) {
            best_1x = acc_1x;
            if (!save_path.empty() && !(jr_swa_mode == 1 && is_jr)) model.save_checkpoint(save_path);
        }
    }

    if (final_only) {
        if (!save_path.empty() && (epochs + jr_epochs) > 0) model.save_checkpoint(save_path);
        const bool swa_fin = (model.joint_swa_count > 0);
        if (swa_fin) model.prepare_swa_weights();

        // Separate held-out Validation evaluation (1x & TTA)
        double val_1x = -1.0, val_tta = -1.0, val_top5_1x = 0.0, val_top5_tta = 0.0;
        std::vector<int32_t> vsc_1x, vsc_tta;
        if (!val_pool.empty()) {
            val_1x = eval_vision_pool(val_pool, swa_fin, 1, !save_val_scores_1x_path.empty() ? &vsc_1x : nullptr, &val_top5_1x);
            val_tta = (tta_views > 1)
                    ? eval_vision_pool(val_pool, swa_fin, tta_views, !save_val_scores_path.empty() ? &vsc_tta : nullptr, &val_top5_tta)
                    : val_1x;
            if (!save_val_scores_1x_path.empty()) save_score_table(save_val_scores_1x_path, static_cast<int>(val_pool.size()), cfg.num_classes, vsc_1x);
            if (!save_val_scores_path.empty()) save_score_table(save_val_scores_path, static_cast<int>(val_pool.size()), cfg.num_classes, tta_views > 1 ? vsc_tta : vsc_1x);
        }

        // Strict single-shot Test evaluation (1x & TTA) with exact timing
        std::vector<int32_t> tsc_1x, tsc_tta;
        double te_top5_1x = 0.0, te_top5_tta = 0.0;
        auto ti1 = std::chrono::steady_clock::now();
        double te_1x = eval_vision_pool(te_ds.items, swa_fin, 1, (!save_scores_1x_path.empty() || (tta_views <= 1 && !save_scores_path.empty())) ? &tsc_1x : nullptr, &te_top5_1x);
        double inf_1x_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ti1).count();
        double te_tta = te_1x, inf_tta_s = inf_1x_s;
        if (tta_views > 1) {
            auto ti2 = std::chrono::steady_clock::now();
            te_tta = eval_vision_pool(te_ds.items, swa_fin, tta_views, !save_scores_path.empty() ? &tsc_tta : nullptr, &te_top5_tta);
            inf_tta_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ti2).count();
        }
        const int n_te = static_cast<int>(te_ds.items.size());
        if (!save_scores_1x_path.empty()) save_score_table(save_scores_1x_path, n_te, cfg.num_classes, tsc_1x);
        if (!save_scores_path.empty()) save_score_table(save_scores_path, n_te, cfg.num_classes, tta_views > 1 ? tsc_tta : tsc_1x);

        if (!diag_json_path.empty()) write_vision_diagnostics_json(diag_json_path, model, te_ds.items, swa_fin, threads);
        if (!rules_json_path.empty()) dump_vision_rules_json(rules_json_path, model, te_ds.items, swa_fin, std::min(10, cfg.num_classes), 2);

        if (!bench_json_path.empty()) {
            std::ofstream bos(bench_json_path);
            int tot_ep = std::max(1, epochs + jr_epochs);
            bos << std::fixed << std::setprecision(4)
                << "{\n"
                << "  \"task\": \"vision\", \"seed\": " << seed << ", \"threads\": " << threads << ",\n"
                << "  \"n_train\": " << n_train << ", \"n_val\": " << val_pool.size() << ", \"n_test\": " << n_te << ",\n"
                << "  \"K\": " << model.total_clauses() << ", \"avg_lits\": " << vision_avg_lits(model) << ",\n"
                << "  \"train_ta_bytes\": " << model.train_state_bytes() << ",\n"
                << "  \"stripped_bytes\": " << model.compact_inference_bytes() << ",\n"
                << "  \"stripped_bits\": " << (model.compact_inference_bytes() * 8ULL) << ",\n"
                << "  \"total_train_s\": " << total_train_s << ", \"sec_per_ep\": " << (total_train_s / tot_ep) << ",\n"
                << "  \"peak_rss_mb\": " << get_peak_rss_mb() << ",\n"
                << "  \"tta_views\": " << tta_views << ",\n"
                << "  \"val_1x\": " << val_1x << ", \"val_tta\": " << val_tta << ",\n"
                << "  \"test_1x\": " << te_1x << ", \"test_tta\": " << te_tta << ",\n"
                << "  \"test_top5_1x\": " << te_top5_1x << ", \"test_top5_tta\": " << te_top5_tta << ",\n"
                << "  \"inf_1x_s\": " << inf_1x_s << ", \"inf_1x_ips\": " << (n_te / std::max(1e-6, inf_1x_s))
                << ", \"inf_1x_ms\": " << (1000.0 * inf_1x_s / std::max(1, n_te)) << ",\n"
                << "  \"inf_tta_s\": " << inf_tta_s << ", \"inf_tta_ips\": " << (n_te / std::max(1e-6, inf_tta_s))
                << ", \"inf_tta_ms\": " << (1000.0 * inf_tta_s / std::max(1, n_te)) << "\n}\n";
        }

        std::cout << "\n[FINAL] VAL 1x=" << std::fixed << std::setprecision(2) << val_1x << "% / TTA(" << tta_views << "x)=" << val_tta
                  << "% | TEST 1x=" << te_1x << "% / TTA(" << tta_views << "x)=" << te_tta << "%"
                  << " | K=" << model.total_clauses() << " | Stripped=" << (model.compact_inference_bytes() / 1048576.0)
                  << " MB | PeakRSS=" << std::setprecision(1) << get_peak_rss_mb() << " MB\n";
        return 0;
    }

    // Legacy non-final-only mode
    if (!save_path.empty() && jr_swa_mode == 1 && jr_epochs > 0) {
        model.save_checkpoint(save_path);
    } else if (!save_path.empty() && (epochs + jr_epochs) > 0) {
        model.load_checkpoint(save_path);
    }
    std::vector<int32_t> sc_1x, sc_tta;
    double top5_1x = 0.0, top5_tta = 0.0;
    double final_1x = eval_vision(model.joint_swa_count > 0, 1, (tta_views <= 1 && !save_scores_path.empty()) ? &sc_1x : nullptr, &top5_1x);
    double final_tta = final_1x;
    if (tta_views > 1) {
        final_tta = eval_vision(model.joint_swa_count > 0, tta_views, !save_scores_path.empty() ? &sc_tta : nullptr, &top5_tta);
    }
    std::cout << "\n[SUMMARY] 1x(NoTTA)=" << std::fixed << std::setprecision(2) << final_1x << "%";
    if (cfg.num_classes >= 20) std::cout << " (Top5=" << top5_1x << "%)";
    if (tta_views > 1) {
        std::cout << " | TTA(" << tta_views << "x)=" << final_tta << "%";
        if (cfg.num_classes >= 20) std::cout << " (Top5=" << top5_tta << "%)";
    }
    std::cout << " | K=" << model.total_clauses()
              << " | TrainTA=" << (model.train_state_bytes() / 1048576.0) << " MB"
              << " | StrippedInf=" << (model.compact_inference_bytes() / 1048576.0) << " MB\n";

    if (!save_scores_path.empty()) {
        save_score_table(save_scores_path, n_eval, cfg.num_classes, tta_views > 1 ? sc_tta : sc_1x);
    }
    return 0;
}
