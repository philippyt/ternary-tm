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
#include "utm_datasets.hpp"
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
    std::vector<std::string> merge_paths;

    int val_split = 0;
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
        else if (a == "--merge-scores") {
            while (i + 1 < argc && argv[i + 1][0] != '-') merge_paths.push_back(argv[++i]);
        }
        else if (a == "--val-split" && i + 1 < argc) val_split = std::stoi(argv[++i]);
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
    }

    omp_set_num_threads(threads);

    if (!merge_paths.empty()) {
        return run_merge_scores(test_path, task == "sparse", val_split, train_path, merge_paths);
    }

    if (task == "sparse") {
        auto tr_all = SparseDataset::load_utms(train_path);
        auto te_ds = SparseDataset::load_utms(test_path);

        int n_train = tr_all.N;
        const SparseDataset* eval_ds = &te_ds;
        int eval_start = 0, eval_n = te_ds.N;
        if (val_split > 0 && val_split < tr_all.N) {
            n_train = tr_all.N - val_split;
            eval_ds = &tr_all;
            eval_start = n_train;
            eval_n = val_split;
        }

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

        std::cout << "[UTM-Sparse] N_tr=" << n_train << " N_ev=" << eval_n
                  << " D=" << tr_all.D << " cls=" << tr_all.num_classes
                  << " K=" << K << " T=" << T << " S=" << S << " L=" << max_inc
                  << " cap=" << sp_grade_cap << " mm=" << sp_min_match
                  << " drop=1/" << d_den << " fdrop=1/" << sp_fdrop_den << "\n" << std::flush;

        std::vector<int> order(n_train);
        std::iota(order.begin(), order.end(), 0);
        SparseFuzzyTM::Workspace ws;
        std::vector<SparseFuzzyTM::Workspace> ev_ws(threads);

        auto eval_sparse = [&](bool use_swa, std::vector<int32_t>* sc_out = nullptr) -> double {
            int ok = 0;
            if (sc_out) sc_out->assign(static_cast<size_t>(eval_n) * eval_ds->num_classes, 0);
            #pragma omp parallel for reduction(+:ok) schedule(static)
            for (int i = 0; i < eval_n; ++i) {
                int tid = omp_get_thread_num();
                int idx = eval_start + i;
                int64_t p0 = eval_ds->indptr[idx], p1 = eval_ds->indptr[idx + 1];
                int pred = model.forward(eval_ds->indices.data() + p0, static_cast<int>(p1 - p0),
                                         ev_ws[tid], 0ULL, use_swa);
                if (pred == eval_ds->labels[idx]) ++ok;
                if (sc_out) {
                    for (int y = 0; y < eval_ds->num_classes; ++y)
                        (*sc_out)[static_cast<size_t>(i) * eval_ds->num_classes + y] = ev_ws[tid].scores[y];
                }
            }
            return 100.0 * ok / std::max(1, eval_n);
        };

        double best_acc = 0.0;
        std::vector<int32_t> best_scores;
        auto t0 = std::chrono::steady_clock::now();

        for (int ep = 1; ep <= epochs + jr_epochs; ++ep) {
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

            if (ep == 1 || ep == epochs || ep == epochs + jr_epochs || (ep % 5 == 0)) {
                double acc_raw = eval_sparse(false);
                std::vector<int32_t> sc;
                double acc_swa = eval_sparse(true, save_scores_path.empty() ? nullptr : &sc);
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (acc_swa >= best_acc) {
                    best_acc = acc_swa;
                    if (!save_scores_path.empty()) best_scores = sc;
                }
                std::cout << "  Ep " << std::setw(2) << ep << (is_jr ? " [JR]" : " [TR]")
                          << " | raw=" << std::fixed << std::setprecision(2) << acc_raw << "%"
                          << " | swa=" << acc_swa << "%"
                          << " | lits=" << model.active_literals()
                          << " | stripped=" << std::setprecision(1) << (model.compact_inference_bytes() / 1024.0) << " KB"
                          << " | " << elapsed << "s\n" << std::flush;
            }
        }
        std::cout << "Best SWA Acc: " << std::fixed << std::setprecision(2) << best_acc
                  << "% | Compact Inference: " << std::setprecision(1) << (model.compact_inference_bytes() / 1024.0) << " KB\n";
        if (!save_scores_path.empty() && !best_scores.empty()) {
            save_score_table(save_scores_path, eval_n, eval_ds->num_classes, best_scores);
        }
        return 0;
    }

    // ==================== UNIFIED VISION TASK ====================
    auto tr_ds = ImageDataset::load_utmi(train_path);
    auto te_ds = ImageDataset::load_utmi(test_path);

    int n_train = static_cast<int>(tr_ds.items.size());
    std::vector<Image> eval_pool;
    if (val_split > 0 && val_split < n_train) {
        eval_pool.assign(tr_ds.items.end() - val_split, tr_ds.items.end());
        n_train -= val_split;
    } else {
        eval_pool = te_ds.items;
    }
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

    std::vector<int> order(n_train);
    std::iota(order.begin(), order.end(), 0);
    FastRNG master_rng(seed + 1337ULL);

    const int batch_sz = (batch_ov > 0) ? batch_ov : std::max(16, threads * 8);
    std::vector<UnifiedVisionTM::Workspace> tr_ws(batch_sz);
    std::vector<Image> batch_imgs(batch_sz);
    std::vector<uint64_t> batch_seeds(batch_sz), batch_cseeds(batch_sz);
    std::vector<UnifiedVisionTM::Workspace> ev_ws(threads);

    auto eval_vision = [&](bool use_swa, int views, std::vector<int32_t>* sc_out = nullptr, double* top5_out = nullptr) -> double {
        if (use_swa) model.prepare_swa_weights();
        int ok = 0, ok5 = 0;
        if (sc_out) sc_out->assign(static_cast<size_t>(n_eval) * cfg.num_classes, 0);
        #pragma omp parallel for reduction(+:ok,ok5) schedule(static)
        for (int i = 0; i < n_eval; ++i) {
            int tid = omp_get_thread_num();
            std::vector<int32_t> row_sc;
            int pred = model.forward_tta(eval_pool[i], ev_ws[tid], use_swa, views, flip, zero_border, &row_sc);
            int lbl = eval_pool[i].label;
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
        if (top5_out) *top5_out = 100.0 * ok5 / std::max(1, n_eval);
        return 100.0 * ok / std::max(1, n_eval);
    };

    auto t0 = std::chrono::steady_clock::now();
    double best_1x = 0.0;

    for (int ep = 1; ep <= epochs + jr_epochs; ++ep) {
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
                model.backward_batch_joint_refine(batch_imgs.data(), tr_ws.data(), bN, master_rng,
                                                  jt_margin, 1U, static_cast<uint32_t>(p_den_jr), w_max_jr);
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
        if (ep == epochs && !save_tr_path.empty()) {
            model.save_checkpoint(save_tr_path);
        }

        // Always report 1x (no-TTA) Top-1 (and Top-5 for >=20 classes); evaluate TTA at final epoch
        double ep_top5 = 0.0;
        double acc_1x = eval_vision(model.joint_swa_count > 0, 1, nullptr, cfg.num_classes >= 20 ? &ep_top5 : nullptr);
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "  Ep " << std::setw(2) << ep << (is_jr ? " [JR]" : " [TR]")
                  << " | tr=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train) << "%"
                  << " | 1x=" << acc_1x << "%";
        if (is_jr && eval_tta_jr > 0 && tta_views > 1 && ((ep - epochs) % eval_tta_jr == 0)) {
            double jr_tta = eval_vision(model.joint_swa_count > 0, tta_views);
            std::cout << " | " << tta_views << "x=" << jr_tta << "%";
        }
        if (cfg.num_classes >= 20) std::cout << " (Top5=" << ep_top5 << "%)";
        std::cout << " | stripped=" << (model.compact_inference_bytes() / 1048576.0) << " MB"
                  << " | " << std::setprecision(1) << elapsed << "s\n" << std::flush;

        if (acc_1x > best_1x) {
            best_1x = acc_1x;
            if (!save_path.empty() && !(jr_swa_mode == 1 && is_jr)) model.save_checkpoint(save_path);
        }
    }

    // For equal-weight JR-SWA, always keep the complete averaged SWA trajectory rather than rolling back early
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
