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
#include "utm_greedy2.hpp"
#include "utm_layered_model.hpp"
#include "utm_model.hpp"
#include "utm_pure_greedy2.hpp"
#include "utm_pure_l1.hpp"
#include "utm_pure_layered.hpp"
#include "utm_sparse_tm.hpp"
#include "utm_zca_dict_model.hpp"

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
    int ablate_mode = 0;  // 0 = Full Ternary Kleene (ours); 1 = Classic Binary 2-TA CoTM; 2 = Binary Inputs + Signed 1-TA + Graded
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

    // Greedy 2-Layer Whitened Ternary knobs
    int g2_nf3 = 12, g2_nf5 = 12;
    int g2_tau_lo = 32, g2_tau_hi = 175;
    int g2_add_v0 = 0;
    int g2_l2_parts = 192;
    int g2_l2_unk_band = 3;
    int g2_l2_concat_l0 = 0;
    int g2_l2_clauses = 28000;
    int g2_l2_T = 5200;
    int g2_l2_epochs = 14;
    int g2_l2_jr_epochs = 10;
    int g2_skip_num = 1, g2_skip_den = 1;
    int zd_tern_atoms = 1;
    int zd_skip_shift = 6;
    int pl_dual_tau = 1;
    int pl_tau2 = 185;
    int g2_cls_map = 1;
    int g2_l2_solo_jr = 4;
    int g2_add_zca = 0;
    int g2_l1_drop_den = 0;
    int g2_l2_jt_margin = -1;
    int g2_l2_cutout = 3;
    int td_mode = 0;       // 0=Greedy, 1=Control C (direct supervised ZCA), 2=Arm A (TD->ZCA), 3=Arm B (TD->ZCA+L1)
    int td_cycles = 0;     // Number of alternating (1 L1-TD + 1 L2-adapt) cycles (equal L2-adapt for Greedy/C!)
    int td_prob_den = 4;   // Low feedback probability denominator (1/den per clause per image)
    int td_final_jr = 6;   // Final Joint JR rounds after alternating cycles
    int sup_zca_ep = 6;    // Direct supervised ZCA epochs for Control C
    std::string l1_load_path, l1_save_path;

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
        else if (a == "--ablate-mode" && i + 1 < argc) ablate_mode = std::stoi(argv[++i]);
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
        else if (a == "--nf3" && i + 1 < argc) g2_nf3 = std::stoi(argv[++i]);
        else if (a == "--nf5" && i + 1 < argc) g2_nf5 = std::stoi(argv[++i]);
        else if (a == "--tau-lo" && i + 1 < argc) g2_tau_lo = std::stoi(argv[++i]);
        else if (a == "--tau-hi" && i + 1 < argc) g2_tau_hi = std::stoi(argv[++i]);
        else if (a == "--add-v0" && i + 1 < argc) g2_add_v0 = std::stoi(argv[++i]);
        else if (a == "--l2-parts" && i + 1 < argc) g2_l2_parts = std::stoi(argv[++i]);
        else if (a == "--l2-unk-band" && i + 1 < argc) g2_l2_unk_band = std::stoi(argv[++i]);
        else if (a == "--l2-concat-l0" && i + 1 < argc) g2_l2_concat_l0 = std::stoi(argv[++i]);
        else if (a == "--l2-clauses" && i + 1 < argc) g2_l2_clauses = std::stoi(argv[++i]);
        else if (a == "--l2-T" && i + 1 < argc) g2_l2_T = std::stoi(argv[++i]);
        else if (a == "--l2-epochs" && i + 1 < argc) g2_l2_epochs = std::stoi(argv[++i]);
        else if (a == "--l2-jr-epochs" && i + 1 < argc) g2_l2_jr_epochs = std::stoi(argv[++i]);
        else if (a == "--l1-skip-num" && i + 1 < argc) g2_skip_num = std::stoi(argv[++i]);
        else if (a == "--l1-skip-den" && i + 1 < argc) g2_skip_den = std::stoi(argv[++i]);
        else if (a == "--tern-atoms" && i + 1 < argc) zd_tern_atoms = std::stoi(argv[++i]);
        else if (a == "--skip-shift" && i + 1 < argc) zd_skip_shift = std::stoi(argv[++i]);
        else if (a == "--dual-tau" && i + 1 < argc) pl_dual_tau = std::stoi(argv[++i]);
        else if (a == "--tau2" && i + 1 < argc) pl_tau2 = std::stoi(argv[++i]);
        else if (a == "--g2-cls-map" && i + 1 < argc) g2_cls_map = std::stoi(argv[++i]);
        else if (a == "--l2-solo-jr" && i + 1 < argc) g2_l2_solo_jr = std::stoi(argv[++i]);
        else if (a == "--g2-add-zca" && i + 1 < argc) g2_add_zca = std::stoi(argv[++i]);
        else if (a == "--g2-l1-drop-den" && i + 1 < argc) g2_l1_drop_den = std::stoi(argv[++i]);
        else if (a == "--l2-jt-margin" && i + 1 < argc) g2_l2_jt_margin = std::stoi(argv[++i]);
        else if (a == "--l2-cutout" && i + 1 < argc) g2_l2_cutout = std::stoi(argv[++i]);
        else if (a == "--td-mode" && i + 1 < argc) td_mode = std::stoi(argv[++i]);
        else if (a == "--td-cycles" && i + 1 < argc) td_cycles = std::stoi(argv[++i]);
        else if (a == "--td-prob-den" && i + 1 < argc) td_prob_den = std::stoi(argv[++i]);
        else if (a == "--td-final-jr" && i + 1 < argc) td_final_jr = std::stoi(argv[++i]);
        else if (a == "--sup-zca-ep" && i + 1 < argc) sup_zca_ep = std::stoi(argv[++i]);
        else if (a == "--l1-load" && i + 1 < argc) l1_load_path = argv[++i];
        else if (a == "--l1-save" && i + 1 < argc) l1_save_path = argv[++i];
    }

    omp_set_num_threads(threads);

    if (!merge_paths.empty()) {
        return run_merge_scores(test_path, task == "sparse", val_split, train_path, merge_paths);
    }

    if (task == "l1probe") {
        auto tr_ds = ImageDataset::load_utmi(train_path);
        int n_tr = static_cast<int>(tr_ds.items.size());
        int vs = (val_split > 0 && val_split < n_tr) ? val_split : 5000;
        std::vector<Image> val_pool(tr_ds.items.end() - vs, tr_ds.items.end());
        n_tr -= vs;
        std::vector<int> train_indices(n_tr);
        std::iota(train_indices.begin(), train_indices.end(), 0);

        std::cout << "=== L1 Trit-Balance + 21-bin Pure-TM Linear Probe (N_tr=" << n_tr
                  << ", N_val=" << val_pool.size() << ") ===\n" << std::flush;

        // 1. [NON-TM K-MEANS REF] Baseline to beat (Coates & Ng P=4 M=128x2 + 16 DC = 272ch)
        {
            FastRNG rng(seed);
            ZCADictionaryEncoder ref_enc;
            ref_enc.fit(tr_ds.items, train_indices, 4, 128, true, 0.1, 32, 175, rng);
            run_l1_trit_and_linear_probe("NON-TM-KMEANS-REF(P4 M128x2)", tr_ds.items, train_indices, val_pool,
                                         tr_ds.num_classes, ref_enc.C_out,
                                         [&](const Image& im, TernaryMap& out) {
                                             ref_enc.encode_to_16x16(im, out, nullptr);
                                         });
        }

        // 2. Pure Pixel-Space Exact ZCA (3x3 + 5x5) -> 16x16x64 Kleene OR-pool (ZERO learning)
        {
            FastRNG rng(seed);
            PureZCAPixelEncoder px_enc;
            px_enc.fit(tr_ds.items, train_indices, 0.1, rng);
            run_l1_trit_and_linear_probe("PureZCAPixel(3x3+5x5 64ch)", tr_ds.items, train_indices, val_pool,
                                         tr_ds.num_classes, px_enc.C_out,
                                         [&](const Image& im, TernaryMap& out) {
                                             TernaryMap m32;
                                             px_enc.encode(im, m32);
                                             px_enc.pool_2x2_kleene(m32, out);
                                         });
        }

        // 3. Pure-Tsetlin Competitive Layer-1 sweep
        struct ProbeCfg { const char* name; int M; int max_inc; int mis; int tau; int pos_pct; int neg_pct; int iters; };
        ProbeCfg cfgs[] = {
            {"PureTM-L1(M128x2 L14 mis1 tau115)", 128, 14, 1, 115, 12, 50, 350000},
            {"PureTM-L1(M128x2 L28 mis1 tau90)",  128, 28, 1,  90, 12, 50, 350000},
            {"PureTM-L1(M128x2 L36 mis1 tau75)",  128, 36, 1,  75, 12, 50, 350000},
            {"PureTM-L1(M128x2 L28 mis2 tau90)",  128, 28, 2,  90, 12, 50, 350000},
            {"PureTM-L1(M256x2 L28 mis1 tau90)",  256, 28, 1,  90, 10, 55, 500000},
        };
        for (const auto& c : cfgs) {
            FastRNG rng(seed);
            PureTMCompetitiveL1 l1;
            l1.fit_unsupervised(tr_ds.items, train_indices, c.M, 4, true, c.tau, 0.1,
                                c.mis, c.max_inc, c.iters, c.pos_pct, c.neg_pct, true, rng);
            run_l1_trit_and_linear_probe(c.name, tr_ds.items, train_indices, val_pool,
                                         tr_ds.num_classes, l1.C_out,
                                         [&](const Image& im, TernaryMap& out) {
                                             std::vector<TernaryPatch128> pbuf;
                                             l1.encode_to_16x16(im, pbuf, out);
                                         });
        }
        return 0;
    }

    if (task == "l1probe2") {
        auto tr_ds = ImageDataset::load_utmi(train_path);
        int n_tr = static_cast<int>(tr_ds.items.size());
        int vs = (val_split > 0 && val_split < n_tr) ? val_split : 5000;
        std::vector<Image> val_pool(tr_ds.items.end() - vs, tr_ds.items.end());
        n_tr -= vs;
        std::vector<int> train_indices(n_tr);
        std::iota(train_indices.begin(), train_indices.end(), 0);

        std::cout << "=== L1 Probe Round 2: Dual-Tau (96-trit) & Higher Literal Budget (N_tr=" << n_tr
                  << ", N_val=" << val_pool.size() << ") ===\n" << std::flush;

        struct P2 { const char* name; int M; int max_inc; bool dt; int t1; int t2; int pos; int neg; int iters; };
        P2 cfgs[] = {
            {"PureTM-L1(M128x2 L42 1tau65)",         128, 42, false, 65, 185, 15, 47, 400000},
            {"PureTM-L1(M128x2 L56 dualTau 55/185)", 128, 56, true,  55, 185, 15, 47, 400000},
            {"PureTM-L1(M128x2 L72 dualTau 45/175)", 128, 72, true,  45, 175, 15, 47, 400000},
            {"PureTM-L1(M256x2 L56 dualTau 55/185)", 256, 56, true,  55, 185, 12, 50, 500000},
        };
        for (const auto& c : cfgs) {
            FastRNG rng(seed);
            PureTMCompetitiveL1 l1;
            l1.fit_unsupervised(tr_ds.items, train_indices, c.M, 4, true, c.t1, 0.1,
                                1, c.max_inc, c.iters, c.pos, c.neg, true, rng, c.dt, c.t2, true);
            run_l1_trit_and_linear_probe(c.name, tr_ds.items, train_indices, val_pool,
                                         tr_ds.num_classes, l1.C_out,
                                         [&](const Image& im, TernaryMap& out) {
                                             std::vector<TernaryPatch128> pbuf;
                                             l1.encode_to_16x16(im, pbuf, out);
                                         });
        }
        return 0;
    }

    if (task == "purel1") {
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
        const int n_train = static_cast<int>(train_indices.size());
        const std::vector<Image>& eval_pool = (!val_pool.empty()) ? val_pool : te_ds.items;
        const bool is_gray = (tr_ds.C == 1);
        const bool flip = (allow_flip >= 0) ? (allow_flip != 0) : (!is_gray);
        const bool jitter = (allow_jitter >= 0) ? (allow_jitter != 0) : (!is_gray);
        const bool zero_border = is_gray;

        PureLayeredConfig pc;
        pc.H = tr_ds.H; pc.W = tr_ds.W; pc.C = tr_ds.C;
        pc.num_classes = tr_ds.num_classes;
        pc.seed = seed;
        pc.l1_p1 = l1_p1; pc.l1_m1 = l1_m1;
        pc.l1_p2 = l1_p2; pc.l1_m2 = l1_m2;
        pc.dual_tau = (pl_dual_tau != 0);
        pc.tau1_q8 = l1_tau;
        pc.tau2_q8 = pl_tau2;
        pc.eps_zca = l1_eps;
        pc.l1_mis_pen = l1_mis;
        pc.l1_max_inc = l1_max_inc;
        pc.l1_iters = l1_iters;
        pc.l1_pos_pct = l1_pos_pct;
        pc.l1_neg_pct = l1_neg_pct;
        pc.use_skip = (use_skip != 0);
        pc.skip_shift = zd_skip_shift;
        pc.cutout_size = cutout;
        pc.use_subspace_routing = (subspace_ov != 0);

        if (clauses_ov > 0) {
            double r = static_cast<double>(clauses_ov) / 28000.0;
            pc.k_mid   = std::max(pc.num_classes * 2, static_cast<int>(7000 * r));
            pc.k_d2    = std::max(pc.num_classes * 2, static_cast<int>(6000 * r));
            pc.k_k5    = std::max(pc.num_classes * 2, static_cast<int>(6000 * r));
            pc.k_wide  = std::max(pc.num_classes * 2, static_cast<int>(4000 * r));
            pc.k_wide2 = std::max(pc.num_classes * 2, static_cast<int>(3000 * r));
            pc.k_pyr   = std::max(pc.num_classes * 2, static_cast<int>(2000 * r));
        }
        if (t_margin_ov > 0) pc.T_margin = t_margin_ov;
        if (s_den_ov > 1) pc.spec_den = static_cast<uint32_t>(s_den_ov);
        if (max_inc_ov > 0) pc.max_inc = max_inc_ov;
        if (drop_den_ov >= 0) { pc.drop_den = static_cast<uint32_t>(drop_den_ov); pc.drop_num = (drop_den_ov > 1) ? 1U : 0U; }
        if (neg_hard_ov >= 0) pc.neg_hard_pct = neg_hard_ov;

        auto t_l1_0 = std::chrono::steady_clock::now();
        PureTMLayeredModel model;
        model.fit_layer1_and_init(pc, tr_ds.items, train_indices);
        double l1_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l1_0).count();

        const int T_jr = (jt_margin_ov > 0) ? jt_margin_ov : (pc.T_margin * 5);
        const int comb_T = pc.T_margin * std::max(1, comb_tr_mult);
        std::cout << "[UTM-PureL1] " << pc.H << "x" << pc.W << "x" << pc.C << " (" << pc.num_classes << " cls)"
                  << " | N_tr=" << n_train << " N_ev=" << eval_pool.size() << (val_split > 0 ? " [VAL]" : " [TEST]")
                  << " | PureTM-L1(C_map=" << model.C_map << ", fit=" << std::fixed << std::setprecision(1) << l1_s << "s)"
                  << " | L2_K=" << model.total_l2_clauses() << " | skip=" << pc.use_skip
                  << " | T=" << pc.T_margin << " T_jr=" << T_jr << " | threads=" << threads << "\n" << std::flush;

        std::vector<int> order = train_indices;
        FastRNG master_rng(seed + 1337ULL);
        const int batch_sz = (batch_ov > 0) ? batch_ov : std::max(16, threads * 4);
        std::vector<PureTMLayeredModel::Workspace> tr_ws(batch_sz), ev_ws(threads);
        std::vector<Image> batch_imgs(batch_sz);
        std::vector<uint64_t> batch_seeds(batch_sz), batch_cseeds(batch_sz), aug_seeds(batch_sz);

        auto eval_pl = [&](const std::vector<Image>& pool, bool use_swa, int views, bool use_centre,
                           std::vector<int32_t>* sc_out = nullptr) -> double {
            if (pool.empty()) return -1.0;
            if (use_swa) model.prepare_swa_weights();
            const int np = static_cast<int>(pool.size());
            int ok = 0;
            if (sc_out) sc_out->assign(static_cast<size_t>(np) * pc.num_classes, 0);
            #pragma omp parallel for reduction(+:ok) schedule(static)
            for (int i = 0; i < np; ++i) {
                int tid = omp_get_thread_num();
                std::vector<int32_t> row_sc;
                int pred = model.forward_tta(pool[i], ev_ws[tid], use_swa, views, flip, zero_border,
                                             use_centre, sc_out ? &row_sc : nullptr);
                if (pred == pool[i].label) ++ok;
                if (sc_out) std::copy(row_sc.begin(), row_sc.end(), sc_out->data() + static_cast<size_t>(i) * pc.num_classes);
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
            int cur_cut = is_jr ? std::max(0, pc.cutout_size - 1) : pc.cutout_size;
            int tr_ok = 0;
            const bool need_seed = (!is_jr) || (jr_drop_den > 1);
            for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
                int bN = std::min(batch_sz, n_train - b0);
                for (int b = 0; b < bN; ++b) {
                    aug_seeds[b] = master_rng.next_u64() | 1ULL;
                    batch_seeds[b] = need_seed ? (master_rng.next_u64() | 1ULL) : 0ULL;
                    batch_cseeds[b] = cur_cut > 0 ? (master_rng.next_u64() | 1ULL) : 0ULL;
                }
                #pragma omp parallel for schedule(static) reduction(+:tr_ok)
                for (int b = 0; b < bN; ++b) {
                    FastRNG arng(aug_seeds[b]);
                    batch_imgs[b] = augment_image(tr_ds.items[order[b0 + b]], arng, flip, cur_sh, cur_dg, jitter, zero_border);
                    int pred = model.forward(batch_imgs[b], tr_ws[b], batch_seeds[b], false, cur_cut, batch_cseeds[b], false);
                    if (pred == batch_imgs[b].label) ++tr_ok;
                }
                if (!is_jr) {
                    int cp = (comb_tr_ep > 0 && ep >= comb_tr_ep) ? comb_tr_pct : 0;
                    model.backward_batch_tr(batch_imgs.data(), tr_ws.data(), bN, master_rng, cp > 0 ? comb_T : 0, cp);
                } else {
                    model.backward_batch_tm_jr(batch_imgs.data(), tr_ws.data(), bN, master_rng, T_jr, w_max_jr);
                }
                if ((b0 + bN) % 10000 < batch_sz && (ep >= 2 || is_jr)) model.accumulate_swa();
            }
            if (is_jr) model.decay_weights(64);
            if (ep >= 2 || is_jr) model.accumulate_swa();

            double acc_1x = eval_pl(eval_pool, model.joint_swa_count > 0, 1, false);
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  Ep " << std::setw(2) << ep << (is_jr ? " [JR-TM]" : " [TR]")
                      << " | tr=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train) << "%"
                      << " | 1x=" << acc_1x << "%"
                      << " | stripped=" << (model.compact_inference_bytes() / 1048576.0) << " MB"
                      << " | " << std::setprecision(1) << elapsed << "s\n" << std::flush;
        }

        const bool swa_fin = (model.joint_swa_count > 0);
        model.compute_train_centring(tr_ds.items, train_indices, swa_fin, 5000);
        std::vector<int32_t> sc_ev, sc_te;
        double ev_1x_raw = eval_pl(eval_pool, swa_fin, 1, false);
        double ev_1x_cen = eval_pl(eval_pool, swa_fin, 1, true);
        double ev_tta_raw = (tta_views > 1) ? eval_pl(eval_pool, swa_fin, tta_views, false) : ev_1x_raw;
        double ev_tta_cen = (tta_views > 1)
                          ? eval_pl(eval_pool, swa_fin, tta_views, true, !save_val_scores_path.empty() ? &sc_ev : nullptr)
                          : ev_1x_cen;
        if (!save_val_scores_path.empty() && !sc_ev.empty())
            save_score_table(save_val_scores_path, static_cast<int>(eval_pool.size()), pc.num_classes, sc_ev);

        double te_1x = -1.0, te_tta = -1.0;
        if (final_only || val_pool.empty()) {
            te_1x = eval_pl(te_ds.items, swa_fin, 1, true);
            te_tta = (tta_views > 1)
                   ? eval_pl(te_ds.items, swa_fin, tta_views, true, !save_scores_path.empty() ? &sc_te : nullptr)
                   : te_1x;
            if (!save_scores_path.empty() && !sc_te.empty())
                save_score_table(save_scores_path, static_cast<int>(te_ds.items.size()), pc.num_classes, sc_te);
        }
        std::cout << "\n[FINAL-PUREL1] EV raw=" << std::fixed << std::setprecision(2) << ev_1x_raw << "%/" << ev_tta_raw
                  << "% | EV train-centred=" << ev_1x_cen << "%/" << ev_tta_cen
                  << "% | TEST(centred)=" << te_1x << "%/" << te_tta
                  << "% | TotalK=" << model.total_clauses()
                  << " | Stripped=" << (model.compact_inference_bytes() / 1048576.0)
                  << " MB | PeakRSS=" << std::setprecision(1) << get_peak_rss_mb() << " MB\n";
        return 0;
    }

    if (task == "pureg2") {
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
        const int n_train = static_cast<int>(train_indices.size());
        const std::vector<Image>& eval_pool = (!val_pool.empty()) ? val_pool : te_ds.items;
        const bool is_gray = (tr_ds.C == 1);
        const bool flip = (allow_flip >= 0) ? (allow_flip != 0) : (!is_gray);
        const bool jitter = (allow_jitter >= 0) ? (allow_jitter != 0) : (!is_gray);
        const bool zero_border = is_gray;

        // Configure Layer 1 (UnifiedVisionTM)
        VisionConfig vcfg;
        vcfg.H = tr_ds.H; vcfg.W = tr_ds.W; vcfg.C = tr_ds.C;
        vcfg.num_classes = tr_ds.num_classes;
        vcfg.seed = seed;
        vcfg.cutout_size = cutout;
        vcfg.use_subspace_routing = (subspace_ov != 0);
        vcfg.view_mode = view_mode;
        vcfg.dense_k5 = (dense_k5 != 0);
        vcfg.bit_max_mis = -1; // Always bit-exact CSA so bit_pair is populated for L2!
        vcfg.hires_clauses = 5500; vcfg.hires2_clauses = 5500; vcfg.mid_clauses = 5500;
        vcfg.coarse_clauses = 4500; vcfg.wide_clauses = 3000; vcfg.pyr_clauses = 3000;
        vcfg.T_margin = 4000;
        if (clauses_ov > 0) {
            double r = static_cast<double>(clauses_ov) / 27000.0;
            vcfg.hires_clauses  = std::max(vcfg.num_classes * 2, static_cast<int>(5500 * r));
            vcfg.hires2_clauses = std::max(vcfg.num_classes * 2, static_cast<int>(5500 * r));
            vcfg.mid_clauses    = std::max(vcfg.num_classes * 2, static_cast<int>(5500 * r));
            vcfg.coarse_clauses = std::max(vcfg.num_classes * 2, static_cast<int>(4500 * r));
            vcfg.wide_clauses   = std::max(vcfg.num_classes * 2, static_cast<int>(3000 * r));
            vcfg.pyr_clauses    = std::max(vcfg.num_classes * 2, static_cast<int>(3000 * r));
        }
        if (t_margin_ov > 0) vcfg.T_margin = t_margin_ov;
        if (s_den_ov > 1) vcfg.spec_den = static_cast<uint32_t>(s_den_ov);
        if (max_inc_ov > 0) vcfg.max_inc = max_inc_ov;
        if (drop_den_ov >= 0) { vcfg.drop_den = static_cast<uint32_t>(drop_den_ov); vcfg.drop_num = (drop_den_ov > 1) ? 1U : 0U; }
        if (neg_hard_ov >= 0) vcfg.neg_hard_pct = neg_hard_ov;

        PureGreedy2TM model;
        model.l1.init(vcfg);

        const int batch_sz = (batch_ov > 0) ? batch_ov : std::max(16, threads * 4);
        std::vector<int> order = train_indices;
        FastRNG master_rng(seed + 1337ULL);
        auto t0 = std::chrono::steady_clock::now();

        if (!l1_load_path.empty()) {
            model.l1.load_checkpoint(l1_load_path);
            std::cout << "[UTM-PureG2] Loaded frozen L1 checkpoint: " << l1_load_path
                      << " (K_L1=" << model.l1.total_clauses() << ", "
                      << std::fixed << std::setprecision(2) << (model.l1.compact_inference_bytes() / 1048576.0)
                      << " MB)\n" << std::flush;
        } else {
            const int T_jr1 = (jt_margin_ov > 0) ? jt_margin_ov : (vcfg.T_margin * 5);
            const int comb_T1 = vcfg.T_margin * std::max(1, comb_tr_mult);
            std::cout << "[UTM-PureG2 Stage 1: Train L1] view=" << vcfg.view_mode << (vcfg.dense_k5 ? "+k5" : "")
                      << " | K_L1=" << model.l1.total_clauses() << " | T=" << vcfg.T_margin << " T_jr=" << T_jr1
                      << " | epochs=" << epochs << "+" << jr_epochs << " (pure TM ±1 JR)\n" << std::flush;

            std::vector<UnifiedVisionTM::Workspace> tr1_ws(batch_sz), ev1_ws(threads);
            std::vector<Image> bimgs(batch_sz);
            std::vector<uint64_t> aseeds(batch_sz), bseeds(batch_sz), cseeds(batch_sz);

            for (int ep = 1; ep <= epochs + jr_epochs; ++ep) {
                const bool is_jr = (ep > epochs);
                if (ep == epochs + 1) {
                    if (jr_drop_den > 1) model.l1.set_drop(1U, static_cast<uint32_t>(jr_drop_den));
                    else model.l1.set_drop(0, 0);
                    if (jr_swa_mode == 1) model.l1.reset_swa(true);
                }
                for (int i = n_train - 1; i > 0; --i)
                    std::swap(order[i], order[static_cast<int>(master_rng.bounded(static_cast<uint32_t>(i + 1)))]);
                int cur_sh = is_jr ? std::max(1, max_shift - 1) : max_shift;
                int cur_dg = is_jr ? (max_deg / 2) : max_deg;
                int cur_cut = is_jr ? std::max(0, vcfg.cutout_size - 2) : vcfg.cutout_size;
                int tr_ok = 0;
                const bool need_seed = (!is_jr) || (jr_drop_den > 1);
                for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
                    int bN = std::min(batch_sz, n_train - b0);
                    for (int b = 0; b < bN; ++b) {
                        aseeds[b] = master_rng.next_u64() | 1ULL;
                        bseeds[b] = need_seed ? (master_rng.next_u64() | 1ULL) : 0ULL;
                        cseeds[b] = cur_cut > 0 ? (master_rng.next_u64() | 1ULL) : 0ULL;
                    }
                    #pragma omp parallel for schedule(static) reduction(+:tr_ok)
                    for (int b = 0; b < bN; ++b) {
                        FastRNG ar(aseeds[b]);
                        bimgs[b] = augment_image(tr_ds.items[order[b0 + b]], ar, flip, cur_sh, cur_dg, jitter, zero_border);
                        int pred = model.l1.forward(bimgs[b], tr1_ws[b], bseeds[b], false, cur_cut, cseeds[b]);
                        if (pred == bimgs[b].label) ++tr_ok;
                    }
                    if (!is_jr) {
                        int cp = (comb_tr_ep > 0 && ep >= comb_tr_ep) ? comb_tr_pct : 0;
                        model.l1.backward_batch_and_update(bimgs.data(), tr1_ws.data(), bN, master_rng, cp > 0 ? comb_T1 : 0, cp);
                    } else {
                        model.l1.backward_batch_tm_refine(bimgs.data(), tr1_ws.data(), bN, master_rng, T_jr1, w_max_jr);
                    }
                    if ((b0 + bN) % 10000 < batch_sz && (ep >= 2 || is_jr)) model.l1.accumulate_swa();
                }
                if (is_jr) model.l1.decay_weights(64);
                if (ep >= 2 || is_jr) model.l1.accumulate_swa();

                if (model.l1.joint_swa_count > 0) model.l1.prepare_swa_weights();
                int ok = 0;
                #pragma omp parallel for reduction(+:ok) schedule(static)
                for (int i = 0; i < static_cast<int>(eval_pool.size()); ++i) {
                    int tid = omp_get_thread_num();
                    if (model.l1.forward(eval_pool[i], ev1_ws[tid], 0ULL, model.l1.joint_swa_count > 0, 0, 0ULL) == eval_pool[i].label) ++ok;
                }
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  L1 Ep " << std::setw(2) << ep << (is_jr ? " [JR-TM]" : " [TR]")
                          << " | tr=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train) << "%"
                          << " | 1x=" << (100.0 * ok / eval_pool.size()) << "%"
                          << " | " << std::setprecision(1) << el << "s\n" << std::flush;
            }
            if (!l1_save_path.empty()) {
                model.l1.save_checkpoint(l1_save_path);
                std::cout << "  Saved frozen L1 checkpoint: " << l1_save_path << "\n" << std::flush;
            }
        }

        // Evaluate frozen L1 solo (1x and TTA)
        model.l1.prepare_swa_weights();
        double l1_ev_1x = 0.0, l1_ev_tta = 0.0;
        {
            std::vector<UnifiedVisionTM::Workspace> ev1_ws(threads);
            int ok1 = 0, okt = 0;
            #pragma omp parallel for reduction(+:ok1,okt) schedule(static)
            for (int i = 0; i < static_cast<int>(eval_pool.size()); ++i) {
                int tid = omp_get_thread_num();
                if (model.l1.forward(eval_pool[i], ev1_ws[tid], 0ULL, true, 0, 0ULL) == eval_pool[i].label) ++ok1;
                if (tta_views > 1 && model.l1.forward_tta(eval_pool[i], ev1_ws[tid], true, tta_views, flip, zero_border) == eval_pool[i].label) ++okt;
            }
            l1_ev_1x = 100.0 * ok1 / eval_pool.size();
            l1_ev_tta = (tta_views > 1) ? (100.0 * okt / eval_pool.size()) : l1_ev_1x;
            std::cout << "\n[FROZEN L1 SOLO] K_L1=" << model.l1.total_clauses()
                      << " (" << std::fixed << std::setprecision(2) << (model.l1.compact_inference_bytes() / 1048576.0) << " MB)"
                      << " | EV 1x=" << l1_ev_1x << "% / TTA(" << tta_views << "x)=" << l1_ev_tta << "%\n\n" << std::flush;
        }

        // Stage 1.5: Freeze L1, calibrate balanced L1 part maps, run MANDATORY Trit + Linear Probe Gate, init L2!
        PureGreedy2Config g2c;
        g2c.num_classes = tr_ds.num_classes;
        g2c.m_parts = g2_l2_parts;
        g2c.pos_pct = l1_pos_pct;
        g2c.neg_pct = l1_neg_pct;
        g2c.use_cls_map = (g2_cls_map != 0);
        g2c.zca_l1_m = g2_add_zca;
        g2c.sup_zca_epochs = (td_mode == 1) ? sup_zca_ep : 0;
        g2c.sup_zca_prob_den = td_prob_den;
        g2c.l1_tr_drop_den = g2_l1_drop_den;
        g2c.use_l1_skip = true;
        g2c.l1_skip_num = g2_skip_num;
        g2c.l1_skip_den = g2_skip_den;
        g2c.T_margin = g2_l2_T;
        g2c.spec_den = (s_den_ov > 1) ? static_cast<uint32_t>(s_den_ov) : 128U;
        g2c.max_inc = (max_inc_ov > 0) ? max_inc_ov : 40;
        g2c.cutout_size = g2_l2_cutout;
        g2c.seed = seed;
        if (g2_l2_clauses > 0) {
            double r = static_cast<double>(g2_l2_clauses) / 14000.0;
            g2c.k_mid   = std::max(g2c.num_classes * 2, static_cast<int>(3500 * r));
            g2c.k_d2    = std::max(g2c.num_classes * 2, static_cast<int>(3000 * r));
            g2c.k_k5    = std::max(g2c.num_classes * 2, static_cast<int>(3000 * r));
            g2c.k_wide  = std::max(g2c.num_classes * 2, static_cast<int>(2000 * r));
            g2c.k_wide2 = std::max(g2c.num_classes * 2, static_cast<int>(1500 * r));
            g2c.k_pyr   = std::max(g2c.num_classes * 2, static_cast<int>(1000 * r));
        }

        model.freeze_l1_and_init_l2(g2c, tr_ds.items, train_indices, eval_pool);

        const int T_jr2_solo  = g2c.T_margin * 5;
        const int T_jr2_joint = (g2_l2_jt_margin > 0) ? g2_l2_jt_margin
                              : ((jt_margin_ov > 0) ? jt_margin_ov : (g2c.T_margin * 8));
        const int comb_T2     = g2c.T_margin * std::max(1, comb_tr_mult);
        std::cout << "[UTM-PureG2 Stage 2: Train L2 on Frozen L1] C_l2=" << model.C_l2
                  << " | K_L1=" << model.l1.total_clauses() << " + K_L2=" << model.total_l2_clauses()
                  << " = TotalK=" << (model.l1.total_clauses() + model.total_l2_clauses())
                  << " (" << std::fixed << std::setprecision(2) << (model.total_compact_bytes() / 1048576.0) << " MB)"
                  << " | L2_TR=" << g2_l2_epochs << " + SoloJR=" << g2_l2_solo_jr << " + JointJR=" << g2_l2_jr_epochs
                  << " | T_l2=" << g2c.T_margin << " T_jr_joint=" << T_jr2_joint << "\n" << std::flush;

        std::vector<PureGreedy2TM::Workspace> tr2_ws(batch_sz), ev2_ws(threads);
        std::vector<Image> bimgs(batch_sz);
        std::vector<uint64_t> aseeds(batch_sz), bseeds(batch_sz), cseeds(batch_sz);

        auto eval_g2 = [&](const std::vector<Image>& pool, bool use_swa, bool inc_skip, int views, bool use_cen,
                           double* l2_solo_out = nullptr, std::vector<int32_t>* sc_out = nullptr) -> double {
            if (pool.empty()) return -1.0;
            if (use_swa) model.prepare_l2_swa();
            const int np = static_cast<int>(pool.size());
            int ok_j = 0, ok_2 = 0;
            if (sc_out) sc_out->assign(static_cast<size_t>(np) * g2c.num_classes, 0);
            #pragma omp parallel for reduction(+:ok_j,ok_2) schedule(static)
            for (int i = 0; i < np; ++i) {
                int tid = omp_get_thread_num();
                std::vector<int32_t> sj, s2;
                int pred = model.forward_tta(pool[i], ev2_ws[tid], use_swa, inc_skip, views, flip, zero_border,
                                             use_cen, sc_out ? &sj : nullptr, l2_solo_out ? &s2 : nullptr, nullptr);
                if (pred == pool[i].label) ++ok_j;
                if (l2_solo_out) {
                    int b2 = 0;
                    for (int y = 1; y < g2c.num_classes; ++y) if (s2[y] > s2[b2]) b2 = y;
                    if (b2 == pool[i].label) ++ok_2;
                }
                if (sc_out) std::copy(sj.begin(), sj.end(), sc_out->data() + static_cast<size_t>(i) * g2c.num_classes);
            }
            if (l2_solo_out) *l2_solo_out = 100.0 * ok_2 / std::max(1, np);
            return 100.0 * ok_j / std::max(1, np);
        };

        const int tot_ep2 = g2_l2_epochs + g2_l2_solo_jr + g2_l2_jr_epochs;
        for (int ep = 1; ep <= tot_ep2; ++ep) {
            const bool is_tr = (ep <= g2_l2_epochs);
            const bool is_solo_jr = (!is_tr && ep <= g2_l2_epochs + g2_l2_solo_jr);
            const bool is_joint_jr = (ep > g2_l2_epochs + g2_l2_solo_jr);

            if (ep == g2_l2_epochs + 1) {
                if (jr_drop_den > 1) model.set_l2_drop(1U, static_cast<uint32_t>(jr_drop_den));
                else model.set_l2_drop(0, 0);
                model.reset_l2_swa(true);
            } else if (ep == g2_l2_epochs + g2_l2_solo_jr + 1) {
                if (jr_drop_den > 1) model.set_l2_drop(1U, static_cast<uint32_t>(jr_drop_den));
                else model.set_l2_drop(0, 0);
                model.reset_l2_swa(true);
            }

            for (int i = n_train - 1; i > 0; --i)
                std::swap(order[i], order[static_cast<int>(master_rng.bounded(static_cast<uint32_t>(i + 1)))]);

            int cur_sh = is_tr ? max_shift : std::max(1, max_shift - 1);
            int cur_dg = is_tr ? max_deg : (max_deg / 2);
            int cur_cut = is_tr ? g2c.cutout_size : std::max(0, g2c.cutout_size - 1);
            int tr_ok = 0;
            const bool need_seed = is_tr || (jr_drop_den > 1);
            for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
                int bN = std::min(batch_sz, n_train - b0);
                for (int b = 0; b < bN; ++b) {
                    aseeds[b] = master_rng.next_u64() | 1ULL;
                    bseeds[b] = need_seed ? (master_rng.next_u64() | 1ULL) : 0ULL;
                    cseeds[b] = cur_cut > 0 ? (master_rng.next_u64() | 1ULL) : 0ULL;
                }
                #pragma omp parallel for schedule(static) reduction(+:tr_ok)
                for (int b = 0; b < bN; ++b) {
                    FastRNG ar(aseeds[b]);
                    bimgs[b] = augment_image(tr_ds.items[order[b0 + b]], ar, flip, cur_sh, cur_dg, jitter, zero_border);
                    int pred = model.forward_l2(bimgs[b], tr2_ws[b], bseeds[b], false, is_joint_jr, cur_cut, cseeds[b], false);
                    if (pred == bimgs[b].label) ++tr_ok;
                }
                if (is_tr) {
                    int cp = (comb_tr_ep > 0 && ep >= comb_tr_ep) ? comb_tr_pct : 0;
                    model.backward_batch_l2_tr(bimgs.data(), tr2_ws.data(), bN, master_rng, cp > 0 ? comb_T2 : 0, cp);
                } else if (is_solo_jr) {
                    model.backward_batch_l2_tm_jr(bimgs.data(), tr2_ws.data(), bN, master_rng, T_jr2_solo, w_max_jr, false);
                } else {
                    model.backward_batch_l2_tm_jr(bimgs.data(), tr2_ws.data(), bN, master_rng, T_jr2_joint, w_max_jr, true);
                }
                if ((b0 + bN) % 10000 < batch_sz && (ep >= 2 || !is_tr)) model.accumulate_l2_swa();
            }
            if (!is_tr) model.decay_l2_weights(64);
            if (ep >= 2 || !is_tr) model.accumulate_l2_swa();

            double l2_solo = 0.0;
            double acc_j = eval_g2(eval_pool, model.joint_swa_count > 0, is_joint_jr, 1, false, &l2_solo);
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const char* ph = is_tr ? " [L2-TR]  " : (is_solo_jr ? " [L2-SJR] " : " [L1+L2JR]");
            std::cout << "  L2 Ep " << std::setw(2) << ep << ph
                      << " | tr=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train) << "%"
                      << " | L2solo=" << l2_solo << "%"
                      << " | " << (is_joint_jr ? "L1+L2(1x)=" : "Cur(1x)=") << acc_j << "%"
                      << " | " << std::setprecision(1) << el << "s\n" << std::flush;
        }

        // Optional Alternating Top-Down Refinement Phase (equal L2 update budget across Greedy/C/A/B!)
        if (td_cycles > 0) {
            const bool do_td_zca = (td_mode == 2 || td_mode == 3);
            const bool do_td_l1  = (td_mode == 3);
            const char* mname = (td_mode == 0) ? "Greedy(EqualBudget)"
                              : (td_mode == 1) ? "Control-C(SupZCA)"
                              : (td_mode == 2) ? "Arm-A(TD->ZCA)"
                                               : "Arm-B(TD->ZCA+L1)";
            std::cout << "\n[TD-PHASE " << mname << "] cycles=" << td_cycles
                      << " final_jr=" << td_final_jr << " td_prob=1/" << td_prob_den << "\n" << std::flush;

            for (int cy = 1; cy <= td_cycles; ++cy) {
                // Step 1 (Arms A & B ONLY): Unfreeze L1 (ZCA / ZCA+L1 parts), keep L2 FROZEN, run 1 top-down epoch!
                if (do_td_zca || do_td_l1) {
                    model.set_l2_drop(0, 0);
                    model.prepare_l2_swa();
                    for (int i = n_train - 1; i > 0; --i)
                        std::swap(order[i], order[static_cast<int>(master_rng.bounded(static_cast<uint32_t>(i + 1)))]);
                    PureGreedy2TM::TopDownStats td_st;
                    int tr_ok = 0;
                    for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
                        int bN = std::min(batch_sz, n_train - b0);
                        for (int b = 0; b < bN; ++b) aseeds[b] = master_rng.next_u64() | 1ULL;
                        #pragma omp parallel for schedule(static) reduction(+:tr_ok)
                        for (int b = 0; b < bN; ++b) {
                            FastRNG ar(aseeds[b]);
                            bimgs[b] = augment_image(tr_ds.items[order[b0 + b]], ar, flip, std::max(1, max_shift - 1), max_deg / 2, jitter, zero_border);
                            // L2 frozen (SWA weights), L1 uses stochastic dropout to reflect val errors!
                            int pred = model.forward_l2(bimgs[b], tr2_ws[b], (g2c.l1_tr_drop_den > 1) ? (aseeds[b] ^ 0x999ULL) : 0ULL,
                                                        true, true, 0, 0ULL, false);
                            if (pred == bimgs[b].label) ++tr_ok;
                        }
                        model.topdown_l1_batch(bimgs.data(), tr2_ws.data(), bN, master_rng,
                                               T_jr2_joint, do_td_zca, do_td_l1, td_prob_den, td_st);
                    }
                    // Strictly train-only threshold recalibration after L1 clause updates (prevents threshold shift drift!)
                    if (do_td_zca && model.has_zca_l1) {
                        model.zca_l1.recalibrate_thresholds(tr_ds.items, train_indices, 15, 47, master_rng);
                    }
                    if (do_td_l1) {
                        model.extractor.recalibrate_thresholds(model.l1, tr_ds.items, train_indices, g2c.pos_pct, g2c.neg_pct, master_rng);
                    }
                    double l2_solo = 0.0;
                    double acc_j = eval_g2(eval_pool, true, true, 1, false, &l2_solo);
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::cout << "  Cy " << cy << " [L1-TD]   | tr=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train)
                              << "% | L2solo=" << l2_solo << "% | L1+L2(1x)=" << acc_j
                              << "% | zca(T1/T2)=" << td_st.zca_t1 << "/" << td_st.zca_t2
                              << " l1(T1/T2)=" << td_st.l1_t1 << "/" << td_st.l1_t2
                              << " | " << std::setprecision(1) << el << "s\n" << std::flush;
                }

                // Step 2 (ALL 4 ARMS — exact equal L2 update count!): Freeze L1, run 1 L2-adapt TR epoch!
                model.set_l2_drop(1U, 4U);
                for (int i = n_train - 1; i > 0; --i)
                    std::swap(order[i], order[static_cast<int>(master_rng.bounded(static_cast<uint32_t>(i + 1)))]);
                int tr_ok = 0;
                for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
                    int bN = std::min(batch_sz, n_train - b0);
                    for (int b = 0; b < bN; ++b) {
                        aseeds[b] = master_rng.next_u64() | 1ULL;
                        bseeds[b] = master_rng.next_u64() | 1ULL;
                        cseeds[b] = g2c.cutout_size > 0 ? (master_rng.next_u64() | 1ULL) : 0ULL;
                    }
                    #pragma omp parallel for schedule(static) reduction(+:tr_ok)
                    for (int b = 0; b < bN; ++b) {
                        FastRNG ar(aseeds[b]);
                        bimgs[b] = augment_image(tr_ds.items[order[b0 + b]], ar, flip, max_shift, max_deg, jitter, zero_border);
                        int pred = model.forward_l2(bimgs[b], tr2_ws[b], bseeds[b], false, true, g2c.cutout_size, cseeds[b], false);
                        if (pred == bimgs[b].label) ++tr_ok;
                    }
                    model.backward_batch_l2_tr(bimgs.data(), tr2_ws.data(), bN, master_rng, comb_T2, comb_tr_pct);
                }
                double l2_solo = 0.0;
                double acc_j = eval_g2(eval_pool, false, true, 1, false, &l2_solo);
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  Cy " << cy << " [L2-ADAPT]| tr=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train)
                          << "% | L2solo=" << l2_solo << "% | L1+L2(1x)=" << acc_j
                          << "% | " << std::setprecision(1) << el << "s\n" << std::flush;
            }

            // Final Joint JR rounds with clean equal-weight SWA (exact same for all 4 arms!)
            if (jr_drop_den > 1) model.set_l2_drop(1U, static_cast<uint32_t>(jr_drop_den));
            else model.set_l2_drop(0, 0);
            model.reset_l2_swa(true);
            for (int fep = 1; fep <= td_final_jr; ++fep) {
                for (int i = n_train - 1; i > 0; --i)
                    std::swap(order[i], order[static_cast<int>(master_rng.bounded(static_cast<uint32_t>(i + 1)))]);
                int tr_ok = 0;
                const bool need_seed = (jr_drop_den > 1);
                int cur_cut = std::max(0, g2c.cutout_size - 1);
                for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
                    int bN = std::min(batch_sz, n_train - b0);
                    for (int b = 0; b < bN; ++b) {
                        aseeds[b] = master_rng.next_u64() | 1ULL;
                        bseeds[b] = need_seed ? (master_rng.next_u64() | 1ULL) : 0ULL;
                        cseeds[b] = cur_cut > 0 ? (master_rng.next_u64() | 1ULL) : 0ULL;
                    }
                    #pragma omp parallel for schedule(static) reduction(+:tr_ok)
                    for (int b = 0; b < bN; ++b) {
                        FastRNG ar(aseeds[b]);
                        bimgs[b] = augment_image(tr_ds.items[order[b0 + b]], ar, flip, std::max(1, max_shift - 1), max_deg / 2, jitter, zero_border);
                        int pred = model.forward_l2(bimgs[b], tr2_ws[b], bseeds[b], false, true, cur_cut, cseeds[b], false);
                        if (pred == bimgs[b].label) ++tr_ok;
                    }
                    model.backward_batch_l2_tm_jr(bimgs.data(), tr2_ws.data(), bN, master_rng, T_jr2_joint, w_max_jr, true);
                    if ((b0 + bN) % 10000 < batch_sz) model.accumulate_l2_swa();
                }
                model.decay_l2_weights(64);
                model.accumulate_l2_swa();
                double l2_solo = 0.0;
                double acc_j = eval_g2(eval_pool, true, true, 1, false, &l2_solo);
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  FinJR " << std::setw(2) << fep << "       | tr=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train)
                          << "% | L2solo=" << l2_solo << "% | L1+L2(1x)=" << acc_j
                          << "% | " << std::setprecision(1) << el << "s\n" << std::flush;
            }
        }

        model.compute_train_centring(tr_ds.items, train_indices, model.joint_swa_count > 0, true, 5000);
        double l2s_1x = 0.0, l2s_tta = 0.0;
        std::vector<int32_t> sc_ev, sc_te;
        double ev_1x_raw = eval_g2(eval_pool, model.joint_swa_count > 0, true, 1, false, &l2s_1x);
        double ev_1x_cen = eval_g2(eval_pool, model.joint_swa_count > 0, true, 1, true);
        double ev_tta_raw = (tta_views > 1) ? eval_g2(eval_pool, model.joint_swa_count > 0, true, tta_views, false, &l2s_tta, !save_val_scores_path.empty() ? &sc_ev : nullptr) : ev_1x_raw;
        double ev_tta_cen = (tta_views > 1)
                          ? eval_g2(eval_pool, model.joint_swa_count > 0, true, tta_views, true, nullptr, nullptr)
                          : ev_1x_cen;
        if (!save_val_scores_path.empty() && !sc_ev.empty())
            save_score_table(save_val_scores_path, static_cast<int>(eval_pool.size()), g2c.num_classes, sc_ev);

        double te_1x_raw = -1.0, te_tta_raw = -1.0, te_1x_cen = -1.0, te_tta_cen = -1.0;
        if (final_only || val_pool.empty()) {
            te_1x_raw = eval_g2(te_ds.items, model.joint_swa_count > 0, true, 1, false);
            te_1x_cen = eval_g2(te_ds.items, model.joint_swa_count > 0, true, 1, true);
            te_tta_raw = (tta_views > 1)
                       ? eval_g2(te_ds.items, model.joint_swa_count > 0, true, tta_views, false, nullptr, nullptr)
                       : te_1x_raw;
            te_tta_cen = (tta_views > 1)
                       ? eval_g2(te_ds.items, model.joint_swa_count > 0, true, tta_views, true, nullptr, !save_scores_path.empty() ? &sc_te : nullptr)
                       : te_1x_cen;
            if (!save_scores_path.empty() && !sc_te.empty())
                save_score_table(save_scores_path, static_cast<int>(te_ds.items.size()), g2c.num_classes, sc_te);
        }

        std::cout << "\n[FINAL-PUREG2] L1_solo=" << std::fixed << std::setprecision(2) << l1_ev_1x << "%/" << l1_ev_tta
                  << "% | L2_solo=" << l2s_1x << "%/" << l2s_tta
                  << "% | VAL raw=" << ev_1x_raw << "%/" << ev_tta_raw
                  << "% | VAL train-centred=" << ev_1x_cen << "%/" << ev_tta_cen
                  << "% | TEST raw=" << te_1x_raw << "%/" << te_tta_raw
                  << "% | TEST train-centred=" << te_1x_cen << "%/" << te_tta_cen
                  << "% | TotalK=" << (model.l1.total_clauses() + model.total_l2_clauses())
                  << " | Stripped=" << (model.total_compact_bytes() / 1048576.0)
                  << " MB | PeakRSS=" << std::setprecision(1) << get_peak_rss_mb() << " MB\n";
        return 0;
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

    if (task == "zcadict") {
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
        const int n_train = static_cast<int>(train_indices.size());
        const std::vector<Image>& eval_pool = (!val_pool.empty()) ? val_pool : te_ds.items;
        const bool is_gray = (tr_ds.C == 1);
        const bool flip = (allow_flip >= 0) ? (allow_flip != 0) : (!is_gray);
        const bool jitter = (allow_jitter >= 0) ? (allow_jitter != 0) : (!is_gray);
        const bool zero_border = is_gray;

        ZCADictConfig zc;
        zc.H = tr_ds.H; zc.W = tr_ds.W; zc.C = tr_ds.C;
        zc.num_classes = tr_ds.num_classes;
        zc.seed = seed;
        zc.p1 = l1_p1; zc.m1 = l1_m1;
        zc.p2 = l1_p2; zc.m2 = l1_m2;
        zc.ternary_atoms = (zd_tern_atoms != 0);
        zc.eps_zca = l1_eps;
        zc.tau_lo_q8 = g2_tau_lo;
        zc.tau_hi_q8 = g2_tau_hi;
        zc.skip_grade_shift = zd_skip_shift;
        zc.use_skip = (use_skip != 0);
        zc.skip_mult = skip_scale;
        if (clauses_ov >= 0) {
            if (clauses_ov == 0) {
                zc.k_mid = zc.k_d2 = zc.k_k5 = zc.k_wide = zc.k_wide2 = zc.k_pyr = 0;
            } else {
                double r = static_cast<double>(clauses_ov) / 28000.0;
                zc.k_mid   = std::max(zc.num_classes * 2, static_cast<int>(7000 * r));
                zc.k_d2    = std::max(zc.num_classes * 2, static_cast<int>(6000 * r));
                zc.k_k5    = std::max(zc.num_classes * 2, static_cast<int>(6000 * r));
                zc.k_wide  = std::max(zc.num_classes * 2, static_cast<int>(4000 * r));
                zc.k_wide2 = std::max(zc.num_classes * 2, static_cast<int>(3000 * r));
                zc.k_pyr   = std::max(zc.num_classes * 2, static_cast<int>(2000 * r));
            }
        }
        if (t_margin_ov > 0) zc.T_margin = t_margin_ov;
        if (s_den_ov > 1) zc.spec_den = static_cast<uint32_t>(s_den_ov);
        if (max_inc_ov > 0) zc.max_inc = max_inc_ov;
        if (drop_den_ov >= 0) { zc.drop_den = static_cast<uint32_t>(drop_den_ov); zc.drop_num = (drop_den_ov > 1) ? 1U : 0U; }
        if (neg_hard_ov >= 0) zc.neg_hard_pct = neg_hard_ov;
        zc.cutout_size = cutout;

        auto t_fit0 = std::chrono::steady_clock::now();
        ZCADictLayeredTM model;
        model.fit_and_init(zc, tr_ds.items, train_indices);
        double fit_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_fit0).count();

        const int T_jr = (jt_margin_ov > 0) ? jt_margin_ov : (zc.T_margin * 5);
        const int comb_T = zc.T_margin * std::max(1, comb_tr_mult);
        std::cout << "[UTM-ZCADict] " << zc.H << "x" << zc.W << "x" << zc.C
                  << " | N_tr=" << n_train << " N_ev=" << eval_pool.size() << (val_split > 0 ? " [VAL]" : " [TEST]")
                  << " | Dict(P" << zc.p1 << ":" << zc.m1 << "+P" << zc.p2 << ":" << zc.m2
                  << " -> C_map=" << model.C_map << ", fit=" << std::fixed << std::setprecision(1) << fit_s << "s)"
                  << " | L2_K=" << model.total_clauses() << " | skip=" << zc.use_skip << "(x" << zc.skip_mult << ")"
                  << " | T=" << zc.T_margin << " T_jr=" << T_jr << " | threads=" << threads << "\n" << std::flush;

        std::vector<int> order = train_indices;
        FastRNG master_rng(seed + 1337ULL);
        const int batch_sz = (batch_ov > 0) ? batch_ov : std::max(16, threads * 4);
        std::vector<ZCADictLayeredTM::Workspace> tr_ws(batch_sz);
        std::vector<Image> batch_imgs(batch_sz);
        std::vector<uint64_t> batch_seeds(batch_sz), batch_cseeds(batch_sz), aug_seeds(batch_sz);
        std::vector<ZCADictLayeredTM::Workspace> ev_ws(threads);

        auto eval_zd = [&](const std::vector<Image>& pool, bool use_swa, int views,
                           double* skip_solo_out = nullptr, std::vector<int32_t>* sc_out = nullptr) -> double {
            if (pool.empty()) return -1.0;
            if (use_swa) model.prepare_swa_weights();
            const int np = static_cast<int>(pool.size());
            int ok = 0, ok_sk = 0;
            if (sc_out) sc_out->assign(static_cast<size_t>(np) * zc.num_classes, 0);
            #pragma omp parallel for reduction(+:ok,ok_sk) schedule(static)
            for (int i = 0; i < np; ++i) {
                int tid = omp_get_thread_num();
                std::vector<int32_t> row_sc, row_sk;
                int pred = model.forward_tta(pool[i], ev_ws[tid], use_swa, views, flip, zero_border,
                                             sc_out ? &row_sc : nullptr, (zc.use_skip && skip_solo_out) ? &row_sk : nullptr);
                if (pred == pool[i].label) ++ok;
                if (zc.use_skip && skip_solo_out) {
                    int bs = 0;
                    for (int y = 1; y < zc.num_classes; ++y) if (row_sk[y] > row_sk[bs]) bs = y;
                    if (bs == pool[i].label) ++ok_sk;
                }
                if (sc_out) std::copy(row_sc.begin(), row_sc.end(), sc_out->data() + static_cast<size_t>(i) * zc.num_classes);
            }
            if (skip_solo_out) *skip_solo_out = 100.0 * ok_sk / std::max(1, np);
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
            int cur_cut = is_jr ? std::max(0, zc.cutout_size - 1) : zc.cutout_size;
            int tr_ok = 0;
            const bool need_seed = (!is_jr) || (jr_drop_den > 1);
            for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
                int bN = std::min(batch_sz, n_train - b0);
                for (int b = 0; b < bN; ++b) {
                    aug_seeds[b] = master_rng.next_u64() | 1ULL;
                    batch_seeds[b] = need_seed ? (master_rng.next_u64() | 1ULL) : 0ULL;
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
                    int cp = (comb_tr_ep > 0 && ep >= comb_tr_ep) ? comb_tr_pct : 0;
                    model.backward_batch_tr(batch_imgs.data(), tr_ws.data(), bN, master_rng, cp > 0 ? comb_T : 0, cp);
                } else {
                    model.backward_batch_tm_jr(batch_imgs.data(), tr_ws.data(), bN, master_rng, T_jr, w_max_jr);
                }
                if ((b0 + bN) % 10000 < batch_sz && (ep >= 2 || is_jr)) model.accumulate_swa();
            }
            if (is_jr) model.decay_weights(64);
            if (ep >= 2 || is_jr) model.accumulate_swa();

            double sk_solo = 0.0;
            double acc_1x = eval_zd(eval_pool, model.joint_swa_count > 0, 1, &sk_solo);
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  Ep " << std::setw(2) << ep << (is_jr ? " [JR-TM]" : " [TR]")
                      << " | tr=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train) << "%"
                      << " | skip=" << sk_solo << "%"
                      << " | 1x=" << acc_1x << "%"
                      << " | stripped=" << (model.compact_inference_bytes() / 1048576.0) << " MB"
                      << " | " << std::setprecision(1) << elapsed << "s\n" << std::flush;
        }

        double sk_1x = 0.0, sk_tta = 0.0;
        std::vector<int32_t> sc_ev, sc_te;
        double ev_1x = eval_zd(eval_pool, model.joint_swa_count > 0, 1, &sk_1x);
        double ev_tta = (tta_views > 1)
                      ? eval_zd(eval_pool, model.joint_swa_count > 0, tta_views, &sk_tta, !save_val_scores_path.empty() ? &sc_ev : nullptr)
                      : ev_1x;
        if (!save_val_scores_path.empty() && !sc_ev.empty()) save_score_table(save_val_scores_path, static_cast<int>(eval_pool.size()), zc.num_classes, sc_ev);

        double te_1x = -1.0, te_tta = -1.0;
        if (final_only || val_pool.empty()) {
            te_1x = eval_zd(te_ds.items, model.joint_swa_count > 0, 1);
            te_tta = (tta_views > 1)
                   ? eval_zd(te_ds.items, model.joint_swa_count > 0, tta_views, nullptr, !save_scores_path.empty() ? &sc_te : nullptr)
                   : te_1x;
            if (!save_scores_path.empty() && !sc_te.empty()) save_score_table(save_scores_path, static_cast<int>(te_ds.items.size()), zc.num_classes, sc_te);
        }
        std::cout << "\n[FINAL-ZCADICT] SKIP=" << std::fixed << std::setprecision(2) << sk_1x << "%/" << sk_tta
                  << "% | EV 1x=" << ev_1x << "% / TTA(" << tta_views << "x)=" << ev_tta
                  << "% | TEST 1x=" << te_1x << "% / TTA(" << tta_views << "x)=" << te_tta
                  << "% | Stripped=" << (model.compact_inference_bytes() / 1048576.0)
                  << " MB | PeakRSS=" << std::setprecision(1) << get_peak_rss_mb() << " MB\n";
        return 0;
    }

    if (task == "greedy2") {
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
        const int n_train = static_cast<int>(train_indices.size());
        const std::vector<Image>& eval_pool = (!val_pool.empty()) ? val_pool : te_ds.items;
        const bool is_gray = (tr_ds.C == 1);
        const bool flip = (allow_flip >= 0) ? (allow_flip != 0) : (!is_gray);
        const bool jitter = (allow_jitter >= 0) ? (allow_jitter != 0) : (!is_gray);
        const bool zero_border = is_gray;

        Greedy2Config gc;
        gc.H = tr_ds.H; gc.W = tr_ds.W; gc.C = tr_ds.C;
        gc.num_classes = tr_ds.num_classes;
        gc.seed = seed;
        gc.nf3 = g2_nf3; gc.nf5 = g2_nf5;
        gc.tau_lo_q8 = g2_tau_lo; gc.tau_hi_q8 = g2_tau_hi;
        gc.eps_zca = l1_eps;
        gc.add_v0_branch = (g2_add_v0 != 0);
        gc.l1_clauses = (clauses_ov > 0) ? clauses_ov : 28000;
        gc.l1_T = (t_margin_ov > 0) ? t_margin_ov : 5200;
        gc.l2_parts = g2_l2_parts;
        gc.l2_unk_band = g2_l2_unk_band;
        gc.l2_concat_l0 = (g2_l2_concat_l0 != 0);
        gc.l2_clauses = g2_l2_clauses;
        gc.l2_T = g2_l2_T;
        gc.l1_skip_num = g2_skip_num;
        gc.l1_skip_den = g2_skip_den;
        if (s_den_ov > 1) gc.spec_den = static_cast<uint32_t>(s_den_ov);
        if (max_inc_ov > 0) gc.max_inc = max_inc_ov;
        if (drop_den_ov >= 0) { gc.drop_den = static_cast<uint32_t>(drop_den_ov); gc.drop_num = (drop_den_ov > 1) ? 1U : 0U; }
        if (neg_hard_ov >= 0) gc.neg_hard_pct = neg_hard_ov;
        gc.cutout_size = cutout;
        gc.dense_k5 = (dense_k5 != 0);

        auto t_fit0 = std::chrono::steady_clock::now();
        Greedy2LayerTM model;
        model.init_l1(gc, tr_ds.items, train_indices);
        double fit_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_fit0).count();

        const int l1_Tjr = (jt_margin_ov > 0) ? jt_margin_ov : (gc.l1_T * 5);
        const int l1_Tcomb = gc.l1_T * std::max(1, comb_tr_mult);
        std::cout << "[UTM-Greedy2] " << gc.H << "x" << gc.W << "x" << gc.C
                  << " | N_tr=" << n_train << " N_ev=" << eval_pool.size() << (val_split > 0 ? " [VAL]" : " [TEST]")
                  << " | Whitened L0(3x3:" << gc.nf3 << "x2 + 5x5:" << gc.nf5 << "x2 + DC -> " << model.l0_C
                  << "ch, fit=" << std::fixed << std::setprecision(1) << fit_s << "s, v0=" << gc.add_v0_branch << ")"
                  << " | L1_K=" << gc.l1_clauses << " T=" << gc.l1_T << " T_jr=" << l1_Tjr
                  << " | L2_parts=" << gc.l2_parts << " L2_K=" << gc.l2_clauses << " (ep=" << g2_l2_epochs << "+" << g2_l2_jr_epochs << ")"
                  << " | threads=" << threads << "\n" << std::flush;

        std::vector<int> order = train_indices;
        FastRNG master_rng(seed + 1337ULL);
        const int batch_sz = (batch_ov > 0) ? batch_ov : std::max(16, threads * 4);
        std::vector<Greedy2LayerTM::Workspace> tr_ws(batch_sz);
        std::vector<Image> batch_imgs(batch_sz);
        std::vector<uint64_t> batch_seeds(batch_sz), batch_cseeds(batch_sz), aug_seeds(batch_sz);
        std::vector<Greedy2LayerTM::Workspace> ev_ws(threads);

        auto eval_g2 = [&](const std::vector<Image>& pool, bool use_l2, bool use_swa, int views,
                           double* l2_solo_out = nullptr, std::vector<int32_t>* sc_out = nullptr) -> double {
            if (pool.empty()) return -1.0;
            if (use_swa) {
                if (use_l2) model.prepare_l2_swa();
                else model.prepare_l1_swa();
            }
            const int np = static_cast<int>(pool.size());
            int ok = 0, ok_l2 = 0;
            if (sc_out) sc_out->assign(static_cast<size_t>(np) * gc.num_classes, 0);
            #pragma omp parallel for reduction(+:ok,ok_l2) schedule(static)
            for (int i = 0; i < np; ++i) {
                int tid = omp_get_thread_num();
                std::vector<int32_t> row_sc, row_l2;
                int pred = model.forward_tta(pool[i], ev_ws[tid], use_l2, use_swa, views, flip, zero_border,
                                             sc_out ? &row_sc : nullptr, (use_l2 && l2_solo_out) ? &row_l2 : nullptr);
                if (pred == pool[i].label) ++ok;
                if (use_l2 && l2_solo_out) {
                    int b2 = 0;
                    for (int y = 1; y < gc.num_classes; ++y) if (row_l2[y] > row_l2[b2]) b2 = y;
                    if (b2 == pool[i].label) ++ok_l2;
                }
                if (sc_out) std::copy(row_sc.begin(), row_sc.end(), sc_out->data() + static_cast<size_t>(i) * gc.num_classes);
            }
            if (l2_solo_out) *l2_solo_out = 100.0 * ok_l2 / std::max(1, np);
            return 100.0 * ok / std::max(1, np);
        };

        auto t0 = std::chrono::steady_clock::now();
        // ==================== PHASE 1: GREEDY LAYER-1 TRAINING ====================
        for (int ep = 1; ep <= epochs + jr_epochs; ++ep) {
            const bool is_jr = (ep > epochs);
            if (ep == epochs + 1) {
                if (jr_drop_den > 1) model.set_l1_drop(1U, static_cast<uint32_t>(jr_drop_den));
                else model.set_l1_drop(0, 0);
                if (jr_swa_mode == 1) model.reset_l1_swa(true);
            }
            for (int i = n_train - 1; i > 0; --i)
                std::swap(order[i], order[static_cast<int>(master_rng.bounded(static_cast<uint32_t>(i + 1)))]);

            int cur_sh = is_jr ? std::max(1, max_shift - 1) : max_shift;
            int cur_dg = is_jr ? (max_deg / 2) : max_deg;
            int cur_cut = is_jr ? std::max(0, cutout - 2) : cutout;
            int tr_ok = 0;
            const bool need_seed = (!is_jr) || (jr_drop_den > 1);
            for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
                int bN = std::min(batch_sz, n_train - b0);
                for (int b = 0; b < bN; ++b) {
                    aug_seeds[b] = master_rng.next_u64() | 1ULL;
                    batch_seeds[b] = need_seed ? (master_rng.next_u64() | 1ULL) : 0ULL;
                    batch_cseeds[b] = cur_cut > 0 ? (master_rng.next_u64() | 1ULL) : 0ULL;
                }
                #pragma omp parallel for schedule(static) reduction(+:tr_ok)
                for (int b = 0; b < bN; ++b) {
                    FastRNG arng(aug_seeds[b]);
                    batch_imgs[b] = augment_image(tr_ds.items[order[b0 + b]], arng, flip, cur_sh, cur_dg, jitter, zero_border);
                    int pred = model.forward_l1(batch_imgs[b], tr_ws[b], batch_seeds[b], false, cur_cut, batch_cseeds[b]);
                    if (pred == batch_imgs[b].label) ++tr_ok;
                }
                if (!is_jr) {
                    int cp = (comb_tr_ep > 0 && ep >= comb_tr_ep) ? comb_tr_pct : 0;
                    model.backward_l1_tr(batch_imgs.data(), tr_ws.data(), bN, master_rng, cp > 0 ? l1_Tcomb : 0, cp);
                } else {
                    model.backward_l1_tm_jr(batch_imgs.data(), tr_ws.data(), bN, master_rng, l1_Tjr, w_max_jr);
                }
                if ((b0 + bN) % 10000 < batch_sz && (ep >= 2 || is_jr)) model.accumulate_l1_swa();
            }
            if (is_jr) model.decay_l1_weights(64);
            if (ep >= 2 || is_jr) model.accumulate_l1_swa();

            double acc_1x = eval_g2(eval_pool, false, model.l1_swa_count > 0, 1);
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  [L1] Ep " << std::setw(2) << ep << (is_jr ? " [JR-TM]" : " [TR]")
                      << " | tr=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train) << "%"
                      << " | 1x=" << acc_1x << "%"
                      << " | stripped=" << (model.l1_compact_bytes() / 1048576.0) << " MB"
                      << " | " << std::setprecision(1) << elapsed << "s\n" << std::flush;
        }

        double l1_val_1x = eval_g2(eval_pool, false, model.l1_swa_count > 0, 1);
        double l1_val_tta = (tta_views > 1) ? eval_g2(eval_pool, false, model.l1_swa_count > 0, tta_views) : l1_val_1x;
        std::cout << "[L1-DONE] EV 1x=" << std::fixed << std::setprecision(2) << l1_val_1x
                  << "% / TTA(" << tta_views << "x)=" << l1_val_tta
                  << "% | L1_Stripped=" << (model.l1_compact_bytes() / 1048576.0) << " MB\n" << std::flush;

        if (g2_l2_epochs + g2_l2_jr_epochs <= 0) {
            if (final_only && !val_pool.empty()) {
                double te_1x = eval_g2(te_ds.items, false, model.l1_swa_count > 0, 1);
                double te_tta = (tta_views > 1) ? eval_g2(te_ds.items, false, model.l1_swa_count > 0, tta_views) : te_1x;
                std::cout << "[L1-TEST] TEST 1x=" << te_1x << "% / TTA(" << tta_views << "x)=" << te_tta << "%\n";
            }
            return 0;
        }

        // ==================== PHASE 2: GREEDY LAYER-2 TRAINING ====================
        model.freeze_l1_and_init_l2();
        const int l2_Tcomb = (gc.l1_T * gc.l1_skip_num / std::max(1, gc.l1_skip_den) + gc.l2_T) * std::max(1, comb_tr_mult);
        const int l2_Tjr = l2_Tcomb;

        for (int ep = 1; ep <= g2_l2_epochs + g2_l2_jr_epochs; ++ep) {
            const bool is_jr = (ep > g2_l2_epochs);
            if (ep == g2_l2_epochs + 1) {
                if (jr_drop_den > 1) model.set_l2_drop(1U, static_cast<uint32_t>(jr_drop_den));
                else model.set_l2_drop(0, 0);
                if (jr_swa_mode == 1) model.reset_l2_swa(true);
            }
            for (int i = n_train - 1; i > 0; --i)
                std::swap(order[i], order[static_cast<int>(master_rng.bounded(static_cast<uint32_t>(i + 1)))]);

            int cur_sh = is_jr ? std::max(1, max_shift - 1) : max_shift;
            int cur_dg = is_jr ? (max_deg / 2) : max_deg;
            int l2_cut = is_jr ? 2 : 3;
            int tr_ok = 0;
            const bool need_seed = (!is_jr) || (jr_drop_den > 1);
            for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
                int bN = std::min(batch_sz, n_train - b0);
                for (int b = 0; b < bN; ++b) {
                    aug_seeds[b] = master_rng.next_u64() | 1ULL;
                    batch_seeds[b] = need_seed ? (master_rng.next_u64() | 1ULL) : 0ULL;
                    batch_cseeds[b] = l2_cut > 0 ? (master_rng.next_u64() | 1ULL) : 0ULL;
                }
                #pragma omp parallel for schedule(static) reduction(+:tr_ok)
                for (int b = 0; b < bN; ++b) {
                    FastRNG arng(aug_seeds[b]);
                    batch_imgs[b] = augment_image(tr_ds.items[order[b0 + b]], arng, flip, cur_sh, cur_dg, jitter, zero_border);
                    int pred = model.forward_full(batch_imgs[b], tr_ws[b], batch_seeds[b], false, l2_cut, batch_cseeds[b]);
                    if (pred == batch_imgs[b].label) ++tr_ok;
                }
                if (!is_jr) {
                    int cp = (ep >= 3) ? comb_tr_pct : 0;
                    model.backward_l2_tr(batch_imgs.data(), tr_ws.data(), bN, master_rng, cp > 0 ? l2_Tcomb : 0, cp);
                } else {
                    model.backward_l2_tm_jr(batch_imgs.data(), tr_ws.data(), bN, master_rng, l2_Tjr, w_max_jr);
                }
                if ((b0 + bN) % 10000 < batch_sz && (ep >= 2 || is_jr)) model.accumulate_l2_swa();
            }
            if (is_jr) model.decay_l2_weights(64);
            if (ep >= 2 || is_jr) model.accumulate_l2_swa();

            double l2_solo = 0.0;
            double acc_1x = eval_g2(eval_pool, true, model.l2_swa_count > 0, 1, &l2_solo);
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  [L2] Ep " << std::setw(2) << ep << (is_jr ? " [JR-TM]" : " [TR]")
                      << " | tr=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train) << "%"
                      << " | L2solo=" << l2_solo << "%"
                      << " | L1+L2(1x)=" << acc_1x << "%"
                      << " | TotStripped=" << ((model.l1_compact_bytes() + model.l2_compact_bytes()) / 1048576.0) << " MB"
                      << " | " << std::setprecision(1) << elapsed << "s\n" << std::flush;
        }

        double l2_solo_1x = 0.0, l2_solo_tta = 0.0;
        std::vector<int32_t> sc_ev, sc_te;
        double full_1x = eval_g2(eval_pool, true, model.l2_swa_count > 0, 1, &l2_solo_1x);
        double full_tta = (tta_views > 1)
                        ? eval_g2(eval_pool, true, model.l2_swa_count > 0, tta_views, &l2_solo_tta, !save_val_scores_path.empty() ? &sc_ev : nullptr)
                        : full_1x;
        if (!save_val_scores_path.empty() && !sc_ev.empty()) save_score_table(save_val_scores_path, static_cast<int>(eval_pool.size()), gc.num_classes, sc_ev);

        double te_1x = -1.0, te_tta = -1.0, te_l2_tta = -1.0;
        if (final_only || val_pool.empty()) {
            te_1x = eval_g2(te_ds.items, true, model.l2_swa_count > 0, 1);
            te_tta = (tta_views > 1)
                   ? eval_g2(te_ds.items, true, model.l2_swa_count > 0, tta_views, &te_l2_tta, !save_scores_path.empty() ? &sc_te : nullptr)
                   : te_1x;
            if (!save_scores_path.empty() && !sc_te.empty()) save_score_table(save_scores_path, static_cast<int>(te_ds.items.size()), gc.num_classes, sc_te);
        }
        std::cout << "\n[FINAL-GREEDY2] L1=" << std::fixed << std::setprecision(2) << l1_val_1x << "%/" << l1_val_tta
                  << "% | L2solo=" << l2_solo_1x << "%/" << l2_solo_tta
                  << "% | L1+L2 EV=" << full_1x << "%/" << full_tta
                  << "% | TEST=" << te_1x << "%/" << te_tta
                  << "% | Stripped=" << ((model.l1_compact_bytes() + model.l2_compact_bytes()) / 1048576.0)
                  << " MB | PeakRSS=" << std::setprecision(1) << get_peak_rss_mb() << " MB\n";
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
    if (ablate_mode == 1) {
        cfg.binary_inputs = true;
        cfg.classic_2ta = true;
        cfg.bit_max_mis = 0;
        cfg.grade_cap = 1;
    } else if (ablate_mode == 2) {
        cfg.binary_inputs = true;
        cfg.classic_2ta = false;
        cfg.bit_max_mis = -1;
        cfg.grade_cap = 4;
    } else if (ablate_mode == 3) {
        cfg.binary_inputs = true;
        cfg.binary_2bit = true;
        cfg.classic_2ta = true;
        cfg.bit_max_mis = 0;
        cfg.grade_cap = 1;
    } else if (ablate_mode == 4) {
        cfg.binary_inputs = true;
        cfg.binary_2bit = true;
        cfg.classic_2ta = false;
        cfg.bit_max_mis = -1;
        cfg.grade_cap = 4;
    } else if (ablate_mode == 5) {
        cfg.binary_inputs = true;
        cfg.classic_2ta = false;
        cfg.bit_max_mis = 0;
        cfg.grade_cap = 1;
    }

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
    if (ablate_mode == 1) std::cout << "+ABLATE(bin-2TA-strict)";
    else if (ablate_mode == 2) std::cout << "+ABLATE(bin-1TA-graded)";
    else if (ablate_mode == 3) std::cout << "+ABLATE(2bit-2TA-strict)";
    else if (ablate_mode == 4) std::cout << "+ABLATE(2bit-1TA-graded)";
    else if (ablate_mode == 5) std::cout << "+ABLATE(bin-1TA-strict)";
    else std::cout << "+TERNARY(kleene-1TA-graded)";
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
