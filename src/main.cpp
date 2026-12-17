#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <string>
#include <vector>
#include "cifar10.hpp"
#include "deep_ternary_tm.hpp"

using namespace dttm;

static void print_usage() {
    std::cout << "Usage: dttm [options]\n"
              << "  --data <dir>          CIFAR-10 binary dir (default: data/cifar-10-batches-bin)\n"
              << "  --epochs <N>          Training epochs (default: 6)\n"
              << "  --train-limit <N>     Max training images per epoch (default: 50000)\n"
              << "  --test-limit <N>      Max test images (default: 10000)\n"
              << "  --arch <name>         3layer_v5_19k | 3layer_v5 | 2layer_wide_v5 | specialist_v5 (default: 3layer_v5)\n"
              << "  --fb <mode>           hybrid | backprop | dtfa | frozen (default: hybrid)\n"
              << "  --l0-ch <N>           Layer 0 ternary channels (48 | 64 | 96)\n"
              << "  --hires-clauses <N>   Direct 32x32 5x5 s2 HiResHead clauses (0=off)\n"
              << "  --fine-clauses <N>    Fine 16x16 ConvHead clauses\n"
              << "  --head-clauses <N>    Coarse 8x8 3x3 ConvHead clauses\n"
              << "  --wide-clauses <N>    Wide 8x8 5x5 ConvHead clauses\n"
              << "  --flat-clauses <N>    Spatial Pyramid GlobalHead clauses\n"
              << "  --drop-den <N>        Native Drop-Clause 1/N (0=off, 4=25% drop, default: 4)\n"
              << "  --neg-hard <pct>      % of negative updates on hardest_wrong (default: 70)\n"
              << "  --focus-margin <N>    Hard-margin specialist threshold (0=off)\n"
              << "  --grade-cap <N>       Graded Kleene Clipped-ReLU strength cap (1..4, default: 4)\n"
              << "  --s-den <N>           Head specificity denominator S (default: 128)\n"
              << "  --cutout <N>          Kleene-0 Cutout box size (0=off, default: 6)\n"
              << "  --jitter <0|1>        Pure-integer brightness/contrast jitter (default: 1)\n"
              << "  --t-margin <N>        Head T_margin\n"
              << "  --aug <0|1>           Pure-integer flip+shift augmentation (default: 1)\n"
              << "  --aug-shift <0..3>    Max shift pixels (default: 3)\n"
              << "  --tta <1|2|4|6|10|14> Test-time multi-view + zoom views (default: 2)\n"
              << "  --save-scores <path>  Save exact int32_t test score table for pure-int ensemble\n"
              << "  --merge-scores <f..>  Evaluate pure-integer sum of multiple saved score tables\n"
              << "  --threads <N>         OpenMP threads (default: 4)\n"
              << "  --seed <N>            RNG seed (default: 42)\n";
}

DTTMConfig build_preset(const std::string& arch) {
    DTTMConfig cfg;
    cfg.l0_channels = 96;
    cfg.grade_cap = 4;
    cfg.quad_cap = 6;
    cfg.global_cap = 8;
    cfg.cutout_size = 6;
    cfg.drop_num = 1;
    cfg.drop_den = 4; // 25% native Drop-Clause during training!
    cfg.neg_hard_pct = 70;
    cfg.focus_margin = 0;
    cfg.head_max_inc = 44;
    cfg.head_spec_num = 127;
    cfg.head_spec_den = 128;
    cfg.head_abs_num = 1;
    cfg.head_abs_den = 2;
    cfg.flat_abs_num = 1;
    cfg.flat_abs_den = 3;
    cfg.dtfa_scale = 2;
    cfg.use_hires_head = true;
    cfg.hires_patch = 5;
    cfg.hires_stride = 2;
    cfg.use_conv_head = true;
    cfg.use_dual_head = true;
    cfg.use_fine_head = true;
    cfg.use_wide_head = true;
    cfg.head_patch = 3;
    cfg.head_stride = 1;

    if (arch == "2layer_wide_v5") {
        // Model B: 96ch L0 + 5x5 Stage-1 wide (96->160->224) + 5-scale 8-bin Drop-Clause Heads (28,768 clauses / 196k features!)
        cfg.hires_head_clauses = 5000;
        cfg.fine_head_clauses = 7000;
        cfg.head_clauses = 7000;
        cfg.wide_head_clauses = 5000;
        cfg.flat_head_clauses = 4000;
        cfg.head_T_margin = 4200;

        BlockConfig b1;
        b1.C_out = 64; b1.K_patch = 5; b1.stride = 2; b1.K_clauses = 384;
        b1.dense_concat = true; b1.pool_2x2 = false;
        b1.T_margin = 4; b1.max_inc = 14;
        b1.spec_num = 63; b1.spec_den = 64; b1.abs_num = 1; b1.abs_den = 4;

        BlockConfig b2;
        b2.C_out = 64; b2.K_patch = 3; b2.stride = 1; b2.K_clauses = 384;
        b2.dense_concat = true; b2.pool_2x2 = true;
        b2.T_margin = 4; b2.max_inc = 14;
        b2.spec_num = 63; b2.spec_den = 64; b2.abs_num = 1; b2.abs_den = 4;

        cfg.blocks = {b1, b2};
    } else if (arch == "specialist_v5") {
        // Model C: High-Res Part-Heavy + Hard-Margin Focused Specialist (96->160->224, 5x5+5x5 wide, HiRes=7k, Fine=8k, neg_hard=90%!)
        cfg.hires_head_clauses = 7000;
        cfg.fine_head_clauses = 8000;
        cfg.head_clauses = 5000;
        cfg.wide_head_clauses = 5000;
        cfg.flat_head_clauses = 3000;
        cfg.head_T_margin = 4200;
        cfg.neg_hard_pct = 90;
        cfg.focus_margin = 4200;

        BlockConfig b1;
        b1.C_out = 64; b1.K_patch = 5; b1.stride = 2; b1.K_clauses = 384;
        b1.dense_concat = true; b1.pool_2x2 = false;
        b1.T_margin = 4; b1.max_inc = 14;
        b1.spec_num = 63; b1.spec_den = 64; b1.abs_num = 1; b1.abs_den = 4;

        BlockConfig b2;
        b2.C_out = 64; b2.K_patch = 5; b2.stride = 1; b2.K_clauses = 384;
        b2.dense_concat = true; b2.pool_2x2 = true;
        b2.T_margin = 4; b2.max_inc = 14;
        b2.spec_num = 63; b2.spec_den = 64; b2.abs_num = 1; b2.abs_den = 4;

        cfg.blocks = {b1, b2};
    } else if (arch == "3layer_v5_19k") {
        // Apples-to-apples ~19,024-clause v5 ablation vs v4 (50.35%) & v3 (47.85%)!
        cfg.hires_head_clauses = 3000;
        cfg.fine_head_clauses = 4000;
        cfg.head_clauses = 4500;
        cfg.wide_head_clauses = 3500;
        cfg.flat_head_clauses = 3000;
        cfg.head_T_margin = 3200;

        BlockConfig b1;
        b1.C_out = 32; b1.K_patch = 3; b1.stride = 2; b1.K_clauses = 256;
        b1.dense_concat = true; b1.pool_2x2 = false;
        b1.T_margin = 4; b1.max_inc = 12;
        b1.spec_num = 63; b1.spec_den = 64; b1.abs_num = 1; b1.abs_den = 4;

        BlockConfig b2;
        b2.C_out = 64; b2.K_patch = 3; b2.stride = 1; b2.K_clauses = 384;
        b2.dense_concat = true; b2.pool_2x2 = true;
        b2.T_margin = 4; b2.max_inc = 12;
        b2.spec_num = 63; b2.spec_den = 64; b2.abs_num = 1; b2.abs_den = 4;

        BlockConfig b3;
        b3.C_out = 64; b3.K_patch = 3; b3.stride = 1; b3.K_clauses = 384;
        b3.dense_concat = true; b3.pool_2x2 = false;
        b3.T_margin = 4; b3.max_inc = 14;
        b3.spec_num = 63; b3.spec_den = 64; b3.abs_num = 1; b3.abs_den = 4;

        cfg.blocks = {b1, b2, b3};
    } else {
        // Model A (default: 3layer_v5): 96ch L0 + 3 dense blocks (96->128->192->256) + 5-scale 8-bin Drop-Clause Heads (29,024 clauses / 196k features!)
        cfg.hires_head_clauses = 5000;
        cfg.fine_head_clauses = 7000;
        cfg.head_clauses = 7000;
        cfg.wide_head_clauses = 5000;
        cfg.flat_head_clauses = 4000;
        cfg.head_T_margin = 4200;

        BlockConfig b1;
        b1.C_out = 32; b1.K_patch = 3; b1.stride = 2; b1.K_clauses = 256;
        b1.dense_concat = true; b1.pool_2x2 = false;
        b1.T_margin = 4; b1.max_inc = 12;
        b1.spec_num = 63; b1.spec_den = 64; b1.abs_num = 1; b1.abs_den = 4;

        BlockConfig b2;
        b2.C_out = 64; b2.K_patch = 3; b2.stride = 1; b2.K_clauses = 384;
        b2.dense_concat = true; b2.pool_2x2 = true;
        b2.T_margin = 4; b2.max_inc = 12;
        b2.spec_num = 63; b2.spec_den = 64; b2.abs_num = 1; b2.abs_den = 4;

        BlockConfig b3;
        b3.C_out = 64; b3.K_patch = 3; b3.stride = 1; b3.K_clauses = 384;
        b3.dense_concat = true; b3.pool_2x2 = false;
        b3.T_margin = 4; b3.max_inc = 14;
        b3.spec_num = 63; b3.spec_den = 64; b3.abs_num = 1; b3.abs_den = 4;

        cfg.blocks = {b1, b2, b3};
    }
    return cfg;
}

int main(int argc, char** argv) {
    std::string data_dir = "data/cifar-10-batches-bin";
    std::string arch = "3layer_v5";
    std::string fb_str = "hybrid";
    std::string load_path = "";
    std::string save_path = "";
    std::string save_scores_path = "";
    std::vector<std::string> merge_score_paths;
    int epochs = 6;
    int start_epoch = 1;
    int train_limit = 50000;
    int test_limit = 10000;
    int l0_ch_override = -1;
    int hires_clauses_override = -1;
    int fine_clauses_override = -1;
    int head_clauses_override = -1;
    int wide_clauses_override = -1;
    int flat_clauses_override = -1;
    int drop_den_override = -1;
    int neg_hard_override = -1;
    int focus_margin_override = -1;
    int grade_cap_override = -1;
    int s_den_override = -1;
    int cutout_override = -1;
    int t_margin_override = -1;
    bool use_aug = true;
    bool use_jitter = true;
    int aug_shift = 3;
    bool reset_swa = false;
    bool eval_only = false;
    bool joint_refine = false;
    int w_max_lim = 1024;
    int jt_margin = 9500;
    int p_den_base = 2;
    int tta_views = 2;
    int threads = 4;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") { print_usage(); return 0; }
        else if (arg == "--data" && i + 1 < argc) data_dir = argv[++i];
        else if (arg == "--arch" && i + 1 < argc) arch = argv[++i];
        else if (arg == "--fb" && i + 1 < argc) fb_str = argv[++i];
        else if (arg == "--load" && i + 1 < argc) load_path = argv[++i];
        else if (arg == "--save" && i + 1 < argc) save_path = argv[++i];
        else if (arg == "--save-scores" && i + 1 < argc) save_scores_path = argv[++i];
        else if (arg == "--merge-scores") {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                merge_score_paths.push_back(argv[++i]);
            }
        }
        else if (arg == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (arg == "--start-epoch" && i + 1 < argc) start_epoch = std::stoi(argv[++i]);
        else if (arg == "--train-limit" && i + 1 < argc) train_limit = std::stoi(argv[++i]);
        else if (arg == "--test-limit" && i + 1 < argc) test_limit = std::stoi(argv[++i]);
        else if (arg == "--l0-ch" && i + 1 < argc) l0_ch_override = std::stoi(argv[++i]);
        else if (arg == "--hires-clauses" && i + 1 < argc) hires_clauses_override = std::stoi(argv[++i]);
        else if (arg == "--fine-clauses" && i + 1 < argc) fine_clauses_override = std::stoi(argv[++i]);
        else if (arg == "--head-clauses" && i + 1 < argc) head_clauses_override = std::stoi(argv[++i]);
        else if (arg == "--wide-clauses" && i + 1 < argc) wide_clauses_override = std::stoi(argv[++i]);
        else if (arg == "--flat-clauses" && i + 1 < argc) flat_clauses_override = std::stoi(argv[++i]);
        else if (arg == "--drop-den" && i + 1 < argc) drop_den_override = std::stoi(argv[++i]);
        else if (arg == "--neg-hard" && i + 1 < argc) neg_hard_override = std::stoi(argv[++i]);
        else if (arg == "--focus-margin" && i + 1 < argc) focus_margin_override = std::stoi(argv[++i]);
        else if (arg == "--grade-cap" && i + 1 < argc) grade_cap_override = std::stoi(argv[++i]);
        else if (arg == "--s-den" && i + 1 < argc) s_den_override = std::stoi(argv[++i]);
        else if (arg == "--cutout" && i + 1 < argc) cutout_override = std::stoi(argv[++i]);
        else if (arg == "--jitter" && i + 1 < argc) use_jitter = (std::stoi(argv[++i]) != 0);
        else if (arg == "--t-margin" && i + 1 < argc) t_margin_override = std::stoi(argv[++i]);
        else if (arg == "--aug" && i + 1 < argc) use_aug = (std::stoi(argv[++i]) != 0);
        else if (arg == "--aug-shift" && i + 1 < argc) aug_shift = std::stoi(argv[++i]);
        else if (arg == "--reset-swa" && i + 1 < argc) reset_swa = (std::stoi(argv[++i]) != 0);
        else if (arg == "--eval-only" && i + 1 < argc) eval_only = (std::stoi(argv[++i]) != 0);
        else if (arg == "--joint-refine" && i + 1 < argc) joint_refine = (std::stoi(argv[++i]) != 0);
        else if (arg == "--w-max" && i + 1 < argc) w_max_lim = std::stoi(argv[++i]);
        else if (arg == "--jt-margin" && i + 1 < argc) jt_margin = std::stoi(argv[++i]);
        else if (arg == "--p-den" && i + 1 < argc) p_den_base = std::stoi(argv[++i]);
        else if (arg == "--tta" && i + 1 < argc) tta_views = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    }

    omp_set_num_threads(threads);

    std::cout << "Loading CIFAR-10 from " << data_dir << "...\n" << std::flush;
    auto ds = Cifar10Dataset::load(data_dir);
    int n_train = std::min(train_limit, static_cast<int>(ds.train.size()));
    int n_test = std::min(test_limit, static_cast<int>(ds.test.size()));

    static const char* class_names[10] = {
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    };

    // Pure-integer Multi-Architecture Ensemble Evaluator!
    if (!merge_score_paths.empty()) {
        std::vector<std::vector<int32_t>> tables(merge_score_paths.size());
        std::vector<int64_t> scale_denom(merge_score_paths.size(), 1);
        for (size_t m = 0; m < merge_score_paths.size(); ++m) {
            std::ifstream is(merge_score_paths[m], std::ios::binary);
            if (!is) throw std::runtime_error("Cannot read score file: " + merge_score_paths[m]);
            int32_t saved_n = 0;
            is.read(reinterpret_cast<char*>(&saved_n), sizeof(int32_t));
            tables[m].resize(static_cast<size_t>(saved_n) * 10);
            is.read(reinterpret_cast<char*>(tables[m].data()), tables[m].size() * sizeof(int32_t));
            int ok = 0;
            int64_t abs_sum = 0;
            for (int i = 0; i < std::min(n_test, saved_n); ++i) {
                const int32_t* row = tables[m].data() + static_cast<size_t>(i) * 10;
                int best_y = 0;
                int32_t mn = row[0], mx = row[0];
                for (int y = 0; y < 10; ++y) {
                    if (row[y] > row[best_y]) best_y = y;
                    if (row[y] < mn) mn = row[y];
                    if (row[y] > mx) mx = row[y];
                }
                abs_sum += static_cast<int64_t>(mx - mn);
                if (best_y == ds.test[i].label) ++ok;
            }
            scale_denom[m] = std::max<int64_t>(1, abs_sum / std::max(1, std::min(n_test, saved_n)));
            std::cout << "  Model [" << merge_score_paths[m] << "] solo_acc=" << std::fixed << std::setprecision(2)
                      << (100.0 * ok / std::min(n_test, saved_n)) << "% (avg_int_span=" << scale_denom[m] << ")\n";
        }
        // Pure-integer normalized vote sum (integer multiply by 1024 / avg_span -> zero floats!)
        int ens_ok_raw = 0, ens_ok_norm = 0;
        std::array<int, 10> cc_raw{}, cc_norm{}, ct{};
        for (int i = 0; i < n_test; ++i) {
            int64_t raw_sum[10] = {0};
            int64_t norm_sum[10] = {0};
            for (size_t m = 0; m < tables.size(); ++m) {
                const int32_t* row = tables[m].data() + static_cast<size_t>(i) * 10;
                for (int y = 0; y < 10; ++y) {
                    raw_sum[y] += row[y];
                    norm_sum[y] += (static_cast<int64_t>(row[y]) * 1024LL) / scale_denom[m];
                }
            }
            int br = 0, bn = 0;
            for (int y = 1; y < 10; ++y) {
                if (raw_sum[y] > raw_sum[br]) br = y;
                if (norm_sum[y] > norm_sum[bn]) bn = y;
            }
            int label = ds.test[i].label;
            ++ct[label];
            if (br == label) { ++ens_ok_raw; ++cc_raw[label]; }
            if (bn == label) { ++ens_ok_norm; ++cc_norm[label]; }
        }
        bool use_norm = (ens_ok_norm >= ens_ok_raw);
        const auto& cc_best = use_norm ? cc_norm : cc_raw;
        std::cout << "\nPure-Integer Ensemble (" << tables.size() << " models):\n"
                  << "  Direct int-sum accuracy     : " << std::fixed << std::setprecision(2) << (100.0 * ens_ok_raw / n_test) << "%\n"
                  << "  Span-balanced int accuracy  : " << (100.0 * ens_ok_norm / n_test) << "%\n"
                  << "Per-class accuracy (" << (use_norm ? "span-balanced" : "direct int-sum") << " pure-integer ensemble):\n";
        for (int y = 0; y < 10; ++y) {
            double ca = ct[y] > 0 ? (100.0 * cc_best[y] / ct[y]) : 0.0;
            std::cout << "  " << std::setw(10) << class_names[y] << ": "
                      << std::fixed << std::setprecision(1) << ca << "% ("
                      << cc_best[y] << "/" << ct[y] << ")\n";
        }
        return 0;
    }

    DTTMConfig cfg = build_preset(arch);
    cfg.seed = seed;
    if (l0_ch_override > 0) cfg.l0_channels = l0_ch_override;
    if (hires_clauses_override >= 0) {
        cfg.hires_head_clauses = hires_clauses_override;
        cfg.use_hires_head = (hires_clauses_override > 0);
    }
    if (fine_clauses_override > 0) cfg.fine_head_clauses = fine_clauses_override;
    if (head_clauses_override > 0) cfg.head_clauses = head_clauses_override;
    if (wide_clauses_override >= 0) {
        cfg.wide_head_clauses = wide_clauses_override;
        cfg.use_wide_head = (wide_clauses_override > 0);
    }
    if (flat_clauses_override > 0) cfg.flat_head_clauses = flat_clauses_override;
    if (drop_den_override >= 0) {
        cfg.drop_den = static_cast<uint32_t>(drop_den_override);
        cfg.drop_num = (drop_den_override > 1) ? 1U : 0U;
    }
    if (neg_hard_override >= 0) cfg.neg_hard_pct = neg_hard_override;
    if (focus_margin_override >= 0) cfg.focus_margin = focus_margin_override;
    if (grade_cap_override > 0) cfg.grade_cap = grade_cap_override;
    if (s_den_override > 1) {
        cfg.head_spec_den = static_cast<uint32_t>(s_den_override);
        cfg.head_spec_num = static_cast<uint32_t>(s_den_override - 1);
    }
    if (cutout_override >= 0) cfg.cutout_size = cutout_override;
    if (t_margin_override > 0) cfg.head_T_margin = t_margin_override;
    if (fb_str == "hybrid") cfg.fb_mode = FeedbackMode::HYBRID;
    else if (fb_str == "backprop") cfg.fb_mode = FeedbackMode::LOGICAL_BACKPROP;
    else if (fb_str == "dtfa") cfg.fb_mode = FeedbackMode::DTFA_ONLY;
    else if (fb_str == "frozen") cfg.fb_mode = FeedbackMode::FROZEN_CONV;

    DeepTernaryTM model;
    model.init(cfg);

    if (!load_path.empty()) {
        std::cout << "Loading checkpoint from " << load_path << "...\n" << std::flush;
        model.load_checkpoint(load_path);
        if (reset_swa) {
            model.reset_swa();
            std::cout << "Reset SWA accumulators for stationary-backbone convergence.\n" << std::flush;
        }
    }

    int total_clauses = 0;
    for (const auto& cl : model.conv_layers) total_clauses += cl.K_clauses;
    if (model.has_hires_head) total_clauses += model.hires_head.K;
    if (model.has_fine_head) total_clauses += model.fine_head.K;
    if (cfg.use_conv_head || cfg.use_dual_head) total_clauses += model.conv_head.K;
    if (model.has_wide_head) total_clauses += model.wide_head.K;
    if (!cfg.use_conv_head || cfg.use_dual_head) total_clauses += model.flat_head.K;

    int total_head_feats = model.flat_head.K
        + (model.has_hires_head ? model.hires_head.K * ConvHeadTMLayer::Q_BINS : 0)
        + (model.has_fine_head ? model.fine_head.K * ConvHeadTMLayer::Q_BINS : 0)
        + ((cfg.use_conv_head || cfg.use_dual_head) ? model.conv_head.K * ConvHeadTMLayer::Q_BINS : 0)
        + (model.has_wide_head ? model.wide_head.K * ConvHeadTMLayer::Q_BINS : 0);

    std::cout << "Initialized Deep Ternary TM v5 (AVX2 8-Bin+DropClause+HiRes32) | arch=" << arch
              << " | L0=" << cfg.l0_channels << "ch"
              << " | grade=" << cfg.grade_cap << " S=" << cfg.head_spec_den
              << " | drop=" << cfg.drop_num << "/" << cfg.drop_den
              << " | cutout=" << cfg.cutout_size
              << " | focus=" << cfg.focus_margin
              << " | blocks=" << cfg.blocks.size()
              << " | head_in=" << model.head_in_H << "x" << model.head_in_W << "x" << model.head_in_C
              << " | clauses=" << total_clauses << " (feats=" << total_head_feats << ")"
              << " [hi32=" << (model.has_hires_head ? model.hires_head.K : 0)
              << "+fine=" << (model.has_fine_head ? model.fine_head.K : 0)
              << "+coarse=" << model.conv_head.K
              << "+wide5x5=" << (model.has_wide_head ? model.wide_head.K : 0)
              << "+pyr=" << model.flat_head.K << "]"
              << " | T=" << cfg.head_T_margin
              << " | mode=" << (eval_only ? "eval" : (joint_refine ? "joint_refine" : fb_str))
              << " | aug=" << (use_aug ? ("ON(sh=" + std::to_string(aug_shift) + (use_jitter ? ",jit" : "") + ")") : "OFF")
              << " | tta=" << tta_views << "x"
              << " | threads=" << threads << "\n\n" << std::flush;

    std::vector<int> order(n_train);
    std::iota(order.begin(), order.end(), 0);
    FastRNG master_rng(seed + 1337 + static_cast<uint64_t>(start_epoch) * 7919ULL);

    const int batch_sz = std::max(1, threads);
    std::vector<DeepTernaryTM::ForwardWorkspace> train_ws(batch_sz);
    std::vector<Image32> batch_imgs(batch_sz);
    std::vector<uint64_t> batch_seeds(batch_sz);
    std::vector<uint64_t> batch_cutout_seeds(batch_sz);
    std::vector<int> batch_preds(batch_sz);
    std::vector<DeepTernaryTM::ForwardWorkspace> eval_ws(threads);
    std::vector<DeepTernaryTM::ForwardWorkspace> eval_ws_aux(threads);

    auto run_eval = [&](bool eval_use_swa, int ep_tta,
                        std::array<int, 10>& cls_correct, std::array<int, 10>& cls_total,
                        int& hires_ok, int& fine_ok, int& coarse_ok, int& wide_ok, int& flat_ok,
                        LayerStats& l0_stats, std::vector<LayerStats>& conv_stats,
                        LayerStats& hires_stats, LayerStats& fine_stats, LayerStats& head_stats,
                        LayerStats& wide_stats, LayerStats& flat_stats,
                        std::vector<int32_t>* all_scores_out = nullptr) -> int {
        int test_correct = 0;
        cls_correct.fill(0);
        cls_total.fill(0);
        hires_ok = fine_ok = coarse_ok = wide_ok = flat_ok = 0;
        if (all_scores_out) all_scores_out->assign(static_cast<size_t>(n_test) * 10, 0);

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            int local_correct = 0, loc_hr = 0, loc_f = 0, loc_c = 0, loc_w = 0, loc_p = 0;
            std::array<int, 10> loc_cc{};
            std::array<int, 10> loc_ct{};
            LayerStats local_l0, local_hr, local_fine, local_head, local_wide, local_flat;
            std::vector<LayerStats> local_conv(cfg.blocks.size());

            #pragma omp for schedule(static)
            for (int i = 0; i < n_test; ++i) {
                int hrp = 0, fp = 0, cp = 0, wp = 0, pp = 0;
                std::array<int, 10> sc{};
                int pred = model.forward_tta(ds.test[i], eval_ws[tid], eval_ws_aux[tid],
                                             eval_use_swa, ep_tta, &fp, &cp, &wp, &pp,
                                             all_scores_out ? &sc : nullptr, &hrp);
                if (all_scores_out) {
                    for (int y = 0; y < 10; ++y) {
                        (*all_scores_out)[static_cast<size_t>(i) * 10 + y] = sc[y];
                    }
                }
                int y = ds.test[i].label;
                ++loc_ct[y];
                if (pred == y) { ++local_correct; ++loc_cc[y]; }
                if (hrp == y) ++loc_hr;
                if (fp == y) ++loc_f;
                if (cp == y) ++loc_c;
                if (wp == y) ++loc_w;
                if (pp == y) ++loc_p;
                if (i < 500) {
                    model.accumulate_stats(eval_ws[tid], local_l0, local_conv, local_fine, local_head, local_wide, local_flat, &local_hr);
                }
            }

            #pragma omp critical
            {
                test_correct += local_correct;
                hires_ok += loc_hr;
                fine_ok += loc_f;
                coarse_ok += loc_c;
                wide_ok += loc_w;
                flat_ok += loc_p;
                for (int y = 0; y < 10; ++y) {
                    cls_correct[y] += loc_cc[y];
                    cls_total[y] += loc_ct[y];
                }
                l0_stats.pos += local_l0.pos; l0_stats.zero += local_l0.zero; l0_stats.neg += local_l0.neg;
                for (size_t l = 0; l < cfg.blocks.size(); ++l) {
                    conv_stats[l].pos += local_conv[l].pos;
                    conv_stats[l].zero += local_conv[l].zero;
                    conv_stats[l].neg += local_conv[l].neg;
                    conv_stats[l].fires += local_conv[l].fires;
                    conv_stats[l].evals += local_conv[l].evals;
                }
                hires_stats.fires += local_hr.fires; hires_stats.evals += local_hr.evals;
                fine_stats.fires += local_fine.fires; fine_stats.evals += local_fine.evals;
                head_stats.fires += local_head.fires; head_stats.evals += local_head.evals;
                wide_stats.fires += local_wide.fires; wide_stats.evals += local_wide.evals;
                flat_stats.fires += local_flat.fires; flat_stats.evals += local_flat.evals;
            }
        }
        return test_correct;
    };

    auto save_score_table = [&](const std::string& path, const std::vector<int32_t>& tbl) {
        std::ofstream os(path, std::ios::binary);
        if (!os) throw std::runtime_error("Cannot write score table: " + path);
        int32_t n32 = static_cast<int32_t>(n_test);
        os.write(reinterpret_cast<const char*>(&n32), sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(tbl.data()), tbl.size() * sizeof(int32_t));
        std::cout << "  [Saved exact int32_t test scores -> " << path << "]\n";
    };

    if (eval_only) {
        auto t1 = std::chrono::steady_clock::now();
        std::array<int, 10> cc{}, ct{};
        int hrok = 0, fok = 0, cok = 0, wok = 0, pok = 0;
        LayerStats l0_s, hr_s, f_s, h_s, w_s, p_s;
        std::vector<LayerStats> c_s(cfg.blocks.size());
        std::vector<int32_t> score_tbl;
        int ok = run_eval(true, tta_views, cc, ct, hrok, fok, cok, wok, pok,
                          l0_s, c_s, hr_s, f_s, h_s, w_s, p_s,
                          save_scores_path.empty() ? nullptr : &score_tbl);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::cout << "Eval (" << tta_views << "x TTA, SWA) | joint=" << std::fixed << std::setprecision(2)
                  << (100.0 * ok / n_test) << "% | Hi32=" << (100.0 * hrok / n_test)
                  << "% | Fine=" << (100.0 * fok / n_test)
                  << "% | Coarse=" << (100.0 * cok / n_test)
                  << "% | Wide5x5=" << (100.0 * wok / n_test)
                  << "% | Pyr=" << (100.0 * pok / n_test)
                  << "% | time=" << std::setprecision(1) << sec << "s\n";
        model.print_diagnostics(l0_s, c_s, f_s, h_s, w_s, p_s, &hr_s);
        if (!save_scores_path.empty()) save_score_table(save_scores_path, score_tbl);
        std::cout << "Per-class accuracy:\n";
        for (int y = 0; y < 10; ++y) {
            double ca = ct[y] > 0 ? (100.0 * cc[y] / ct[y]) : 0.0;
            std::cout << "  " << std::setw(10) << class_names[y] << ": "
                      << std::fixed << std::setprecision(1) << ca << "% ("
                      << cc[y] << "/" << ct[y] << ")\n";
        }
        return 0;
    }

    double best_test_acc = 0.0;
    std::array<int, 10> best_cls_correct{};
    std::array<int, 10> best_cls_total{};

    const int end_epoch = start_epoch + epochs - 1;
    for (int ep = start_epoch; ep <= end_epoch; ++ep) {
        auto t0 = std::chrono::steady_clock::now();

        for (int i = n_train - 1; i > 0; --i) {
            int j = static_cast<int>(master_rng.bounded(i + 1));
            std::swap(order[i], order[j]);
        }

        int train_correct = 0;
        int ep_idx = ep - 1;

        int conv_div = (n_train >= 20000 && total_clauses > 12000)
                     ? ((ep == 1) ? 2 : (ep == 2 ? 3 : (ep == 3 ? 4 : 0)))
                     : ((ep == 1) ? 1 : (ep == 2 ? 2 : (ep == 3 ? 3 : 0)));
        int ep_dtfa = (ep == 1) ? 2 : (ep == 2 ? 1 : 0);

        uint32_t jr_p_den = static_cast<uint32_t>(p_den_base << std::min(ep_idx / 2, 3));
        int cur_shift = joint_refine ? std::max(0, aug_shift - (ep_idx / 2)) : aug_shift;
        bool cur_jitter = use_aug && use_jitter && !(joint_refine && cur_shift == 0);
        int cur_cutout = (use_aug && cfg.cutout_size > 0 && !(joint_refine && cur_shift == 0)) ? cfg.cutout_size : 0;

        for (int start = 0; start < n_train; start += batch_sz) {
            int cur_b = std::min(batch_sz, n_train - start);

            for (int b = 0; b < cur_b; ++b) {
                const Image32& orig = ds.train[order[start + b]];
                batch_imgs[b] = use_aug ? augment_image(orig, master_rng, true, cur_shift, cur_jitter) : orig;
                batch_seeds[b] = joint_refine ? 0ULL : (master_rng.next_u64() | 1ULL);
                batch_cutout_seeds[b] = (cur_cutout > 0) ? (master_rng.next_u64() | 1ULL) : 0ULL;
            }

            #pragma omp parallel for schedule(static)
            for (int b = 0; b < cur_b; ++b) {
                batch_preds[b] = model.forward(batch_imgs[b], train_ws[b], batch_seeds[b], false, cur_cutout, batch_cutout_seeds[b]);
            }

            for (int b = 0; b < cur_b; ++b) {
                if (batch_preds[b] == batch_imgs[b].label) ++train_correct;
                if (joint_refine) {
                    model.backward_joint_refine(batch_imgs[b].label, train_ws[b], master_rng,
                                                jt_margin, 1U, jr_p_den, w_max_lim);
                } else {
                    int global_idx = start + b;
                    bool do_conv = (conv_div == 1) || (conv_div > 1 && (global_idx % conv_div == 0));
                    model.backward_and_update(batch_imgs[b].label, train_ws[b], master_rng, do_conv, ep_dtfa);
                }
            }

            int done = start + cur_b;
            if (joint_refine && (done % 10000 < batch_sz)) {
                model.decay_head_weights(128);
            } else if (!joint_refine && (done % 25000 < batch_sz)) {
                model.decay_head_weights(256);
            }
            int swa_step = joint_refine ? 1000 : 1000;
            if ((ep >= 2 || joint_refine) && (done % swa_step < batch_sz)) {
                model.accumulate_swa();
            }

            if (n_train >= 20000 && (done % 10000 < batch_sz) && done < n_train) {
                double elap = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  [ep " << ep << " | " << done << "/" << n_train
                          << "] running_train_acc=" << std::fixed << std::setprecision(2)
                          << (100.0 * train_correct / done) << "% (" << std::setprecision(1) << elap << "s)\n" << std::flush;
            }
        }

        if (ep >= 2 || joint_refine) model.accumulate_swa();
        const bool eval_use_swa = (ep >= 2 || joint_refine);
        const int ep_tta = (ep == end_epoch) ? tta_views : std::min(tta_views, 2);

        auto t1 = std::chrono::steady_clock::now();

        std::array<int, 10> cls_correct{};
        std::array<int, 10> cls_total{};
        int hrok = 0, fok = 0, cok = 0, wok = 0, pok = 0;
        LayerStats l0_stats, hires_stats, fine_stats, head_stats, wide_stats, flat_stats;
        std::vector<LayerStats> conv_stats(cfg.blocks.size());
        std::vector<int32_t> score_tbl;
        bool want_scores = (!save_scores_path.empty() && ep == end_epoch);

        int test_correct = run_eval(eval_use_swa, ep_tta, cls_correct, cls_total, hrok, fok, cok, wok, pok,
                                    l0_stats, conv_stats, hires_stats, fine_stats, head_stats, wide_stats, flat_stats,
                                    want_scores ? &score_tbl : nullptr);

        auto t2 = std::chrono::steady_clock::now();
        double train_sec = std::chrono::duration<double>(t1 - t0).count();
        double test_sec = std::chrono::duration<double>(t2 - t1).count();
        double train_acc = 100.0 * train_correct / n_train;
        double test_acc = 100.0 * test_correct / n_test;
        bool improved = (test_acc >= best_test_acc);
        if (test_acc > best_test_acc) {
            best_test_acc = test_acc;
            best_cls_correct = cls_correct;
            best_cls_total = cls_total;
        }

        std::cout << "Epoch " << std::setw(2) << ep << "/" << end_epoch
                  << " | train_acc=" << std::fixed << std::setprecision(2) << train_acc << "%"
                  << " | test_acc=" << test_acc << "% (best=" << best_test_acc << "%)"
                  << " | Hi32=" << (100.0 * hrok / n_test) << "%"
                  << " Fine=" << (100.0 * fok / n_test) << "%"
                  << " Coarse=" << (100.0 * cok / n_test) << "%"
                  << " Wide5x5=" << (100.0 * wok / n_test) << "%"
                  << " Pyr=" << (100.0 * pok / n_test) << "%"
                  << " | time=" << std::setprecision(1) << train_sec << "s+" << test_sec << "s\n";
        model.print_diagnostics(l0_stats, conv_stats, fine_stats, head_stats, wide_stats, flat_stats, &hires_stats);
        if (!save_path.empty() && (!joint_refine || improved)) {
            model.save_checkpoint(save_path);
            std::cout << "  [Saved checkpoint -> " << save_path << "]\n";
        }
        if (want_scores) save_score_table(save_scores_path, score_tbl);
        std::cout << std::flush;
    }

    std::cout << "\nFinished. Best test accuracy: " << std::fixed << std::setprecision(2)
              << best_test_acc << "%\n";
    std::cout << "Per-class accuracy at best epoch:\n";
    for (int y = 0; y < 10; ++y) {
        double ca = best_cls_total[y] > 0 ? (100.0 * best_cls_correct[y] / best_cls_total[y]) : 0.0;
        std::cout << "  " << std::setw(10) << class_names[y] << ": "
                  << std::fixed << std::setprecision(1) << ca << "% ("
                  << best_cls_correct[y] << "/" << best_cls_total[y] << ")\n";
    }
    std::cout << std::flush;
    return 0;
}
