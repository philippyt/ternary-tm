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
              << "  --val-split <N>       Hold out last N train images as val (0=use test set, default: 0)\n"
              << "  --arch <name>         3layer_v5 | 2layer_wide_v5 | specialist_v5 | hog_v6 | edge_v6 | color_v6 | arbiter_v6\n"
              << "  --vision <mode>       full96 | hog | edge | color (override preset front-end)\n"
              << "  --pair <c0> <c1>      Binary pairwise arbiter mode on classes c0 vs c1\n"
              << "  --fb <mode>           hybrid | backprop | dtfa | frozen (default: hybrid)\n"
              << "  --l0-ch <N>           Layer 0 ternary channels (48 | 64 | 96 for full96)\n"
              << "  --hires-patch <N>     Direct 32x32 HiResHead patch size (5 or 7)\n"
              << "  --hires-clauses <N>   Direct 32x32 HiResHead clauses (0=off)\n"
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
              << "  --tta <1|2|4|6|10|14|-4> Test-time multi-view + zoom views (default: 2)\n"
              << "  --save-scores <path>  Save exact int32_t test score table for pure-int ensemble\n"
              << "  --merge-scores <f..>  Evaluate pure-integer composite of multiple saved score tables\n"
              << "  --arbiters <c0:c1:f..> Pairwise binary arbiter score tables for Top-2 resolution\n"
              << "  --arb-weight <W>      Integer vote weight per arbiter in span-1024 units (default: 2)\n"
              << "  --threads <N>         OpenMP threads (default: 4)\n"
              << "  --seed <N>            RNG seed (default: 42)\n";
}

DTTMConfig build_preset(const std::string& arch) {
    DTTMConfig cfg;
    cfg.vision_mode = VisionMode::FULL_96;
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

    if (arch == "hog_v6") {
        // v6 Specialist 1: Color-Invariant 32ch Pure-Integer HOG + Curvature (32->96->160, 34,768 clauses / 244k feats!)
        cfg.vision_mode = VisionMode::HOG_SHAPE;
        cfg.l0_channels = 32;
        cfg.hires_patch = 5;
        cfg.hires_stride = 2;
        cfg.hires_head_clauses = 8000;
        cfg.fine_head_clauses = 8000;
        cfg.head_clauses = 8000;
        cfg.wide_head_clauses = 6000;
        cfg.flat_head_clauses = 4000;
        cfg.head_T_margin = 4600;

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
    } else if (arch == "edge_v6") {
        // v6 Specialist 2: 32ch Pure-Integer Canny NMS Thin Contours + Multi-Scale Adaptive/Otsu (32->96->160, 34,768 clauses!)
        cfg.vision_mode = VisionMode::EDGE_ADAPTIVE;
        cfg.l0_channels = 32;
        cfg.hires_patch = 5;
        cfg.hires_stride = 2;
        cfg.hires_head_clauses = 9000;
        cfg.fine_head_clauses = 8000;
        cfg.head_clauses = 7000;
        cfg.wide_head_clauses = 6000;
        cfg.flat_head_clauses = 4000;
        cfg.head_T_margin = 4600;

        BlockConfig b1;
        b1.C_out = 64; b1.K_patch = 3; b1.stride = 2; b1.K_clauses = 384;
        b1.dense_concat = true; b1.pool_2x2 = false;
        b1.T_margin = 4; b1.max_inc = 14;
        b1.spec_num = 63; b1.spec_den = 64; b1.abs_num = 1; b1.abs_den = 4;

        BlockConfig b2;
        b2.C_out = 64; b2.K_patch = 3; b2.stride = 1; b2.K_clauses = 384;
        b2.dense_concat = true; b2.pool_2x2 = true;
        b2.T_margin = 4; b2.max_inc = 14;
        b2.spec_num = 63; b2.spec_den = 64; b2.abs_num = 1; b2.abs_den = 4;

        cfg.blocks = {b1, b2};
    } else if (arch == "color_v6") {
        // v6 Specialist 3: 48ch Pure-Integer Multi-Level Absolute + Adaptive + Opponent Color Thermometers (48->112->176, 34,768 clauses!)
        cfg.vision_mode = VisionMode::COLOR_THERM;
        cfg.l0_channels = 48;
        cfg.hires_patch = 5;
        cfg.hires_stride = 2;
        cfg.hires_head_clauses = 8000;
        cfg.fine_head_clauses = 8000;
        cfg.head_clauses = 7000;
        cfg.wide_head_clauses = 6000;
        cfg.flat_head_clauses = 5000;
        cfg.head_T_margin = 5200;
        cfg.head_abs_num = 3;
        cfg.head_abs_den = 5; // Tighter 60% Kleene match for denser color thermometer maps!
        cfg.flat_abs_num = 1;
        cfg.flat_abs_den = 2;

        BlockConfig b1;
        b1.C_out = 64; b1.K_patch = 5; b1.stride = 2; b1.K_clauses = 384;
        b1.dense_concat = true; b1.pool_2x2 = false;
        b1.T_margin = 4; b1.max_inc = 14;
        b1.spec_num = 63; b1.spec_den = 64; b1.abs_num = 1; b1.abs_den = 3;

        BlockConfig b2;
        b2.C_out = 64; b2.K_patch = 3; b2.stride = 1; b2.K_clauses = 384;
        b2.dense_concat = true; b2.pool_2x2 = true;
        b2.T_margin = 4; b2.max_inc = 14;
        b2.spec_num = 63; b2.spec_den = 64; b2.abs_num = 1; b2.abs_den = 3;

        cfg.blocks = {b1, b2};
    } else if (arch == "hog_color_v6") {
        // v6 Specialist A: Joint 64ch HOG + Multi-Scale 4x4/8x8 Pooled Color-Opponent Histograms (64->128->192, 32,768 clauses!)
        cfg.vision_mode = VisionMode::HOG_COLOR;
        cfg.l0_channels = 64;
        cfg.hires_patch = 5;
        cfg.hires_stride = 2;
        cfg.hires_head_clauses = 8000;
        cfg.fine_head_clauses = 7000;
        cfg.head_clauses = 7000;
        cfg.wide_head_clauses = 6000;
        cfg.flat_head_clauses = 4000;
        cfg.head_T_margin = 4600;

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
    } else if (arch == "shog_v6") {
        // v6 Specialist B: 48ch Signed 0..360° Multi-Scale HOG (3x3/6x6/12x12) + Chromatic-Gradient HOG + 6x6 Color (48->112->176, 34,768 clauses!)
        cfg.vision_mode = VisionMode::SIGNED_HOG;
        cfg.l0_channels = 48;
        cfg.hires_patch = 5;
        cfg.hires_stride = 2;
        cfg.hires_head_clauses = 8000;
        cfg.fine_head_clauses = 8000;
        cfg.head_clauses = 8000;
        cfg.wide_head_clauses = 6000;
        cfg.flat_head_clauses = 4000;
        cfg.head_T_margin = 4600;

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
    } else if (arch == "arbiter_v6") {
        // v6 Binary Pairwise Arbiter: 64ch HOG+Color (64->128->192) + 16,000 dedicated 2-class clauses (8,000/class!)
        cfg.vision_mode = VisionMode::HOG_COLOR;
        cfg.l0_channels = 64;
        cfg.hires_patch = 5;
        cfg.hires_stride = 2;
        cfg.hires_head_clauses = 4000;
        cfg.fine_head_clauses = 4000;
        cfg.head_clauses = 3500;
        cfg.wide_head_clauses = 2500;
        cfg.flat_head_clauses = 2000;
        cfg.head_T_margin = 5500;
        cfg.neg_hard_pct = 100;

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
    } else if (arch == "2layer_wide_v5") {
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
    std::string vision_override = "";
    std::string fb_str = "hybrid";
    std::string load_path = "";
    std::string save_path = "";
    std::string save_scores_path = "";
    std::vector<std::string> merge_score_paths;
    std::vector<std::string> arbiter_specs;
    int arb_weight = 2;
    int pair_c0 = -1, pair_c1 = -1;
    int val_split = 0;
    int epochs = 6;
    int start_epoch = 1;
    int train_limit = 50000;
    int test_limit = 10000;
    int l0_ch_override = -1;
    int hires_patch_override = -1;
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
        else if (arg == "--vision" && i + 1 < argc) vision_override = argv[++i];
        else if (arg == "--pair" && i + 2 < argc) { pair_c0 = std::stoi(argv[++i]); pair_c1 = std::stoi(argv[++i]); }
        else if (arg == "--val-split" && i + 1 < argc) val_split = std::stoi(argv[++i]);
        else if (arg == "--fb" && i + 1 < argc) fb_str = argv[++i];
        else if (arg == "--load" && i + 1 < argc) load_path = argv[++i];
        else if (arg == "--save" && i + 1 < argc) save_path = argv[++i];
        else if (arg == "--save-scores" && i + 1 < argc) save_scores_path = argv[++i];
        else if (arg == "--merge-scores") {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                merge_score_paths.push_back(argv[++i]);
            }
        }
        else if (arg == "--arbiters") {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                arbiter_specs.push_back(argv[++i]);
            }
        }
        else if (arg == "--arb-weight" && i + 1 < argc) arb_weight = std::stoi(argv[++i]);
        else if (arg == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (arg == "--start-epoch" && i + 1 < argc) start_epoch = std::stoi(argv[++i]);
        else if (arg == "--train-limit" && i + 1 < argc) train_limit = std::stoi(argv[++i]);
        else if (arg == "--test-limit" && i + 1 < argc) test_limit = std::stoi(argv[++i]);
        else if (arg == "--l0-ch" && i + 1 < argc) l0_ch_override = std::stoi(argv[++i]);
        else if (arg == "--hires-patch" && i + 1 < argc) hires_patch_override = std::stoi(argv[++i]);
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

    // Optional clean validation split from end of train set (zero test-set touch!)
    std::vector<Image32> eval_pool;
    int train_avail = static_cast<int>(ds.train.size());
    if (val_split > 0 && val_split < train_avail) {
        int split_at = train_avail - val_split;
        eval_pool.assign(ds.train.begin() + split_at, ds.train.end());
        train_avail = split_at;
        std::cout << "  [Validation split active: train_avail=" << train_avail
                  << ", val_pool=" << eval_pool.size() << " (test set untouched)]\n";
    } else {
        eval_pool = ds.test;
    }

    const int n_test = std::min(test_limit, static_cast<int>(eval_pool.size()));

    static const char* class_names[10] = {
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    };

    // Pure-integer Multi-Architecture Composite + Optional Top-2 Pairwise Arbiter Evaluator!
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
            int cnt = std::min(n_test, saved_n);
            for (int i = 0; i < cnt; ++i) {
                const int32_t* row = tables[m].data() + static_cast<size_t>(i) * 10;
                int best_y = 0;
                int32_t mn = row[0], mx = row[0];
                for (int y = 0; y < 10; ++y) {
                    if (row[y] > row[best_y]) best_y = y;
                    if (row[y] < mn) mn = row[y];
                    if (row[y] > mx) mx = row[y];
                }
                abs_sum += static_cast<int64_t>(mx - mn);
                if (best_y == eval_pool[i].label) ++ok;
            }
            scale_denom[m] = std::max<int64_t>(1, abs_sum / std::max(1, cnt));
            std::cout << "  Model [" << merge_score_paths[m] << "] solo_acc=" << std::fixed << std::setprecision(2)
                      << (100.0 * ok / cnt) << "% (avg_int_span=" << scale_denom[m] << ")\n";
        }

        // Load optional Binary Pairwise Arbiters: format "c0:c1:path"
        struct ArbiterData {
            int c0 = 0;
            int c1 = 1;
            std::string path;
            std::vector<int32_t> table;
            int64_t avg_span = 1;
            int triggered = 0;
            int flipped = 0;
            int fixed = 0;
            int broken = 0;
        };
        std::vector<ArbiterData> arbiters;
        for (const auto& spec : arbiter_specs) {
            size_t p1 = spec.find(':');
            size_t p2 = (p1 != std::string::npos) ? spec.find(':', p1 + 1) : std::string::npos;
            if (p1 == std::string::npos || p2 == std::string::npos) {
                throw std::runtime_error("Invalid --arbiters spec (expected c0:c1:path): " + spec);
            }
            ArbiterData ad;
            ad.c0 = std::stoi(spec.substr(0, p1));
            ad.c1 = std::stoi(spec.substr(p1 + 1, p2 - p1 - 1));
            ad.path = spec.substr(p2 + 1);
            std::ifstream is(ad.path, std::ios::binary);
            if (!is) throw std::runtime_error("Cannot read arbiter score file: " + ad.path);
            int32_t saved_n = 0;
            is.read(reinterpret_cast<char*>(&saved_n), sizeof(int32_t));
            ad.table.resize(static_cast<size_t>(saved_n) * 10);
            is.read(reinterpret_cast<char*>(ad.table.data()), ad.table.size() * sizeof(int32_t));
            // Report solo binary accuracy on {c0, c1} subset & unsupervised pairwise span
            int pair_ok = 0, pair_tot = 0;
            int64_t span_sum = 0;
            int cnt = std::min(n_test, saved_n);
            for (int i = 0; i < cnt; ++i) {
                const int32_t* row = ad.table.data() + static_cast<size_t>(i) * 10;
                int64_t diff = static_cast<int64_t>(row[ad.c0]) - static_cast<int64_t>(row[ad.c1]);
                span_sum += (diff < 0) ? -diff : diff;
                int lbl = eval_pool[i].label;
                if (lbl == ad.c0 || lbl == ad.c1) {
                    ++pair_tot;
                    int pred = (row[ad.c0] >= row[ad.c1]) ? ad.c0 : ad.c1;
                    if (pred == lbl) ++pair_ok;
                }
            }
            ad.avg_span = std::max<int64_t>(1, span_sum / std::max(1, cnt));
            std::cout << "  Arbiter [" << class_names[ad.c0] << "<->" << class_names[ad.c1]
                      << " | " << ad.path << "] binary_acc=" << std::fixed << std::setprecision(2)
                      << (pair_tot > 0 ? (100.0 * pair_ok / pair_tot) : 0.0)
                      << "% (" << pair_ok << "/" << pair_tot << ", avg_pair_span=" << ad.avg_span << ")\n";
            arbiters.push_back(std::move(ad));
        }

        // Pure-integer normalized composite vote sum (integer multiply by 1024 / avg_span -> zero floats!)
        int ens_ok_raw = 0, ens_ok_norm = 0, ens_top2 = 0, ens_top3 = 0, ens_ok_arb = 0;
        std::array<int, 10> cc_raw{}, cc_norm{}, cc_arb{}, ct{};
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
            int br = 0;
            for (int y = 1; y < 10; ++y) if (raw_sum[y] > raw_sum[br]) br = y;

            // Find Top-1, Top-2, Top-3 of span-balanced pure-integer composite
            int ord[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
            std::sort(ord, ord + 10, [&](int a, int b) { return norm_sum[a] > norm_sum[b]; });
            int top1 = ord[0], top2 = ord[1], top3 = ord[2];

            int label = eval_pool[i].label;
            ++ct[label];
            if (br == label) { ++ens_ok_raw; ++cc_raw[label]; }
            if (top1 == label) { ++ens_ok_norm; ++cc_norm[label]; }
            if (top1 == label || top2 == label) ++ens_top2;
            if (top1 == label || top2 == label || top3 == label) ++ens_top3;

            int final_pred = top1;
            if (!arbiters.empty()) {
                for (auto& ad : arbiters) {
                    if ((top1 == ad.c0 && top2 == ad.c1) || (top1 == ad.c1 && top2 == ad.c0)) {
                        ++ad.triggered;
                        const int32_t* arow = ad.table.data() + static_cast<size_t>(i) * 10;
                        int64_t arb_margin = ((static_cast<int64_t>(arow[ad.c0]) - static_cast<int64_t>(arow[ad.c1])) * 1024LL) / ad.avg_span;
                        int64_t base_margin = norm_sum[ad.c0] - norm_sum[ad.c1];
                        int64_t comb = base_margin + static_cast<int64_t>(arb_weight) * arb_margin;
                        int cand = (comb >= 0) ? ad.c0 : ad.c1;
                        if (cand != top1) {
                            ++ad.flipped;
                            if (cand == label && top1 != label) ++ad.fixed;
                            if (cand != label && top1 == label) ++ad.broken;
                        }
                        final_pred = cand;
                        break;
                    }
                }
            }
            if (final_pred == label) { ++ens_ok_arb; ++cc_arb[label]; }
        }

        std::cout << "\nPure-Integer Composite (" << tables.size() << " models):\n"
                  << "  Direct int-sum Top-1        : " << std::fixed << std::setprecision(2) << (100.0 * ens_ok_raw / n_test) << "%\n"
                  << "  Span-balanced Top-1         : " << (100.0 * ens_ok_norm / n_test) << "%\n"
                  << "  Span-balanced Top-2 / Top-3 : " << (100.0 * ens_top2 / n_test) << "% / " << (100.0 * ens_top3 / n_test) << "%\n";
        if (!arbiters.empty()) {
            std::cout << "  + Pairwise Arbiters (w=" << arb_weight << ")   : " << (100.0 * ens_ok_arb / n_test) << "% ("
                      << (ens_ok_arb - ens_ok_norm >= 0 ? "+" : "") << (ens_ok_arb - ens_ok_norm) << " imgs)\n";
            for (const auto& ad : arbiters) {
                std::cout << "    Pair " << std::setw(10) << class_names[ad.c0] << "<->" << std::left << std::setw(10)
                          << class_names[ad.c1] << std::right
                          << " | trig=" << std::setw(4) << ad.triggered
                          << " | flip=" << std::setw(3) << ad.flipped
                          << " | fixed=" << std::setw(3) << ad.fixed
                          << " | broken=" << std::setw(3) << ad.broken
                          << " | net=" << (ad.fixed - ad.broken >= 0 ? "+" : "") << (ad.fixed - ad.broken) << "\n";
            }
        }
        const auto& cc_best = !arbiters.empty() ? cc_arb : ((ens_ok_norm >= ens_ok_raw) ? cc_norm : cc_raw);
        std::cout << "Per-class accuracy:\n";
        for (int y = 0; y < 10; ++y) {
            double ca = ct[y] > 0 ? (100.0 * cc_best[y] / ct[y]) : 0.0;
            std::cout << "  " << std::setw(10) << class_names[y] << ": "
                      << std::fixed << std::setprecision(1) << ca << "% ("
                      << cc_best[y] << "/" << ct[y] << ")\n";
        }
        return 0;
    }

    const bool pair_mode = (pair_c0 >= 0 && pair_c1 >= 0 && pair_c0 != pair_c1 && pair_c0 < 10 && pair_c1 < 10);

    // Build active training set (either full 10-class up to train_limit, or binary pair {pair_c0, pair_c1} remapped to {0, 1})
    std::vector<Image32> train_data;
    int scan_train = std::min(train_limit, train_avail);
    if (pair_mode) {
        train_data.reserve(static_cast<size_t>(scan_train) / 5 + 16);
        for (int i = 0; i < scan_train; ++i) {
            int lbl = ds.train[i].label;
            if (lbl == pair_c0 || lbl == pair_c1) {
                Image32 copy = ds.train[i];
                copy.label = (lbl == pair_c0) ? 0 : 1;
                train_data.push_back(copy);
            }
        }
    } else {
        train_data.assign(ds.train.begin(), ds.train.begin() + scan_train);
    }
    const int n_train = static_cast<int>(train_data.size());

    DTTMConfig cfg = build_preset(arch);
    cfg.seed = seed;
    if (pair_mode) cfg.num_classes = 2;
    if (!vision_override.empty()) {
        if (vision_override == "hog") cfg.vision_mode = VisionMode::HOG_SHAPE;
        else if (vision_override == "edge") cfg.vision_mode = VisionMode::EDGE_ADAPTIVE;
        else if (vision_override == "color") cfg.vision_mode = VisionMode::COLOR_THERM;
        else if (vision_override == "hogcol") cfg.vision_mode = VisionMode::HOG_COLOR;
        else if (vision_override == "shog") cfg.vision_mode = VisionMode::SIGNED_HOG;
        else cfg.vision_mode = VisionMode::FULL_96;
    }
    if (l0_ch_override > 0) cfg.l0_channels = l0_ch_override;
    if (hires_patch_override > 0) cfg.hires_patch = hires_patch_override;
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

    std::cout << "Initialized Deep Ternary TM v6 (Composite+Arbiters) | arch=" << arch
              << " | vision=" << vision_mode_name(cfg.vision_mode) << "(" << cfg.l0_channels << "ch)";
    if (pair_mode) {
        std::cout << " | PAIR=" << class_names[pair_c0] << "(" << pair_c0 << ")<->"
                  << class_names[pair_c1] << "(" << pair_c1 << ") [n_train=" << n_train << "]";
    }
    std::cout << " | grade=" << cfg.grade_cap << " S=" << cfg.head_spec_den
              << " | drop=" << cfg.drop_num << "/" << cfg.drop_den
              << " | cutout=" << cfg.cutout_size
              << " | focus=" << cfg.focus_margin
              << " | blocks=" << cfg.blocks.size()
              << " | head_in=" << model.head_in_H << "x" << model.head_in_W << "x" << model.head_in_C
              << " | clauses=" << total_clauses << " (feats=" << total_head_feats << ")"
              << " [hi32(" << cfg.hires_patch << "x" << cfg.hires_patch << ")=" << (model.has_hires_head ? model.hires_head.K : 0)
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
                        int& n_eval_counted,
                        std::vector<int32_t>* all_scores_out = nullptr) -> int {
        int test_correct = 0;
        n_eval_counted = 0;
        cls_correct.fill(0);
        cls_total.fill(0);
        hires_ok = fine_ok = coarse_ok = wide_ok = flat_ok = 0;
        if (all_scores_out) all_scores_out->assign(static_cast<size_t>(n_test) * 10, 0);

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            int local_correct = 0, local_counted = 0;
            int loc_hr = 0, loc_f = 0, loc_c = 0, loc_w = 0, loc_p = 0;
            std::array<int, 10> loc_cc{};
            std::array<int, 10> loc_ct{};
            LayerStats local_l0, local_hr, local_fine, local_head, local_wide, local_flat;
            std::vector<LayerStats> local_conv(cfg.blocks.size());
            int stats_samples = 0;

            #pragma omp for schedule(static)
            for (int i = 0; i < n_test; ++i) {
                int orig_y = eval_pool[i].label;
                bool in_pair = (!pair_mode) || (orig_y == pair_c0 || orig_y == pair_c1);
                if (!in_pair && !all_scores_out) continue; // Fast 5x eval on pair subset when not saving full score table!

                int hrp = 0, fp = 0, cp = 0, wp = 0, pp = 0;
                std::array<int, 10> sc{};
                int pred = model.forward_tta(eval_pool[i], eval_ws[tid], eval_ws_aux[tid],
                                             eval_use_swa, ep_tta, &fp, &cp, &wp, &pp,
                                             all_scores_out ? &sc : nullptr, &hrp);
                if (all_scores_out) {
                    if (pair_mode) {
                        (*all_scores_out)[static_cast<size_t>(i) * 10 + pair_c0] = sc[0];
                        (*all_scores_out)[static_cast<size_t>(i) * 10 + pair_c1] = sc[1];
                    } else {
                        for (int y = 0; y < 10; ++y) {
                            (*all_scores_out)[static_cast<size_t>(i) * 10 + y] = sc[y];
                        }
                    }
                }
                if (in_pair) {
                    int y_target = pair_mode ? ((orig_y == pair_c0) ? 0 : 1) : orig_y;
                    ++local_counted;
                    ++loc_ct[orig_y];
                    if (pred == y_target) { ++local_correct; ++loc_cc[orig_y]; }
                    if (hrp == y_target) ++loc_hr;
                    if (fp == y_target) ++loc_f;
                    if (cp == y_target) ++loc_c;
                    if (wp == y_target) ++loc_w;
                    if (pp == y_target) ++loc_p;
                    if (stats_samples < 125) {
                        model.accumulate_stats(eval_ws[tid], local_l0, local_conv, local_fine, local_head, local_wide, local_flat, &local_hr);
                        ++stats_samples;
                    }
                }
            }

            #pragma omp critical
            {
                test_correct += local_correct;
                n_eval_counted += local_counted;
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

    auto print_per_class = [&](const std::array<int, 10>& cc, const std::array<int, 10>& ct) {
        for (int y = 0; y < 10; ++y) {
            if (pair_mode && y != pair_c0 && y != pair_c1) continue;
            double ca = ct[y] > 0 ? (100.0 * cc[y] / ct[y]) : 0.0;
            std::cout << "  " << std::setw(10) << class_names[y] << ": "
                      << std::fixed << std::setprecision(1) << ca << "% ("
                      << cc[y] << "/" << ct[y] << ")\n";
        }
    };

    if (eval_only) {
        auto t1 = std::chrono::steady_clock::now();
        std::array<int, 10> cc{}, ct{};
        int hrok = 0, fok = 0, cok = 0, wok = 0, pok = 0, n_ev = 0;
        LayerStats l0_s, hr_s, f_s, h_s, w_s, p_s;
        std::vector<LayerStats> c_s(cfg.blocks.size());
        std::vector<int32_t> score_tbl;
        int ok = run_eval(true, tta_views, cc, ct, hrok, fok, cok, wok, pok,
                          l0_s, c_s, hr_s, f_s, h_s, w_s, p_s, n_ev,
                          save_scores_path.empty() ? nullptr : &score_tbl);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        int denom = std::max(1, n_ev);
        std::cout << "Eval (" << tta_views << "x TTA, SWA) | joint=" << std::fixed << std::setprecision(2)
                  << (100.0 * ok / denom) << "% | Hi32=" << (100.0 * hrok / denom)
                  << "% | Fine=" << (100.0 * fok / denom)
                  << "% | Coarse=" << (100.0 * cok / denom)
                  << "% | Wide5x5=" << (100.0 * wok / denom)
                  << "% | Pyr=" << (100.0 * pok / denom)
                  << "% | time=" << std::setprecision(1) << sec << "s\n";
        model.print_diagnostics(l0_s, c_s, f_s, h_s, w_s, p_s, &hr_s);
        if (!save_scores_path.empty()) save_score_table(save_scores_path, score_tbl);
        std::cout << "Per-class accuracy:\n";
        print_per_class(cc, ct);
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

        const int swa_step = (n_train <= 12000) ? 500 : 1000;

        for (int start = 0; start < n_train; start += batch_sz) {
            int cur_b = std::min(batch_sz, n_train - start);

            for (int b = 0; b < cur_b; ++b) {
                const Image32& orig = train_data[order[start + b]];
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
        int hrok = 0, fok = 0, cok = 0, wok = 0, pok = 0, n_ev = 0;
        LayerStats l0_stats, hires_stats, fine_stats, head_stats, wide_stats, flat_stats;
        std::vector<LayerStats> conv_stats(cfg.blocks.size());
        std::vector<int32_t> score_tbl;
        bool want_scores = (!save_scores_path.empty() && ep == end_epoch);

        int test_correct = run_eval(eval_use_swa, ep_tta, cls_correct, cls_total, hrok, fok, cok, wok, pok,
                                    l0_stats, conv_stats, hires_stats, fine_stats, head_stats, wide_stats, flat_stats,
                                    n_ev, want_scores ? &score_tbl : nullptr);

        auto t2 = std::chrono::steady_clock::now();
        double train_sec = std::chrono::duration<double>(t1 - t0).count();
        double test_sec = std::chrono::duration<double>(t2 - t1).count();
        int denom = std::max(1, n_ev);
        double train_acc = 100.0 * train_correct / std::max(1, n_train);
        double test_acc = 100.0 * test_correct / denom;
        bool improved = (test_acc >= best_test_acc);
        if (test_acc > best_test_acc) {
            best_test_acc = test_acc;
            best_cls_correct = cls_correct;
            best_cls_total = cls_total;
        }

        std::cout << "Epoch " << std::setw(2) << ep << "/" << end_epoch
                  << " | train_acc=" << std::fixed << std::setprecision(2) << train_acc << "%"
                  << " | test_acc=" << test_acc << "% (best=" << best_test_acc << "%)"
                  << " | Hi32=" << (100.0 * hrok / denom) << "%"
                  << " Fine=" << (100.0 * fok / denom) << "%"
                  << " Coarse=" << (100.0 * cok / denom) << "%"
                  << " Wide5x5=" << (100.0 * wok / denom) << "%"
                  << " Pyr=" << (100.0 * pok / denom) << "%"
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
    print_per_class(best_cls_correct, best_cls_total);
    std::cout << std::flush;
    return 0;
}
