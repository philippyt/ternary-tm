#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>
#include "utm_conv_head.hpp"
#include "utm_rng.hpp"
#include "utm_tensor.hpp"
#include "utm_vision.hpp"

namespace utm {

struct VisionConfig {
    int H = 32, W = 32, C = 3;
    int num_classes = 10;

    int hires_clauses  = 5000; // 3x3 s2 d1 on full HxW (sharp 3x3 micro-parts)
    int hires2_clauses = 5000; // 3x3 s2 d2 on full HxW (sharp 5x5 un-blurred parts, shares p1!)
    int mid_clauses    = 6000; // 3x3 s1 d1 on H/2 x W/2
    int coarse_clauses = 5000; // 3x3 s1 d2 on H/2 x W/2
    int wide_clauses   = 3000; // 3x3 s1 d2 on H/4 x W/4
    int pyr_clauses    = 3000; // H/4xW/4 + 4x4+2x2+1x1 holistic grid

    int T_margin = 3600;
    int max_inc = 40;
    uint32_t spec_den = 128;
    int grade_cap = 4;
    int quad_cap = 6;
    int global_cap = 8;
    uint32_t drop_num = 1;
    uint32_t drop_den = 4;
    int neg_hard_pct = 75;
    int cutout_size = 6;
    bool use_subspace_routing = true;
    int view_mode = 0; // 0 = Multi-Scale HOG + Color Opponents; 1 = Steerable Bars + Adaptive Thresh + Hue Wheel
    bool dense_k5 = false; // If true, coarse & wide use dense 5x5 patches (zero extra stripped bytes!)
    uint64_t seed = 42;
};

// Unified Multi-Scale Pure-Integer Vision Ternary TM (works identically on 28x28x1, 32x32x3, 64x64x3, 10..200 cls!)
struct UnifiedVisionTM {
    VisionConfig cfg;
    int l0_C = 64;

    ConvPatchHeadTM hires_head;
    ConvPatchHeadTM hires2_head;
    ConvPatchHeadTM mid_head;
    ConvPatchHeadTM coarse_head;
    ConvPatchHeadTM wide_head;
    FlatPyrHeadTM   pyr_head;

    bool has_hires = false, has_hires2 = false, has_mid = false, has_coarse = false, has_wide = false, has_pyr = false;
    bool extra_down = false; // Automatically pool 64x64 -> 32x32 before multi-scale heads!

    std::vector<int32_t> joint_bias;
    std::vector<int64_t> joint_bias_acc;
    int joint_swa_count = 0;

    void init(const VisionConfig& c) {
        cfg = c;
        l0_C = universal_vision_channels(cfg.C);
        FastRNG rng(cfg.seed);

        extra_down = (cfg.H > 40 || cfg.W > 40);
        const int h1 = extra_down ? std::max(1, cfg.H / 2) : cfg.H;
        const int w1 = extra_down ? std::max(1, cfg.W / 2) : cfg.W;
        const int h2 = std::max(1, h1 / 2), w2 = std::max(1, w1 / 2);
        const int h4 = std::max(1, h2 / 2), w4 = std::max(1, w2 / 2);

        has_hires  = (cfg.hires_clauses > 0);
        has_hires2 = (cfg.hires2_clauses > 0 && h1 >= 5 && w1 >= 5);
        has_mid    = (cfg.mid_clauses > 0);
        has_coarse = (cfg.coarse_clauses > 0);
        has_wide   = (cfg.wide_clauses > 0 && h4 >= 5 && w4 >= 5);
        has_pyr    = (cfg.pyr_clauses > 0);

        if (has_hires) {
            // 3x3 dense stride-2 on full HxW (sharp 3x3 un-aliased micro-parts)
            hires_head.init(cfg.num_classes, cfg.hires_clauses, h1, w1, l0_C, 3, 2, rng,
                            cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2,
                            cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                            cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 1);
        }
        if (has_hires2) {
            // 3x3 dilated-2 stride-2 on full HxW (sharp 5x5 parts WITHOUT 2x2 pooling blur, shares p1!)
            hires2_head.init(cfg.num_classes, cfg.hires2_clauses, h1, w1, l0_C, 3, 2, rng,
                             cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2,
                             cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                             cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 2);
        }
        if (has_mid) {
            // 3x3 stride 1 on H/2 x W/2 (fine-to-mid parts)
            mid_head.init(cfg.num_classes, cfg.mid_clauses, h2, w2, l0_C, 3, 1, rng,
                          cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2,
                          cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                          cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 1);
        }
        if (has_coarse) {
            // 5x5 dense (when dense_k5=true) or 3x3 dilated-2 on H/2 x W/2 (= 10x10 full-image field)
            int ck = cfg.dense_k5 ? 5 : 3;
            int cd = cfg.dense_k5 ? 1 : 2;
            coarse_head.init(cfg.num_classes, cfg.coarse_clauses, h2, w2, l0_C, ck, 1, rng,
                             cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2,
                             cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                             cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, cd);
        }
        if (has_wide) {
            // 5x5 dense (when dense_k5=true) or 3x3 dilated-2 on H/4 x W/4 (= 20x20 whole-object geometry)
            int wk = cfg.dense_k5 ? 5 : 3;
            int wd = cfg.dense_k5 ? 1 : 2;
            wide_head.init(cfg.num_classes, cfg.wide_clauses, h4, w4, l0_C, wk, 1, rng,
                           cfg.T_margin, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5,
                           cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                           cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, wd);
        }
        if (has_pyr) {
            // Whole-Image Holistic Grid Head (1-bin T scaled to T_margin/3 so it trains with full signal!)
            pyr_head.init(cfg.num_classes, cfg.pyr_clauses, h4, w4, l0_C, rng,
                          std::max(400, cfg.T_margin / 3), 128, cfg.spec_den, 128, 1, 4, 16,
                          cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing);
        }

        joint_bias.assign(cfg.num_classes, 0);
        joint_bias_acc.assign(cfg.num_classes, 0);
        joint_swa_count = 0;
    }

    void accumulate_swa() {
        if (has_hires)  hires_head.accumulate_swa();
        if (has_hires2) hires2_head.accumulate_swa();
        if (has_mid)    mid_head.accumulate_swa();
        if (has_coarse) coarse_head.accumulate_swa();
        if (has_wide)   wide_head.accumulate_swa();
        if (has_pyr)    pyr_head.accumulate_swa();
        if (joint_swa_count == 0) {
            for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] = static_cast<int64_t>(joint_bias[y]) << 4;
        } else {
            for (int y = 0; y < cfg.num_classes; ++y) {
                joint_bias_acc[y] += (((static_cast<int64_t>(joint_bias[y]) << 4) - joint_bias_acc[y]) >> 3);
            }
        }
        ++joint_swa_count;
    }

    void prepare_swa_weights() {
        if (has_hires)  hires_head.prepare_swa_weights();
        if (has_hires2) hires2_head.prepare_swa_weights();
        if (has_mid)    mid_head.prepare_swa_weights();
        if (has_coarse) coarse_head.prepare_swa_weights();
        if (has_wide)   wide_head.prepare_swa_weights();
        if (has_pyr)    pyr_head.prepare_swa_weights();
    }

    void reset_swa() {
        if (has_hires)  hires_head.reset_swa();
        if (has_hires2) hires2_head.reset_swa();
        if (has_mid)    mid_head.reset_swa();
        if (has_coarse) coarse_head.reset_swa();
        if (has_wide)   wide_head.reset_swa();
        if (has_pyr)    pyr_head.reset_swa();
        std::fill(joint_bias_acc.begin(), joint_bias_acc.end(), 0);
        joint_swa_count = 0;
    }

    void decay_weights(int div) {
        if (has_hires)  hires_head.decay_weights(div);
        if (has_hires2) hires2_head.decay_weights(div);
        if (has_mid)    mid_head.decay_weights(div);
        if (has_coarse) coarse_head.decay_weights(div);
        if (has_wide)   wide_head.decay_weights(div);
        if (has_pyr)    pyr_head.decay_weights(div);
    }

    void set_drop(uint32_t d_num, uint32_t d_den) {
        cfg.drop_num = d_num; cfg.drop_den = d_den;
        if (has_hires)  { hires_head.drop_num = d_num;  hires_head.drop_den = d_den; }
        if (has_hires2) { hires2_head.drop_num = d_num; hires2_head.drop_den = d_den; }
        if (has_mid)    { mid_head.drop_num = d_num;    mid_head.drop_den = d_den; }
        if (has_coarse) { coarse_head.drop_num = d_num; coarse_head.drop_den = d_den; }
        if (has_wide)   { wide_head.drop_num = d_num;   wide_head.drop_den = d_den; }
        if (has_pyr)    { pyr_head.drop_num = d_num;    pyr_head.drop_den = d_den; }
    }

    int recycle_dead_clauses(FastRNG& rng, int min_l1 = 4) {
        int tot = 0;
        if (has_hires)  tot += hires_head.recycle_dead_clauses(rng, min_l1);
        if (has_hires2) tot += hires2_head.recycle_dead_clauses(rng, min_l1);
        if (has_mid)    tot += mid_head.recycle_dead_clauses(rng, min_l1);
        if (has_coarse) tot += coarse_head.recycle_dead_clauses(rng, min_l1);
        if (has_wide)   tot += wide_head.recycle_dead_clauses(rng, min_l1);
        return tot;
    }

    struct Workspace {
        VisionScratch vsc;
        TernaryMap m0, m1, m2, m4;
        ChannelPlane p1, p2, p4;
        ConvPatchHeadTM::ForwardCache hires_c, hires2_c, mid_c, coarse_c, wide_c;
        FlatPyrHeadTM::ForwardCache pyr_c;
        std::vector<int> scores;
    };

    inline int combined_score(const Workspace& ws, int y, bool use_swa) const {
        int s = (use_swa && joint_swa_count > 0)
              ? static_cast<int>((joint_bias_acc[y] + 8) >> 4)
              : joint_bias[y];
        if (has_hires)  s += ws.hires_c.class_scores[y];
        if (has_hires2) s += ws.hires2_c.class_scores[y];
        if (has_mid)    s += ws.mid_c.class_scores[y];
        if (has_coarse) s += ws.coarse_c.class_scores[y];
        if (has_wide)   s += ws.wide_c.class_scores[y];
        if (has_pyr)    s += ws.pyr_c.class_scores[y] * 3; // Balance 1-bin holistic head against 12-bin conv heads!
        return s;
    }

    int forward(const Image& img, Workspace& ws, uint64_t sample_seed = 0,
                bool use_swa = false, int cutout_box = 0, uint64_t cutout_seed = 0) const {
        if (extra_down) {
            encode_vision_dispatch(img, ws.m0, ws.vsc, cfg.view_mode);
            if (cutout_box > 0 && cutout_seed != 0) {
                FastRNG crng(cutout_seed);
                if (crng.next_u32() & 1U) apply_kleene_cutout(ws.m0, crng, cutout_box);
            }
            ternary_pool_2x2(ws.m0, ws.m1, 1);
        } else {
            encode_vision_dispatch(img, ws.m1, ws.vsc, cfg.view_mode);
            if (cutout_box > 0 && cutout_seed != 0) {
                FastRNG crng(cutout_seed);
                if (crng.next_u32() & 1U) apply_kleene_cutout(ws.m1, crng, cutout_box);
            }
        }
        const bool is_tr = (sample_seed != 0);
        if (has_hires || has_hires2) {
            ws.p1.build_stride2(ws.m1);
            if (has_hires)  hires_head.forward(ws.m1, ws.p1, ws.hires_c, is_tr ? (sample_seed ^ 0x11111111ULL) : 0ULL, use_swa);
            if (has_hires2) hires2_head.forward(ws.m1, ws.p1, ws.hires2_c, is_tr ? (sample_seed ^ 0x66666666ULL) : 0ULL, use_swa);
        }

        if (has_mid || has_coarse || has_wide || has_pyr) {
            ternary_pool_2x2(ws.m1, ws.m2, 1);
            if (has_mid || has_coarse) {
                ws.p2.build_stride1(ws.m2);
                if (has_mid)    mid_head.forward(ws.m2, ws.p2, ws.mid_c, is_tr ? (sample_seed ^ 0x22222222ULL) : 0ULL, use_swa);
                if (has_coarse) coarse_head.forward(ws.m2, ws.p2, ws.coarse_c, is_tr ? (sample_seed ^ 0x33333333ULL) : 0ULL, use_swa);
            }
        }
        if (has_wide || has_pyr) {
            ternary_pool_2x2(ws.m2, ws.m4, 1);
            if (has_wide) {
                ws.p4.build_stride1(ws.m4);
                wide_head.forward(ws.m4, ws.p4, ws.wide_c, is_tr ? (sample_seed ^ 0x44444444ULL) : 0ULL, use_swa);
            }
            if (has_pyr) pyr_head.forward(ws.m4, ws.pyr_c, is_tr ? (sample_seed ^ 0x55555555ULL) : 0ULL, use_swa);
        }

        ws.scores.resize(cfg.num_classes);
        int best_y = 0;
        for (int y = 0; y < cfg.num_classes; ++y) {
            ws.scores[y] = combined_score(ws, y, use_swa);
            if (ws.scores[y] > ws.scores[best_y]) best_y = y;
        }
        return best_y;
    }

    // Pure-integer TTA that cleanly respects flip-invariance (flip=false for MNIST/K-MNIST!)
    int forward_tta(const Image& img, Workspace& ws, bool use_swa, int tta_views,
                    bool allow_flip, bool zero_border, std::vector<int32_t>* scores_out = nullptr) const {
        std::vector<int> tot(cfg.num_classes, 0);
        auto add_v = [&](const Image& v, int w) {
            forward(v, ws, 0, use_swa);
            for (int y = 0; y < cfg.num_classes; ++y) tot[y] += w * ws.scores[y];
        };

        int base_w = (tta_views >= 5) ? 2 : 1;
        add_v(img, base_w);

        if (tta_views >= 2 && allow_flip) {
            Image fl = flip_horizontal(img);
            add_v(fl, base_w);
            if (tta_views >= 6) {
                add_v(shift_image(img, -2, 0), 1);
                add_v(shift_image(img, +2, 0), 1);
                add_v(shift_image(fl, -2, 0), 1);
                add_v(shift_image(fl, +2, 0), 1);
            }
            if (tta_views >= 10) {
                add_v(shift_image(img, 0, -2), 1);
                add_v(shift_image(img, 0, +2), 1);
                add_v(shift_image(fl, 0, -2), 1);
                add_v(shift_image(fl, 0, +2), 1);
            }
            if (tta_views >= 14) {
                // Mix +/-1px Nyquist phase shifts + scale + +/-5 deg rotations!
                add_v(shift_image(img, +1, +1), 1);
                add_v(shift_image(fl,  +1, +1), 1);
                add_v(affine_image_int(img, -5, 1060, 0, 0, 0, zero_border), 1);
                add_v(affine_image_int(img, +5, 1060, 0, 0, 0, zero_border), 1);
            }
        } else if (tta_views >= 5) {
            // Non-flip TTA for digits/kanji (pure shifts + slight +/-5 deg rotations!)
            add_v(shift_image(img, -1, 0), 1);
            add_v(shift_image(img, +1, 0), 1);
            add_v(shift_image(img, 0, -1), 1);
            add_v(shift_image(img, 0, +1), 1);
            if (tta_views >= 9) {
                add_v(affine_image_int(img, -5, 1024, 0, 0, 0, zero_border), 1);
                add_v(affine_image_int(img, +5, 1024, 0, 0, 0, zero_border), 1);
                add_v(affine_image_int(img,  0, 1080, 0, 0, 0, zero_border), 1);
                add_v(affine_image_int(img,  0,  968, 0, 0, 0, zero_border), 1);
            }
        }

        int best_y = 0;
        for (int y = 0; y < cfg.num_classes; ++y) {
            if (tot[y] > tot[best_y]) best_y = y;
        }
        if (scores_out) {
            scores_out->resize(cfg.num_classes);
            for (int y = 0; y < cfg.num_classes; ++y) (*scores_out)[y] = tot[y];
        }
        return best_y;
    }

    // Batch-level 6-head parallel backward: 1 OpenMP fork per batch of bN images (32x fewer barriers!)
    void backward_batch_and_update(const Image* imgs, const Workspace* ws_arr, int bN, FastRNG& rng) {
        const int jm = std::max(256, cfg.T_margin * 4);
        const int b_lim = cfg.T_margin * 32;
        for (int b = 0; b < bN; ++b) {
            int tl = imgs[b].label;
            int jt_true = ws_arr[b].scores[tl];
            int hardest_w = (tl + 1) % cfg.num_classes;
            int hardest_s = -2000000000;
            for (int y = 0; y < cfg.num_classes; ++y) {
                if (y != tl && ws_arr[b].scores[y] > hardest_s) {
                    hardest_s = ws_arr[b].scores[y]; hardest_w = y;
                }
            }
            if (hardest_s >= jt_true - jm) {
                int step = (hardest_s >= jt_true) ? 64 : 32;
                joint_bias[tl]        = std::clamp(joint_bias[tl] + step, -b_lim, b_lim);
                joint_bias[hardest_w] = std::clamp(joint_bias[hardest_w] - step, -b_lim, b_lim);
            }
        }
        uint64_t h_seeds[6];
        for (int h = 0; h < 6; ++h) h_seeds[h] = rng.next_u64();

        #pragma omp parallel for schedule(dynamic, 1) num_threads(6)
        for (int h = 0; h < 6; ++h) {
            FastRNG hrng(h_seeds[h]);
            for (int b = 0; b < bN; ++b) {
                int tl = imgs[b].label;
                if (h == 0 && has_hires)       hires_head.backward_and_update(tl, ws_arr[b].hires_c, hrng);
                else if (h == 1 && has_hires2) hires2_head.backward_and_update(tl, ws_arr[b].hires2_c, hrng);
                else if (h == 2 && has_mid)    mid_head.backward_and_update(tl, ws_arr[b].mid_c, hrng);
                else if (h == 3 && has_coarse) coarse_head.backward_and_update(tl, ws_arr[b].coarse_c, hrng);
                else if (h == 4 && has_wide)   wide_head.backward_and_update(tl, ws_arr[b].wide_c, hrng);
                else if (h == 5 && has_pyr)    pyr_head.backward_and_update(tl, ws_arr[b].pyr_c, hrng);
            }
        }
    }

    void backward_batch_joint_refine(const Image* imgs, const Workspace* ws_arr, int bN, FastRNG& rng,
                                     int jt_margin, uint32_t p_num, uint32_t p_den, int w_max_lim) {
        std::vector<int> hw(bN, -1);
        std::vector<uint32_t> eff_dens(bN, p_den);
        const int blim = std::max(cfg.T_margin * 64, jt_margin * 8);
        const int bstep_hi = std::max(64, jt_margin / 64);
        const int bstep_lo = std::max(32, jt_margin / 128);
        for (int b = 0; b < bN; ++b) {
            int tl = imgs[b].label;
            int jt_true = ws_arr[b].scores[tl];
            int hardest_w = (tl + 1) % cfg.num_classes;
            int hardest_s = -2000000000;
            for (int y = 0; y < cfg.num_classes; ++y) {
                if (y != tl && ws_arr[b].scores[y] > hardest_s) {
                    hardest_s = ws_arr[b].scores[y]; hardest_w = y;
                }
            }
            if (hardest_s < jt_true - jt_margin) continue;
            hw[b] = hardest_w;
            eff_dens[b] = (hardest_s >= jt_true) ? p_den : (p_den * 2);
            int bstep = (hardest_s >= jt_true) ? bstep_hi : bstep_lo;
            joint_bias[tl]        = std::clamp(joint_bias[tl] + bstep, -blim, blim);
            joint_bias[hardest_w] = std::clamp(joint_bias[hardest_w] - bstep, -blim, blim);
        }
        uint64_t h_seeds[6];
        for (int h = 0; h < 6; ++h) h_seeds[h] = rng.next_u64();

        #pragma omp parallel for schedule(dynamic, 1) num_threads(6)
        for (int h = 0; h < 6; ++h) {
            FastRNG hrng(h_seeds[h]);
            for (int b = 0; b < bN; ++b) {
                if (hw[b] < 0) continue;
                int tl = imgs[b].label;
                if (h == 0 && has_hires)       hires_head.update_joint_weights(tl, hw[b], ws_arr[b].hires_c, p_num, eff_dens[b], w_max_lim, hrng);
                else if (h == 1 && has_hires2) hires2_head.update_joint_weights(tl, hw[b], ws_arr[b].hires2_c, p_num, eff_dens[b], w_max_lim, hrng);
                else if (h == 2 && has_mid)    mid_head.update_joint_weights(tl, hw[b], ws_arr[b].mid_c, p_num, eff_dens[b], w_max_lim, hrng);
                else if (h == 3 && has_coarse) coarse_head.update_joint_weights(tl, hw[b], ws_arr[b].coarse_c, p_num, eff_dens[b], w_max_lim, hrng);
                else if (h == 4 && has_wide)   wide_head.update_joint_weights(tl, hw[b], ws_arr[b].wide_c, p_num, eff_dens[b], w_max_lim, hrng);
                else if (h == 5 && has_pyr)    pyr_head.update_joint_weights(tl, hw[b], ws_arr[b].pyr_c, p_num, eff_dens[b], w_max_lim, hrng);
            }
        }
    }

    // Single-sample convenience wrapper (used by unit tests)
    void backward_and_update(int true_label, const Workspace& ws, FastRNG& rng) {
        Image dummy; dummy.label = true_label;
        backward_batch_and_update(&dummy, &ws, 1, rng);
    }

    int total_clauses() const {
        return (has_hires ? hires_head.K : 0) + (has_hires2 ? hires2_head.K : 0)
             + (has_mid ? mid_head.K : 0) + (has_coarse ? coarse_head.K : 0)
             + (has_wide ? wide_head.K : 0) + (has_pyr ? pyr_head.K : 0);
    }

    size_t train_state_bytes() const {
        return (has_hires ? hires_head.bank.train_state_bytes() : 0)
             + (has_hires2 ? hires2_head.bank.train_state_bytes() : 0)
             + (has_mid ? mid_head.bank.train_state_bytes() : 0)
             + (has_coarse ? coarse_head.bank.train_state_bytes() : 0)
             + (has_wide ? wide_head.bank.train_state_bytes() : 0)
             + (has_pyr ? pyr_head.bank.train_state_bytes() : 0);
    }

    size_t compact_inference_bytes() const {
        return (has_hires ? hires_head.compact_inference_bytes() : 0)
             + (has_hires2 ? hires2_head.compact_inference_bytes() : 0)
             + (has_mid ? mid_head.compact_inference_bytes() : 0)
             + (has_coarse ? coarse_head.compact_inference_bytes() : 0)
             + (has_wide ? wide_head.compact_inference_bytes() : 0)
             + (has_pyr ? pyr_head.compact_inference_bytes() : 0);
    }

    void save_checkpoint(const std::string& path) const {
        std::ofstream os(path, std::ios::binary);
        if (!os) throw std::runtime_error("Cannot open checkpoint for writing: " + path);
        if (has_hires)  hires_head.save_bin(os);
        if (has_hires2) hires2_head.save_bin(os);
        if (has_mid)    mid_head.save_bin(os);
        if (has_coarse) coarse_head.save_bin(os);
        if (has_wide)   wide_head.save_bin(os);
        if (has_pyr)    pyr_head.save_bin(os);
        os.write(reinterpret_cast<const char*>(joint_bias.data()), joint_bias.size() * sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(joint_bias_acc.data()), joint_bias_acc.size() * sizeof(int64_t));
        os.write(reinterpret_cast<const char*>(&joint_swa_count), sizeof(int));
    }

    void load_checkpoint(const std::string& path) {
        std::ifstream is(path, std::ios::binary);
        if (!is) throw std::runtime_error("Cannot open checkpoint for reading: " + path);
        if (has_hires)  hires_head.load_bin(is);
        if (has_hires2) hires2_head.load_bin(is);
        if (has_mid)    mid_head.load_bin(is);
        if (has_coarse) coarse_head.load_bin(is);
        if (has_wide)   wide_head.load_bin(is);
        if (has_pyr)    pyr_head.load_bin(is);
        is.read(reinterpret_cast<char*>(joint_bias.data()), joint_bias.size() * sizeof(int32_t));
        is.read(reinterpret_cast<char*>(joint_bias_acc.data()), joint_bias_acc.size() * sizeof(int64_t));
        is.read(reinterpret_cast<char*>(&joint_swa_count), sizeof(int));
    }
};

} // namespace utm
