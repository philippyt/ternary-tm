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
    int coarse_clauses = 5000; // 3x3 s1 d2 or 5x5 s1 on H/2 x W/2
    int wide_clauses   = 3000; // 3x3 s1 d2 or 5x5 s1 on H/4 x W/4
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
    int view_mode = 0; // 0 = HOG + Color Opponents; 1 = Steerable/Chroma HOG + Hue Wheel; 2 = Dual-View (60/40 V0+V1)
    bool dense_k5 = false; // If true, coarse & wide use dense 5x5 patches (zero extra stripped bytes!)
    int bit_max_mis = -1;  // -1 = int8 graded Kleene; 0..3 = Bit-Parallel 256-patch/YMM bounded-mismatch Kleene!
    bool binary_inputs = false; // Ablation: collapse all Kleene-0 unknowns to -1 (0.0% unknowns!)
    bool binary_2bit = false;   // Ablation 2b: lossless 2-bit binary expansion {is_pos, is_neg} in {-1,+1} (0.0% unknowns, 100% ternary info!)
    bool classic_2ta = false;   // Ablation: classic 2 independent TAs per feature {x, ~x}
    uint64_t seed = 42;
};

// One multi-scale 6-head convolutional branch bound to a specific ternary L0 view (0 or 1).
struct ViewBranch {
    int view_id = 0;
    int T_branch = 3600;

    ConvPatchHeadTM hires_head;
    ConvPatchHeadTM hires2_head;
    ConvPatchHeadTM mid_head;
    ConvPatchHeadTM coarse_head;
    ConvPatchHeadTM wide_head;
    FlatPyrHeadTM   pyr_head;

    bool has_hires = false, has_hires2 = false, has_mid = false;
    bool has_coarse = false, has_wide = false, has_pyr = false;

    struct Workspace {
        TernaryMap m0, m1, m2, m4;
        TernaryMap b1, b2, b4; // Used only in binary_2bit lossless expansion ablation (Rung 2b)
        ChannelPlane p1, p2, p4;
        BitChannelPlane bp1, bp2, bp4;
        ConvPatchHeadTM::ForwardCache hires_c, hires2_c, mid_c, coarse_c, wide_c;
        FlatPyrHeadTM::ForwardCache pyr_c;
    };

    void init(int vid, const VisionConfig& cfg, int l0_C, bool extra_down,
              int k_hires, int k_hires2, int k_mid, int k_coarse, int k_wide, int k_pyr,
              int t_branch, FastRNG& rng) {
        view_id = vid;
        T_branch = t_branch;

        const int h1 = extra_down ? std::max(1, cfg.H / 2) : cfg.H;
        const int w1 = extra_down ? std::max(1, cfg.W / 2) : cfg.W;
        const int h2 = std::max(1, h1 / 2), w2 = std::max(1, w1 / 2);
        const int h4 = std::max(1, h2 / 2), w4 = std::max(1, w2 / 2);

        has_hires  = (k_hires > 0);
        has_hires2 = (k_hires2 > 0 && h1 >= 5 && w1 >= 5);
        has_mid    = (k_mid > 0);
        has_coarse = (k_coarse > 0);
        has_wide   = (k_wide > 0 && h4 >= 5 && w4 >= 5);
        has_pyr    = (k_pyr > 0);

        if (has_hires) {
            hires_head.init(cfg.num_classes, k_hires, h1, w1, l0_C, 3, 2, rng,
                            T_branch, 128, cfg.spec_den, cfg.max_inc, 1, 2,
                            cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                            cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 1, cfg.binary_inputs);
            if (cfg.classic_2ta) hires_head.bank.enable_classic_2ta(rng);
        }
        if (has_hires2) {
            hires2_head.init(cfg.num_classes, k_hires2, h1, w1, l0_C, 3, 2, rng,
                             T_branch, 128, cfg.spec_den, cfg.max_inc, 1, 2,
                             cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                             cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 2, cfg.binary_inputs);
            if (cfg.classic_2ta) hires2_head.bank.enable_classic_2ta(rng);
        }
        if (has_mid) {
            mid_head.init(cfg.num_classes, k_mid, h2, w2, l0_C, 3, 1, rng,
                          T_branch, 128, cfg.spec_den, cfg.max_inc, 1, 2,
                          cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                          cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 1, cfg.binary_inputs);
            if (cfg.classic_2ta) mid_head.bank.enable_classic_2ta(rng);
        }
        if (has_coarse) {
            int ck = cfg.dense_k5 ? 5 : 3;
            int cd = cfg.dense_k5 ? 1 : 2;
            coarse_head.init(cfg.num_classes, k_coarse, h2, w2, l0_C, ck, 1, rng,
                             T_branch, 128, cfg.spec_den, cfg.max_inc, 1, 2,
                             cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                             cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, cd, cfg.binary_inputs);
            if (cfg.classic_2ta) coarse_head.bank.enable_classic_2ta(rng);
        }
        if (has_wide) {
            int wk = cfg.dense_k5 ? 5 : 3;
            int wd = cfg.dense_k5 ? 1 : 2;
            wide_head.init(cfg.num_classes, k_wide, h4, w4, l0_C, wk, 1, rng,
                           T_branch, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5,
                           cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                           cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, wd, cfg.binary_inputs);
            if (cfg.classic_2ta) wide_head.bank.enable_classic_2ta(rng);
        }
        if (has_pyr) {
            pyr_head.init(cfg.num_classes, k_pyr, h4, w4, l0_C, rng,
                          std::max(300, T_branch / 3), 128, cfg.spec_den, 128, 1, 4, 16,
                          cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing);
            if (cfg.classic_2ta) pyr_head.bank.enable_classic_2ta(rng);
        }
    }

    static inline void binarize_map(TernaryMap& m) {
        for (int8_t& v : m.data) if (v == 0) v = -1;
    }

    // Lossless half-major 2-bit binary expansion: preserves 100% of {-1, 0, +1} info as {is_pos, is_neg} in {-1, +1}
    static inline void expand_2bit_halfmajor(const TernaryMap& src, TernaryMap& dst) {
        const int H = src.H, W = src.W, C = src.C, Ch = C / 2;
        dst.resize(H, W, C * 2);
        const int np = H * W;
        const int8_t* sp = src.data.data();
        int8_t* dp = dst.data.data();
        for (int p = 0; p < np; ++p) {
            const int8_t* s = sp + static_cast<size_t>(p) * C;
            int8_t* d0 = dp + static_cast<size_t>(p) * (C * 2);
            int8_t* d1 = d0 + C;
            for (int c = 0; c < Ch; ++c) {
                int8_t v0 = s[c];
                d0[c << 1]       = (v0 > 0) ? int8_t{1} : int8_t{-1};
                d0[(c << 1) | 1] = (v0 < 0) ? int8_t{1} : int8_t{-1};
                int8_t v1 = s[Ch + c];
                d1[c << 1]       = (v1 > 0) ? int8_t{1} : int8_t{-1};
                d1[(c << 1) | 1] = (v1 < 0) ? int8_t{1} : int8_t{-1};
            }
        }
    }

    void forward(const Image& img, VisionScratch& vsc, Workspace& bws, bool extra_down,
                 uint64_t sample_seed, bool use_swa, int cutout_box, uint64_t cutout_seed,
                 int bit_max_mis = -1, bool reuse_v0_base = false, bool binary_inputs = false,
                 bool binary_2bit = false) const {
        if (extra_down) {
            encode_vision_dispatch(img, bws.m0, vsc, view_id, reuse_v0_base);
            if (cutout_box > 0 && cutout_seed != 0) {
                FastRNG crng(cutout_seed);
                if (crng.next_u32() & 1U) apply_kleene_cutout(bws.m0, crng, cutout_box);
            }
            ternary_pool_2x2(bws.m0, bws.m1, 1);
        } else {
            encode_vision_dispatch(img, bws.m1, vsc, view_id, reuse_v0_base);
            if (cutout_box > 0 && cutout_seed != 0) {
                FastRNG crng(cutout_seed);
                if (crng.next_u32() & 1U) apply_kleene_cutout(bws.m1, crng, cutout_box);
            }
        }
        if (binary_inputs && !binary_2bit) binarize_map(bws.m1);
        const bool is_tr = (sample_seed != 0);
        const uint64_t vmix = (view_id == 0) ? 0ULL : 0x9E3779B97F4A7C15ULL;
        const bool bin_pyr = binary_inputs || binary_2bit;
        if (bit_max_mis >= 0) {
            if (has_hires || has_hires2) {
                if (binary_2bit) expand_2bit_halfmajor(bws.m1, bws.b1);
                const TernaryMap& tm1 = binary_2bit ? bws.b1 : bws.m1;
                bws.bp1.build_stride2(tm1);
                if (has_hires)  hires_head.forward_bit(tm1, bws.bp1, bws.hires_c,  bit_max_mis, is_tr ? (sample_seed ^ 0x11111111ULL ^ vmix) : 0ULL, use_swa);
                if (has_hires2) hires2_head.forward_bit(tm1, bws.bp1, bws.hires2_c, bit_max_mis, is_tr ? (sample_seed ^ 0x66666666ULL ^ vmix) : 0ULL, use_swa);
            }
            if (has_mid || has_coarse || has_wide || has_pyr) {
                ternary_pool_2x2(bws.m1, bws.m2, 1);
                if (binary_inputs && !binary_2bit) binarize_map(bws.m2);
                if (has_mid || has_coarse) {
                    if (binary_2bit) expand_2bit_halfmajor(bws.m2, bws.b2);
                    const TernaryMap& tm2 = binary_2bit ? bws.b2 : bws.m2;
                    bws.bp2.build_stride1(tm2);
                    if (has_mid)    mid_head.forward_bit(tm2, bws.bp2, bws.mid_c,    bit_max_mis, is_tr ? (sample_seed ^ 0x22222222ULL ^ vmix) : 0ULL, use_swa);
                    if (has_coarse) coarse_head.forward_bit(tm2, bws.bp2, bws.coarse_c, bit_max_mis, is_tr ? (sample_seed ^ 0x33333333ULL ^ vmix) : 0ULL, use_swa);
                }
            }
            if (has_wide || has_pyr) {
                ternary_pool_2x2(bws.m2, bws.m4, 1);
                if (binary_inputs && !binary_2bit) binarize_map(bws.m4);
                if (binary_2bit) expand_2bit_halfmajor(bws.m4, bws.b4);
                const TernaryMap& tm4 = binary_2bit ? bws.b4 : bws.m4;
                if (has_wide) {
                    bws.bp4.build_stride1(tm4);
                    wide_head.forward_bit(tm4, bws.bp4, bws.wide_c, bit_max_mis, is_tr ? (sample_seed ^ 0x44444444ULL ^ vmix) : 0ULL, use_swa);
                }
                if (has_pyr) pyr_head.forward(tm4, bws.pyr_c, is_tr ? (sample_seed ^ 0x55555555ULL ^ vmix) : 0ULL, use_swa, bin_pyr, bit_max_mis == 0);
            }
            return;
        }
        if (has_hires || has_hires2) {
            if (binary_2bit) expand_2bit_halfmajor(bws.m1, bws.b1);
            const TernaryMap& tm1 = binary_2bit ? bws.b1 : bws.m1;
            const bool csa_h1 = has_hires  && (hires_head.G_grid <= 256 && hires_head.n_blk >= 3 && hires_head.bank.max_included <= 80);
            const bool csa_h2 = has_hires2 && (hires2_head.G_grid <= 256 && hires2_head.n_blk >= 3 && hires2_head.bank.max_included <= 80);
            if (csa_h1 || csa_h2) bws.bp1.build_stride2(tm1);
            if ((has_hires && !csa_h1) || (has_hires2 && !csa_h2)) bws.p1.build_stride2(tm1);
            if (has_hires) {
                if (csa_h1) hires_head.forward_csa(tm1, bws.bp1, bws.hires_c, is_tr ? (sample_seed ^ 0x11111111ULL ^ vmix) : 0ULL, use_swa);
                else        hires_head.forward(tm1, bws.p1, bws.hires_c, is_tr ? (sample_seed ^ 0x11111111ULL ^ vmix) : 0ULL, use_swa);
            }
            if (has_hires2) {
                if (csa_h2) hires2_head.forward_csa(tm1, bws.bp1, bws.hires2_c, is_tr ? (sample_seed ^ 0x66666666ULL ^ vmix) : 0ULL, use_swa);
                else        hires2_head.forward(tm1, bws.p1, bws.hires2_c, is_tr ? (sample_seed ^ 0x66666666ULL ^ vmix) : 0ULL, use_swa);
            }
        }
        if (has_mid || has_coarse || has_wide || has_pyr) {
            ternary_pool_2x2(bws.m1, bws.m2, 1);
            if (binary_inputs && !binary_2bit) binarize_map(bws.m2);
            if (has_mid || has_coarse) {
                if (binary_2bit) expand_2bit_halfmajor(bws.m2, bws.b2);
                const TernaryMap& tm2 = binary_2bit ? bws.b2 : bws.m2;
                const bool csa_m = has_mid    && (mid_head.G_grid <= 256 && mid_head.n_blk >= 3 && mid_head.bank.max_included <= 80);
                const bool csa_c = has_coarse && (coarse_head.G_grid <= 256 && coarse_head.n_blk >= 3 && coarse_head.bank.max_included <= 80);
                if (csa_m || csa_c) bws.bp2.build_stride1(tm2);
                if ((has_mid && !csa_m) || (has_coarse && !csa_c)) bws.p2.build_stride1(tm2);
                if (has_mid) {
                    if (csa_m) mid_head.forward_csa(tm2, bws.bp2, bws.mid_c, is_tr ? (sample_seed ^ 0x22222222ULL ^ vmix) : 0ULL, use_swa);
                    else       mid_head.forward(tm2, bws.p2, bws.mid_c, is_tr ? (sample_seed ^ 0x22222222ULL ^ vmix) : 0ULL, use_swa);
                }
                if (has_coarse) {
                    if (csa_c) coarse_head.forward_csa(tm2, bws.bp2, bws.coarse_c, is_tr ? (sample_seed ^ 0x33333333ULL ^ vmix) : 0ULL, use_swa);
                    else       coarse_head.forward(tm2, bws.p2, bws.coarse_c, is_tr ? (sample_seed ^ 0x33333333ULL ^ vmix) : 0ULL, use_swa);
                }
            }
        }
        if (has_wide || has_pyr) {
            ternary_pool_2x2(bws.m2, bws.m4, 1);
            if (binary_inputs && !binary_2bit) binarize_map(bws.m4);
            if (binary_2bit) expand_2bit_halfmajor(bws.m4, bws.b4);
            const TernaryMap& tm4 = binary_2bit ? bws.b4 : bws.m4;
            if (has_wide) {
                bws.p4.build_stride1(tm4);
                wide_head.forward(tm4, bws.p4, bws.wide_c, is_tr ? (sample_seed ^ 0x44444444ULL ^ vmix) : 0ULL, use_swa);
            }
            if (has_pyr) pyr_head.forward(tm4, bws.pyr_c, is_tr ? (sample_seed ^ 0x55555555ULL ^ vmix) : 0ULL, use_swa, bin_pyr, false);
        }
    }

    inline int branch_score(const Workspace& bws, int y) const {
        int s = 0;
        if (has_hires)  s += bws.hires_c.class_scores[y];
        if (has_hires2) s += bws.hires2_c.class_scores[y];
        if (has_mid)    s += bws.mid_c.class_scores[y];
        if (has_coarse) s += bws.coarse_c.class_scores[y];
        if (has_wide)   s += bws.wide_c.class_scores[y];
        if (has_pyr)    s += bws.pyr_c.class_scores[y] * 3;
        return s;
    }

    void backward_head(int h, int tl, const Workspace& bws, FastRNG& hrng,
                       const int* comb_scores = nullptr, int T_comb = 0, int comb_pct = 0,
                       std::vector<int8_t>* tmp_p = nullptr) {
        if (h == 0 && has_hires)       hires_head.backward_and_update(tl, bws.hires_c, hrng, comb_scores, T_comb, comb_pct, tmp_p);
        else if (h == 1 && has_hires2) hires2_head.backward_and_update(tl, bws.hires2_c, hrng, comb_scores, T_comb, comb_pct, tmp_p);
        else if (h == 2 && has_mid)    mid_head.backward_and_update(tl, bws.mid_c, hrng, comb_scores, T_comb, comb_pct, tmp_p);
        else if (h == 3 && has_coarse) coarse_head.backward_and_update(tl, bws.coarse_c, hrng, comb_scores, T_comb, comb_pct, tmp_p);
        else if (h == 4 && has_wide)   wide_head.backward_and_update(tl, bws.wide_c, hrng, comb_scores, T_comb, comb_pct, tmp_p);
        else if (h == 5 && has_pyr)    pyr_head.backward_and_update(tl, bws.pyr_c, hrng, comb_scores, T_comb, comb_pct);
    }

    void joint_refine_head(int h, int tl, int hw, const Workspace& bws,
                           uint32_t p_num, uint32_t p_den, int w_max_lim, FastRNG& hrng) {
        if (h == 0 && has_hires)       hires_head.update_joint_weights(tl, hw, bws.hires_c, p_num, p_den, w_max_lim, hrng);
        else if (h == 1 && has_hires2) hires2_head.update_joint_weights(tl, hw, bws.hires2_c, p_num, p_den, w_max_lim, hrng);
        else if (h == 2 && has_mid)    mid_head.update_joint_weights(tl, hw, bws.mid_c, p_num, p_den, w_max_lim, hrng);
        else if (h == 3 && has_coarse) coarse_head.update_joint_weights(tl, hw, bws.coarse_c, p_num, p_den, w_max_lim, hrng);
        else if (h == 4 && has_wide)   wide_head.update_joint_weights(tl, hw, bws.wide_c, p_num, p_den, w_max_lim, hrng);
        else if (h == 5 && has_pyr)    pyr_head.update_joint_weights(tl, hw, bws.pyr_c, p_num, p_den, w_max_lim, hrng);
    }

    void tm_refine_head(int h, int y, bool is_pos, const Workspace& bws,
                        uint32_t p_num, uint32_t p_den, int w_max_lim, FastRNG& hrng) {
        if (h == 0 && has_hires)       hires_head.update_tm_weights(y, is_pos, bws.hires_c, p_num, p_den, w_max_lim, hrng);
        else if (h == 1 && has_hires2) hires2_head.update_tm_weights(y, is_pos, bws.hires2_c, p_num, p_den, w_max_lim, hrng);
        else if (h == 2 && has_mid)    mid_head.update_tm_weights(y, is_pos, bws.mid_c, p_num, p_den, w_max_lim, hrng);
        else if (h == 3 && has_coarse) coarse_head.update_tm_weights(y, is_pos, bws.coarse_c, p_num, p_den, w_max_lim, hrng);
        else if (h == 4 && has_wide)   wide_head.update_tm_weights(y, is_pos, bws.wide_c, p_num, p_den, w_max_lim, hrng);
        else if (h == 5 && has_pyr)    pyr_head.update_tm_weights(y, is_pos, bws.pyr_c, p_num, p_den, w_max_lim, hrng);
    }

    void accumulate_swa() {
        if (has_hires)  hires_head.accumulate_swa();
        if (has_hires2) hires2_head.accumulate_swa();
        if (has_mid)    mid_head.accumulate_swa();
        if (has_coarse) coarse_head.accumulate_swa();
        if (has_wide)   wide_head.accumulate_swa();
        if (has_pyr)    pyr_head.accumulate_swa();
    }

    void prepare_swa_weights() {
        if (has_hires)  hires_head.prepare_swa_weights();
        if (has_hires2) hires2_head.prepare_swa_weights();
        if (has_mid)    mid_head.prepare_swa_weights();
        if (has_coarse) coarse_head.prepare_swa_weights();
        if (has_wide)   wide_head.prepare_swa_weights();
        if (has_pyr)    pyr_head.prepare_swa_weights();
    }

    void reset_swa(bool equal_weight = false) {
        if (has_hires)  hires_head.reset_swa(equal_weight);
        if (has_hires2) hires2_head.reset_swa(equal_weight);
        if (has_mid)    mid_head.reset_swa(equal_weight);
        if (has_coarse) coarse_head.reset_swa(equal_weight);
        if (has_wide)   wide_head.reset_swa(equal_weight);
        if (has_pyr)    pyr_head.reset_swa(equal_weight);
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
        if (has_hires)  { hires_head.drop_num = d_num;  hires_head.drop_den = d_den; }
        if (has_hires2) { hires2_head.drop_num = d_num; hires2_head.drop_den = d_den; }
        if (has_mid)    { mid_head.drop_num = d_num;    mid_head.drop_den = d_den; }
        if (has_coarse) { coarse_head.drop_num = d_num; coarse_head.drop_den = d_den; }
        if (has_wide)   { wide_head.drop_num = d_num;   wide_head.drop_den = d_den; }
        if (has_pyr)    { pyr_head.drop_num = d_num;    pyr_head.drop_den = d_den; }
    }

    int recycle_dead_clauses(FastRNG& rng, int min_l1) {
        int tot = 0;
        if (has_hires)  tot += hires_head.recycle_dead_clauses(rng, min_l1);
        if (has_hires2) tot += hires2_head.recycle_dead_clauses(rng, min_l1);
        if (has_mid)    tot += mid_head.recycle_dead_clauses(rng, min_l1);
        if (has_coarse) tot += coarse_head.recycle_dead_clauses(rng, min_l1);
        if (has_wide)   tot += wide_head.recycle_dead_clauses(rng, min_l1);
        return tot;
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

    void save_bin(std::ostream& os) const {
        if (has_hires)  hires_head.save_bin(os);
        if (has_hires2) hires2_head.save_bin(os);
        if (has_mid)    mid_head.save_bin(os);
        if (has_coarse) coarse_head.save_bin(os);
        if (has_wide)   wide_head.save_bin(os);
        if (has_pyr)    pyr_head.save_bin(os);
    }

    void load_bin(std::istream& is) {
        if (has_hires)  hires_head.load_bin(is);
        if (has_hires2) hires2_head.load_bin(is);
        if (has_mid)    mid_head.load_bin(is);
        if (has_coarse) coarse_head.load_bin(is);
        if (has_wide)   wide_head.load_bin(is);
        if (has_pyr)    pyr_head.load_bin(is);
    }
};

// Unified Multi-Scale Pure-Integer Vision Ternary TM (supports single-view 0/1 and joint dual-view 2).
struct UnifiedVisionTM {
    VisionConfig cfg;
    int l0_C = 64;
    bool extra_down = false; // Automatically pool 64x64 -> 32x32 before multi-scale heads!
    std::vector<ViewBranch> branches;

    std::vector<int32_t> joint_bias;
    std::vector<int64_t> joint_bias_acc;
    int joint_swa_count = 0;
    bool joint_swa_equal_mode = false;

    static int split_clauses_60(int k_tot, int num_classes) {
        if (k_tot <= 0) return 0;
        const int unit = std::max(2, num_classes * 2);
        int k0 = ((k_tot * 60 / 100 + unit / 2) / unit) * unit;
        k0 = std::clamp(k0, unit, std::max(unit, k_tot - unit));
        return k0;
    }

    void init(const VisionConfig& c) {
        cfg = c;
        l0_C = universal_vision_channels(cfg.C) * (cfg.binary_2bit ? 2 : 1);
        FastRNG rng(cfg.seed);
        extra_down = (cfg.H > 40 || cfg.W > 40);

        branches.clear();
        if (cfg.view_mode == 2) {
            // Single unified dual-view model: 60% clauses + T on View 0, 40% clauses + T on View 1
            branches.resize(2);
            const int kh0  = split_clauses_60(cfg.hires_clauses,  cfg.num_classes);
            const int kh20 = split_clauses_60(cfg.hires2_clauses, cfg.num_classes);
            const int km0  = split_clauses_60(cfg.mid_clauses,    cfg.num_classes);
            const int kc0  = split_clauses_60(cfg.coarse_clauses, cfg.num_classes);
            const int kw0  = split_clauses_60(cfg.wide_clauses,   cfg.num_classes);
            const int kp0  = split_clauses_60(cfg.pyr_clauses,    cfg.num_classes);
            const int t0   = std::max(200, (cfg.T_margin * 60 + 50) / 100);
            const int t1   = std::max(200, cfg.T_margin - t0);

            branches[0].init(0, cfg, l0_C, extra_down, kh0, kh20, km0, kc0, kw0, kp0, t0, rng);
            branches[1].init(1, cfg, l0_C, extra_down,
                             cfg.hires_clauses - kh0, cfg.hires2_clauses - kh20,
                             cfg.mid_clauses - km0,   cfg.coarse_clauses - kc0,
                             cfg.wide_clauses - kw0,  cfg.pyr_clauses - kp0, t1, rng);
        } else {
            branches.resize(1);
            branches[0].init(cfg.view_mode, cfg, l0_C, extra_down,
                             cfg.hires_clauses, cfg.hires2_clauses, cfg.mid_clauses,
                             cfg.coarse_clauses, cfg.wide_clauses, cfg.pyr_clauses,
                             cfg.T_margin, rng);
        }

        joint_bias.assign(cfg.num_classes, 0);
        joint_bias_acc.assign(cfg.num_classes, 0);
        joint_swa_count = 0;
    }

    void accumulate_swa() {
        for (auto& br : branches) br.accumulate_swa();
        if (joint_swa_equal_mode) {
            for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] += static_cast<int64_t>(joint_bias[y]);
        } else if (joint_swa_count == 0) {
            for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] = static_cast<int64_t>(joint_bias[y]) << 4;
        } else {
            for (int y = 0; y < cfg.num_classes; ++y) {
                joint_bias_acc[y] += (((static_cast<int64_t>(joint_bias[y]) << 4) - joint_bias_acc[y]) >> 3);
            }
        }
        ++joint_swa_count;
    }

    void prepare_swa_weights() {
        for (auto& br : branches) br.prepare_swa_weights();
    }

    void reset_swa(bool equal_weight = false) {
        for (auto& br : branches) br.reset_swa(equal_weight);
        std::fill(joint_bias_acc.begin(), joint_bias_acc.end(), 0);
        joint_swa_count = 0;
        joint_swa_equal_mode = equal_weight;
    }

    void decay_weights(int div) {
        for (auto& br : branches) br.decay_weights(div);
    }

    void set_drop(uint32_t d_num, uint32_t d_den) {
        cfg.drop_num = d_num; cfg.drop_den = d_den;
        for (auto& br : branches) br.set_drop(d_num, d_den);
    }

    int recycle_dead_clauses(FastRNG& rng, int min_l1 = 4) {
        int tot = 0;
        for (auto& br : branches) tot += br.recycle_dead_clauses(rng, min_l1);
        return tot;
    }

    struct Workspace {
        VisionScratch vsc;
        std::vector<ViewBranch::Workspace> br;
        std::vector<int> scores;
    };

    inline int combined_score(const Workspace& ws, int y, bool use_swa) const {
        int s = (use_swa && joint_swa_count > 0)
              ? (joint_swa_equal_mode ? static_cast<int>(joint_bias_acc[y] / joint_swa_count)
                                      : static_cast<int>((joint_bias_acc[y] + 8) >> 4))
              : joint_bias[y];
        for (size_t b = 0; b < branches.size(); ++b) {
            s += branches[b].branch_score(ws.br[b], y);
        }
        return s;
    }

    int forward(const Image& img, Workspace& ws, uint64_t sample_seed = 0,
                bool use_swa = false, int cutout_box = 0, uint64_t cutout_seed = 0) const {
        if (ws.br.size() != branches.size()) ws.br.resize(branches.size());
        for (size_t b = 0; b < branches.size(); ++b) {
            bool reuse_base = (b > 0 && branches[0].view_id == 0 && branches[b].view_id == 1);
            branches[b].forward(img, ws.vsc, ws.br[b], extra_down, sample_seed, use_swa, cutout_box, cutout_seed, cfg.bit_max_mis, reuse_base, cfg.binary_inputs, cfg.binary_2bit);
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
                add_v(shift_image(img, +1, +1), 1);
                add_v(shift_image(fl,  +1, +1), 1);
                add_v(affine_image_int(img, -5, 1060, 0, 0, 0, zero_border), 1);
                add_v(affine_image_int(img, +5, 1060, 0, 0, 0, zero_border), 1);
            }
        } else if (tta_views >= 5) {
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

    // Batch-level parallel backward across all branches x 6 heads (12 heads on dual-view!)
    void backward_batch_and_update(const Image* imgs, const Workspace* ws_arr, int bN, FastRNG& rng,
                                   int T_comb = 0, int comb_pct = 0) {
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
        const int n_br = static_cast<int>(branches.size());
        const int total_h = n_br * 6;
        std::vector<uint64_t> h_seeds(total_h);
        for (int h = 0; h < total_h; ++h) h_seeds[h] = rng.next_u64();

        // Schedule largest conv heads (0..3) across branches first so dynamic(1) avoids tail stragglers
        std::vector<int> job_order;
        job_order.reserve(total_h);
        for (int h = 0; h < 6; ++h) {
            for (int br_i = 0; br_i < n_br; ++br_i) job_order.push_back(br_i * 6 + h);
        }

        const int nth = std::min(omp_get_max_threads(), total_h);
        #pragma omp parallel num_threads(nth)
        {
            std::vector<int8_t> tmp_p;
            #pragma omp for schedule(dynamic, 1)
            for (int ji = 0; ji < total_h; ++ji) {
                int hi = job_order[ji];
                int br_i = hi / 6;
                int h = hi % 6;
                FastRNG hrng(h_seeds[hi]);
                for (int b = 0; b < bN; ++b) {
                    const int* cs = (comb_pct > 0 && T_comb > 0) ? ws_arr[b].scores.data() : nullptr;
                    branches[br_i].backward_head(h, imgs[b].label, ws_arr[b].br[br_i], hrng, cs, T_comb, comb_pct, &tmp_p);
                }
            }
        }
    }

    // Joint Margin Refinement acting on the SINGLE SHARED VOTE across all branches and heads!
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
        const int total_h = static_cast<int>(branches.size()) * 6;
        std::vector<uint64_t> h_seeds(total_h);
        for (int h = 0; h < total_h; ++h) h_seeds[h] = rng.next_u64();

        const int nth = std::min(omp_get_max_threads(), total_h);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
        for (int hi = 0; hi < total_h; ++hi) {
            int br_i = hi / 6;
            int h = hi % 6;
            FastRNG hrng(h_seeds[hi]);
            for (int b = 0; b < bN; ++b) {
                if (hw[b] < 0) continue;
                branches[br_i].joint_refine_head(h, imgs[b].label, hw[b], ws_arr[b].br[br_i],
                                                 p_num, eff_dens[b], w_max_lim, hrng);
            }
        }
    }

    // Pure Tsetlin-faithful JR: stochastic ±1 weight steps driven by standard clamped feedback p = (T ∓ v)/(2T)
    void backward_batch_tm_refine(const Image* imgs, const Workspace* ws_arr, int bN, FastRNG& rng,
                                  int T_jr, int w_max_lim) {
        const uint32_t p_den = static_cast<uint32_t>(std::max(2, 2 * T_jr));
        std::vector<uint32_t> p_pos(bN, 0), p_neg(bN, 0);
        std::vector<int> neg_cls(bN, 0);
        const int blim = std::max(cfg.T_margin * 64, T_jr * 8);
        for (int b = 0; b < bN; ++b) {
            int tl = imgs[b].label;
            int vp = std::clamp(ws_arr[b].scores[tl], -T_jr, T_jr);
            p_pos[b] = static_cast<uint32_t>(T_jr - vp);

            int hardest_w = (tl + 1) % cfg.num_classes;
            int hardest_s = -2000000000;
            for (int y = 0; y < cfg.num_classes; ++y) {
                if (y != tl && ws_arr[b].scores[y] > hardest_s) {
                    hardest_s = ws_arr[b].scores[y]; hardest_w = y;
                }
            }
            int ny = hardest_w;
            if (static_cast<int>(rng.bounded(100)) >= cfg.neg_hard_pct) {
                int r = static_cast<int>(rng.bounded(static_cast<uint32_t>(cfg.num_classes - 1)));
                ny = (r >= tl) ? (r + 1) : r;
            }
            neg_cls[b] = ny;
            int vn = std::clamp(ws_arr[b].scores[ny], -T_jr, T_jr);
            p_neg[b] = static_cast<uint32_t>(T_jr + vn);

            if (p_pos[b] > 0 && rng.bernoulli(p_pos[b], p_den)) {
                joint_bias[tl] = std::clamp(joint_bias[tl] + 1, -blim, blim);
            }
            if (p_neg[b] > 0 && rng.bernoulli(p_neg[b], p_den)) {
                joint_bias[ny] = std::clamp(joint_bias[ny] - 1, -blim, blim);
            }
        }
        const int total_h = static_cast<int>(branches.size()) * 6;
        std::vector<uint64_t> h_seeds(total_h);
        for (int h = 0; h < total_h; ++h) h_seeds[h] = rng.next_u64();

        const int nth = std::min(omp_get_max_threads(), total_h);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
        for (int hi = 0; hi < total_h; ++hi) {
            int br_i = hi / 6;
            int h = hi % 6;
            FastRNG hrng(h_seeds[hi]);
            for (int b = 0; b < bN; ++b) {
                if (p_pos[b] > 0) branches[br_i].tm_refine_head(h, imgs[b].label, true,  ws_arr[b].br[br_i], p_pos[b], p_den, w_max_lim, hrng);
                if (p_neg[b] > 0) branches[br_i].tm_refine_head(h, neg_cls[b],    false, ws_arr[b].br[br_i], p_neg[b], p_den, w_max_lim, hrng);
            }
        }
    }

    void backward_and_update(int true_label, const Workspace& ws, FastRNG& rng) {
        Image dummy; dummy.label = true_label;
        backward_batch_and_update(&dummy, &ws, 1, rng);
    }

    int total_clauses() const {
        int tot = 0;
        for (const auto& br : branches) tot += br.total_clauses();
        return tot;
    }

    size_t train_state_bytes() const {
        size_t tot = 0;
        for (const auto& br : branches) tot += br.train_state_bytes();
        return tot;
    }

    size_t compact_inference_bytes() const {
        size_t tot = 0;
        for (const auto& br : branches) tot += br.compact_inference_bytes();
        return tot;
    }

    void save_checkpoint(const std::string& path) const {
        std::ofstream os(path, std::ios::binary);
        if (!os) throw std::runtime_error("Cannot open checkpoint for writing: " + path);
        for (const auto& br : branches) br.save_bin(os);
        os.write(reinterpret_cast<const char*>(joint_bias.data()), joint_bias.size() * sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(joint_bias_acc.data()), joint_bias_acc.size() * sizeof(int64_t));
        int jtag = (joint_swa_equal_mode && joint_swa_count > 0) ? -joint_swa_count : joint_swa_count;
        os.write(reinterpret_cast<const char*>(&jtag), sizeof(int));
    }

    void load_checkpoint(const std::string& path) {
        std::ifstream is(path, std::ios::binary);
        if (!is) throw std::runtime_error("Cannot open checkpoint for reading: " + path);
        for (auto& br : branches) br.load_bin(is);
        is.read(reinterpret_cast<char*>(joint_bias.data()), joint_bias.size() * sizeof(int32_t));
        is.read(reinterpret_cast<char*>(joint_bias_acc.data()), joint_bias_acc.size() * sizeof(int64_t));
        int jtag = 0;
        is.read(reinterpret_cast<char*>(&jtag), sizeof(int));
        joint_swa_equal_mode = (jtag < 0);
        joint_swa_count = joint_swa_equal_mode ? -jtag : jtag;
    }
};

} // namespace utm
