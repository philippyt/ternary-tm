#pragma once
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <omp.h>
#include <vector>
#include "utm_conv_head.hpp"
#include "utm_rng.hpp"
#include "utm_tensor.hpp"
#include "utm_vision.hpp"
#include "utm_zca_dict.hpp"

namespace utm {

struct ZCADictConfig {
    int H = 32, W = 32, C = 3;
    int num_classes = 10;

    // Layer-1 ZCA-whitened ternary patch dictionary (1 or 2 patch scales!)
    int p1 = 4, m1 = 128;      // Bank 1: 4x4x3 -> 2*m1 rectified channels + 16 DC
    int p2 = 6, m2 = 0;        // Optional Bank 2: 6x6x3 -> 2*m2 rectified channels (set m2 > 0 for dual-scale!)
    bool ternary_atoms = true; // Quantize whitened prototypes to {-1, 0, +1}^D_ac!
    double eps_zca = 0.1;
    int tau_lo_q8 = 128;       // ~0.50 sigma
    int tau_hi_q8 = 320;       // ~1.25 sigma
    int skip_grade_shift = 6;  // (mx - tau_lo) >> 6

    // Layer-2 spatial clause budgets over 16x16 and Kleene-OR-pooled 8x8 maps
    int k_mid   = 7000;
    int k_d2    = 6000;
    int k_k5    = 6000;
    int k_wide  = 4000;
    int k_wide2 = 3000;
    int k_pyr   = 2000;

    bool use_skip = true;
    int skip_mult = 1;
    int T_margin = 5200;
    int max_inc = 40;
    uint32_t spec_den = 128;
    int grade_cap = 4;
    int quad_cap = 6;
    int global_cap = 8;
    uint32_t drop_num = 1;
    uint32_t drop_den = 4;
    int neg_hard_pct = 75;
    int cutout_size = 3;
    uint64_t seed = 42;
};

// 21-bin (4x4 + 2x2 + 1x1) Graded Spatial Pyramid Skip Head over Layer-1 ZCA-whitened ternary atoms.
// Trained 100% with pure Tsetlin ±1 stochastic reward/penalty feedback!
struct GradedSkip21Head {
    static constexpr int N_BINS = 21;
    int num_classes = 10;
    int C_PAD = 16;
    int n_ch = 0; // Total rectified atom channels across banks (2*m1 + 2*m2)

    std::vector<int16_t> W;
    std::vector<int16_t> W_swa;
    std::vector<int32_t> W_acc;
    std::vector<int32_t> bias;
    std::vector<int64_t> bias_acc;
    std::vector<int32_t> bias_swa;
    int swa_count = 0;
    bool swa_eq = false;

    struct ForwardCache {
        std::vector<uint8_t> act; // [n_ch * 21] normalized integer activation in [0..32]
        std::vector<int> class_scores;
    };

    void init(int n_cls, int num_rect_ch) {
        num_classes = n_cls;
        C_PAD = (n_cls + 15) & ~15;
        n_ch = num_rect_ch;
        W.assign(static_cast<size_t>(n_ch) * N_BINS * C_PAD, 0);
        W_acc.assign(W.size(), 0);
        W_swa.clear();
        bias.assign(n_cls, 0);
        bias_acc.assign(n_cls, 0);
        bias_swa.clear();
        swa_count = 0;
        swa_eq = false;
    }

    void forward_from_raw(const std::vector<uint16_t>& raw21, ForwardCache& fc, bool use_swa) const {
        fc.act.resize(static_cast<size_t>(n_ch) * N_BINS);
        for (int c = 0; c < n_ch; ++c) {
            const uint16_t* r = raw21.data() + static_cast<size_t>(c) * N_BINS;
            uint8_t* a = fc.act.data() + static_cast<size_t>(c) * N_BINS;
            for (int b = 0; b < 16; ++b) a[b] = static_cast<uint8_t>(std::min<int>(32, r[b] >> 1));
            for (int b = 16; b < 20; ++b) a[b] = static_cast<uint8_t>(std::min<int>(32, r[b] >> 3));
            a[20] = static_cast<uint8_t>(std::min<int>(32, r[20] >> 5));
        }

        fc.class_scores.resize(num_classes);
        const bool swa_ready = (use_swa && swa_count > 0 && !W_swa.empty());
        const bool swa_acc   = (use_swa && swa_count > 0 && W_swa.empty());
        for (int y = 0; y < num_classes; ++y) {
            if (swa_ready) fc.class_scores[y] = bias_swa[y];
            else if (swa_acc) fc.class_scores[y] = swa_eq ? static_cast<int>(bias_acc[y] / swa_count) : static_cast<int>((bias_acc[y] + 8) >> 4);
            else fc.class_scores[y] = bias[y];
        }
        const int16_t* wp = swa_ready ? W_swa.data() : W.data();
        const int total_slots = n_ch * N_BINS;
        std::vector<int64_t> acc(num_classes, 0);
        for (int s = 0; s < total_slots; ++s) {
            int a = fc.act[s];
            if (a == 0) continue;
            const size_t off = static_cast<size_t>(s) * C_PAD;
            if (!swa_acc) {
                const int16_t* wr = wp + off;
                for (int y = 0; y < num_classes; ++y) acc[y] += static_cast<int64_t>(a) * wr[y];
            } else {
                const int32_t* wa = W_acc.data() + off;
                for (int y = 0; y < num_classes; ++y) {
                    int wv = swa_eq ? (wa[y] / swa_count) : static_cast<int>((wa[y] + 8) >> 4);
                    acc[y] += static_cast<int64_t>(a) * wv;
                }
            }
        }
        // Shift down by >>3 so 21-bin skip vote lives on the exact same integer scale as L2 heads!
        for (int y = 0; y < num_classes; ++y) fc.class_scores[y] += static_cast<int>(acc[y] >> 3);
    }

    // Pure Tsetlin stochastic ±1 weight feedback
    void update_tm_weights(int y, bool is_pos, const ForwardCache& fc,
                           uint32_t prob_num, uint32_t prob_den, int w_max_lim, FastRNG& rng) {
        if (prob_num == 0) return;
        const bool always = (prob_num >= prob_den);
        const uint32_t p_th = always ? 0xFFFFFFFFU
                            : static_cast<uint32_t>((static_cast<uint64_t>(prob_num) << 32) / prob_den);
        const int delta = is_pos ? 1 : -1;
        if (always || rng.next_u32() < p_th) bias[y] = std::clamp(bias[y] + delta, -65536, 65536);
        const int total_slots = n_ch * N_BINS;
        for (int s = 0; s < total_slots; ++s) {
            int a = fc.act[s];
            if (a == 0) continue;
            if (!always && rng.next_u32() >= p_th) continue;
            int16_t& w = W[static_cast<size_t>(s) * C_PAD + y];
            w = static_cast<int16_t>(std::clamp(static_cast<int>(w) + delta, -w_max_lim, w_max_lim));
        }
    }

    void accumulate_swa() {
        if (swa_eq) {
            for (size_t i = 0; i < W.size(); ++i) W_acc[i] += W[i];
            for (int y = 0; y < num_classes; ++y) bias_acc[y] += bias[y];
        } else if (swa_count == 0) {
            for (size_t i = 0; i < W.size(); ++i) W_acc[i] = static_cast<int32_t>(W[i]) << 4;
            for (int y = 0; y < num_classes; ++y) bias_acc[y] = static_cast<int64_t>(bias[y]) << 4;
        } else {
            for (size_t i = 0; i < W.size(); ++i) W_acc[i] += (((static_cast<int32_t>(W[i]) << 4) - W_acc[i]) >> 3);
            for (int y = 0; y < num_classes; ++y) bias_acc[y] += (((static_cast<int64_t>(bias[y]) << 4) - bias_acc[y]) >> 3);
        }
        ++swa_count;
    }
    void prepare_swa_weights() {
        if (swa_count <= 0) return;
        W_swa.resize(W.size());
        bias_swa.resize(num_classes);
        if (swa_eq) {
            for (size_t i = 0; i < W.size(); ++i) W_swa[i] = static_cast<int16_t>(W_acc[i] / swa_count);
            for (int y = 0; y < num_classes; ++y) bias_swa[y] = static_cast<int32_t>(bias_acc[y] / swa_count);
        } else {
            for (size_t i = 0; i < W.size(); ++i) W_swa[i] = static_cast<int16_t>((W_acc[i] + 8) >> 4);
            for (int y = 0; y < num_classes; ++y) bias_swa[y] = static_cast<int32_t>((bias_acc[y] + 8) >> 4);
        }
    }
    void reset_swa(bool eq) {
        std::fill(W_acc.begin(), W_acc.end(), 0);
        std::fill(bias_acc.begin(), bias_acc.end(), 0);
        W_swa.clear(); bias_swa.clear();
        swa_count = 0; swa_eq = eq;
    }
    void decay_weights(int div) {
        if (div <= 1) return;
        for (int16_t& w : W) {
            if (w > 0) w = static_cast<int16_t>(w - std::max(1, w / div));
            else if (w < 0) w = static_cast<int16_t>(w + std::max(1, (-w) / div));
        }
    }
    size_t compact_inference_bytes() const { return static_cast<size_t>(n_ch) * N_BINS * num_classes; }
};

struct ZCADictLayeredTM {
    ZCADictConfig cfg;
    ZCADictionaryEncoder enc1, enc2;
    bool has_enc2 = false;
    int C_map = 0;      // Total channels in 16x16 & 8x8 maps
    int n_rect_tot = 0; // Total rectified atom channels across enc1 + enc2
    bool pyr_use_m4 = false;

    GradedSkip21Head skip_head;
    ConvPatchHeadTM mid_head, d2_head, k5_head, wide_head, wide2_head;
    FlatPyrHeadTM   pyr_head;
    bool has_mid = false, has_d2 = false, has_k5 = false, has_wide = false, has_wide2 = false, has_pyr = false;

    std::vector<int32_t> joint_bias;
    std::vector<int64_t> joint_bias_acc;
    int joint_swa_count = 0;
    bool joint_swa_eq = false;

    struct Workspace {
        TernaryMap t1, t2, m16, m8, m4;
        std::vector<uint16_t> s1, s2, raw_skip;
        ChannelPlane p16, p8;
        BitChannelPlane bp16;
        GradedSkip21Head::ForwardCache skip_c;
        ConvPatchHeadTM::ForwardCache mid_c, d2_c, k5_c, wide_c, wide2_c;
        FlatPyrHeadTM::ForwardCache pyr_c;
        std::vector<int> scores;
    };

    void fit_and_init(const ZCADictConfig& c, const std::vector<Image>& imgs, const std::vector<int>& train_indices) {
        cfg = c;
        FastRNG rng(cfg.seed);
        enc1.fit(imgs, train_indices, cfg.p1, cfg.m1, cfg.ternary_atoms, cfg.eps_zca, cfg.tau_lo_q8, cfg.tau_hi_q8, rng);
        has_enc2 = (cfg.m2 > 0);
        if (has_enc2) {
            enc2.fit(imgs, train_indices, cfg.p2, cfg.m2, cfg.ternary_atoms, cfg.eps_zca, cfg.tau_lo_q8, cfg.tau_hi_q8, rng);
        }
        n_rect_tot = 2 * enc1.M_atoms + (has_enc2 ? 2 * enc2.M_atoms : 0);
        // Concatenated 16x16 map: [enc1 rectified (2*m1) + enc1 DC (16)] + [enc2 rectified (2*m2)]
        C_map = enc1.C_out + (has_enc2 ? 2 * enc2.M_atoms : 0);
        if (C_map & 1) ++C_map; // keep even for half-major ConvPatchHeadTM

        if (cfg.use_skip) skip_head.init(cfg.num_classes, n_rect_tot);

        const int h16 = cfg.H / 2, w16 = cfg.W / 2;
        const int h8 = h16 / 2, w8 = w16 / 2;
        const int h4 = std::max(1, h8 / 2), w4 = std::max(1, w8 / 2);
        pyr_use_m4 = ((h8 * w8 + 21) * C_map >= 32000);

        has_mid = cfg.k_mid > 0; has_d2 = cfg.k_d2 > 0; has_k5 = cfg.k_k5 > 0;
        has_wide = cfg.k_wide > 0; has_wide2 = cfg.k_wide2 > 0; has_pyr = cfg.k_pyr > 0;

        // If 5x5 * C_map >= 32000, use 3x3 d3 instead of 5x5 to stay within uint16 literal codes!
        const int k5_k = (25 * C_map + 6 < 32000) ? 5 : 3;
        const int k5_d = (k5_k == 5) ? 1 : 3;
        const bool sub_r = has_enc2;

        if (has_mid)   mid_head.init(cfg.num_classes, cfg.k_mid, h16, w16, C_map, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_r, 1);
        if (has_d2)    d2_head.init(cfg.num_classes, cfg.k_d2, h16, w16, C_map, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_r, 2);
        if (has_k5)    k5_head.init(cfg.num_classes, cfg.k_k5, h16, w16, C_map, k5_k, 1, rng, cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_r, k5_d);
        if (has_wide)  wide_head.init(cfg.num_classes, cfg.k_wide, h8, w8, C_map, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_r, 1);
        if (has_wide2) wide2_head.init(cfg.num_classes, cfg.k_wide2, h8, w8, C_map, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_r, 2);
        if (has_pyr)   pyr_head.init(cfg.num_classes, cfg.k_pyr, pyr_use_m4 ? h4 : h8, pyr_use_m4 ? w4 : w8, C_map, rng, std::max(300, cfg.T_margin / 3), 128, cfg.spec_den, 128, 1, 4, 16, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_r);

        joint_bias.assign(cfg.num_classes, 0);
        joint_bias_acc.assign(cfg.num_classes, 0);
        joint_swa_count = 0;
        joint_swa_eq = false;
    }

    int forward(const Image& img, Workspace& ws, uint64_t sample_seed, bool use_swa,
                int cutout_box = 0, uint64_t cutout_seed = 0) const {
        if (!has_enc2) {
            enc1.encode_to_16x16(img, ws.m16, cfg.use_skip ? &ws.raw_skip : nullptr, cfg.skip_grade_shift);
        } else {
            enc1.encode_to_16x16(img, ws.t1, cfg.use_skip ? &ws.s1 : nullptr, cfg.skip_grade_shift);
            enc2.encode_to_16x16(img, ws.t2, cfg.use_skip ? &ws.s2 : nullptr, cfg.skip_grade_shift);
            const int H16 = ws.t1.H, W16 = ws.t1.W;
            const int r2 = 2 * enc2.M_atoms;
            ws.m16.resize(H16, W16, C_map);
            for (int y = 0; y < H16; ++y) {
                for (int x = 0; x < W16; ++x) {
                    int8_t* dst = ws.m16.pixel_ptr(y, x);
                    const int8_t* p1 = ws.t1.pixel_ptr(y, x);
                    const int8_t* p2 = ws.t2.pixel_ptr(y, x);
                    std::copy(p1, p1 + enc1.C_out, dst);
                    std::copy(p2, p2 + r2, dst + enc1.C_out);
                }
            }
            if (cfg.use_skip) {
                ws.raw_skip.resize(ws.s1.size() + ws.s2.size());
                std::copy(ws.s1.begin(), ws.s1.end(), ws.raw_skip.begin());
                std::copy(ws.s2.begin(), ws.s2.end(), ws.raw_skip.begin() + ws.s1.size());
            }
        }

        if (cfg.use_skip) skip_head.forward_from_raw(ws.raw_skip, ws.skip_c, use_swa);

        if (cutout_box > 0 && cutout_seed != 0) {
            FastRNG crng(cutout_seed);
            if (crng.next_u32() & 1U) apply_kleene_cutout(ws.m16, crng, cutout_box);
        }

        const bool is_tr = (sample_seed != 0);
        if (has_mid || has_d2 || has_k5) {
            ws.bp16.build_stride1(ws.m16);
            if (has_mid) mid_head.forward_csa(ws.m16, ws.bp16, ws.mid_c, is_tr ? (sample_seed ^ 0x1111ULL) : 0ULL, use_swa);
            if (has_d2)  d2_head.forward_csa(ws.m16, ws.bp16, ws.d2_c,  is_tr ? (sample_seed ^ 0x2222ULL) : 0ULL, use_swa);
            if (has_k5)  k5_head.forward_csa(ws.m16, ws.bp16, ws.k5_c,  is_tr ? (sample_seed ^ 0x3333ULL) : 0ULL, use_swa);
        }
        if (has_wide || has_wide2 || has_pyr) {
            // Exact Kleene 2x2 OR-pooling for rectified channels, majority pool for DC
            const int H8 = ws.m16.H / 2, W8 = ws.m16.W / 2;
            const int r1 = 2 * enc1.M_atoms;
            const int dc_end = enc1.C_out;
            ws.m8.resize(H8, W8, C_map);
            for (int by = 0; by < H8; ++by) {
                int y0 = by * 2, y1 = y0 + 1;
                for (int bx = 0; bx < W8; ++bx) {
                    int x0 = bx * 2, x1 = x0 + 1;
                    const int8_t* p00 = ws.m16.pixel_ptr(y0, x0);
                    const int8_t* p01 = ws.m16.pixel_ptr(y0, x1);
                    const int8_t* p10 = ws.m16.pixel_ptr(y1, x0);
                    const int8_t* p11 = ws.m16.pixel_ptr(y1, x1);
                    int8_t* dst = ws.m8.pixel_ptr(by, bx);
                    // Non-saturating 16x16 -> 8x8 Kleene ternary pool: >=2 fires -> +1, 1 fire (or >=2 unk) -> 0 (Kleene unknown), else -1
                    auto pool_rect = [](int8_t a, int8_t b, int8_t c, int8_t d) -> int8_t {
                        int cp = (a > 0) + (b > 0) + (c > 0) + (d > 0);
                        if (cp >= 2) return 1;
                        if (cp == 1) return 0;
                        int cz = (a == 0) + (b == 0) + (c == 0) + (d == 0);
                        return (cz >= 2) ? int8_t{0} : int8_t{-1};
                    };
                    for (int c = 0; c < r1; ++c) dst[c] = pool_rect(p00[c], p01[c], p10[c], p11[c]);
                    for (int c = r1; c < dc_end; ++c) {
                        int s = p00[c] + p01[c] + p10[c] + p11[c];
                        dst[c] = (s >= 1) ? int8_t{1} : ((s <= -1) ? int8_t{-1} : int8_t{0});
                    }
                    for (int c = dc_end; c < C_map; ++c) dst[c] = pool_rect(p00[c], p01[c], p10[c], p11[c]);
                }
            }
            if (has_wide || has_wide2) {
                ws.p8.build_stride1(ws.m8);
                if (has_wide)  wide_head.forward(ws.m8, ws.p8, ws.wide_c,   is_tr ? (sample_seed ^ 0x4444ULL) : 0ULL, use_swa);
                if (has_wide2) wide2_head.forward(ws.m8, ws.p8, ws.wide2_c, is_tr ? (sample_seed ^ 0x5555ULL) : 0ULL, use_swa);
            }
            if (has_pyr) {
                if (pyr_use_m4) {
                    ternary_pool_2x2(ws.m8, ws.m4, 1);
                    pyr_head.forward(ws.m4, ws.pyr_c, is_tr ? (sample_seed ^ 0x6666ULL) : 0ULL, use_swa);
                } else {
                    pyr_head.forward(ws.m8, ws.pyr_c, is_tr ? (sample_seed ^ 0x6666ULL) : 0ULL, use_swa);
                }
            }
        }

        ws.scores.resize(cfg.num_classes);
        int best_y = 0;
        for (int y = 0; y < cfg.num_classes; ++y) {
            int s = (use_swa && joint_swa_count > 0)
                  ? (joint_swa_eq ? static_cast<int>(joint_bias_acc[y] / joint_swa_count) : static_cast<int>((joint_bias_acc[y] + 8) >> 4))
                  : joint_bias[y];
            if (cfg.use_skip) s += ws.skip_c.class_scores[y] * cfg.skip_mult;
            if (has_mid)   s += ws.mid_c.class_scores[y];
            if (has_d2)    s += ws.d2_c.class_scores[y];
            if (has_k5)    s += ws.k5_c.class_scores[y];
            if (has_wide)  s += ws.wide_c.class_scores[y];
            if (has_wide2) s += ws.wide2_c.class_scores[y];
            if (has_pyr)   s += ws.pyr_c.class_scores[y] * 3;
            ws.scores[y] = s;
            if (s > ws.scores[best_y]) best_y = y;
        }
        return best_y;
    }

    int forward_tta(const Image& img, Workspace& ws, bool use_swa, int tta_views,
                    bool allow_flip, bool zero_border, std::vector<int32_t>* scores_out = nullptr,
                    std::vector<int32_t>* skip_only_out = nullptr) const {
        std::vector<int> tot(cfg.num_classes, 0), tot_sk(cfg.num_classes, 0);
        auto add_v = [&](const Image& v, int w) {
            forward(v, ws, 0, use_swa);
            for (int y = 0; y < cfg.num_classes; ++y) {
                tot[y] += w * ws.scores[y];
                if (cfg.use_skip) tot_sk[y] += w * ws.skip_c.class_scores[y];
            }
        };
        int base_w = (tta_views >= 5) ? 2 : 1;
        add_v(img, base_w);
        if (tta_views >= 2 && allow_flip) {
            Image fl = flip_horizontal(img);
            add_v(fl, base_w);
            if (tta_views >= 6) {
                add_v(shift_image(img, -2, 0), 1); add_v(shift_image(img, +2, 0), 1);
                add_v(shift_image(fl, -2, 0), 1);  add_v(shift_image(fl, +2, 0), 1);
            }
            if (tta_views >= 10) {
                add_v(shift_image(img, 0, -2), 1); add_v(shift_image(img, 0, +2), 1);
                add_v(shift_image(fl, 0, -2), 1);  add_v(shift_image(fl, 0, +2), 1);
            }
            if (tta_views >= 14) {
                add_v(shift_image(img, +1, +1), 1); add_v(shift_image(fl, +1, +1), 1);
                add_v(affine_image_int(img, -5, 1060, 0, 0, 0, zero_border), 1);
                add_v(affine_image_int(img, +5, 1060, 0, 0, 0, zero_border), 1);
            }
        }
        int best_y = 0;
        for (int y = 1; y < cfg.num_classes; ++y) if (tot[y] > tot[best_y]) best_y = y;
        if (scores_out) { scores_out->resize(cfg.num_classes); for (int y = 0; y < cfg.num_classes; ++y) (*scores_out)[y] = tot[y]; }
        if (skip_only_out) { skip_only_out->resize(cfg.num_classes); for (int y = 0; y < cfg.num_classes; ++y) (*skip_only_out)[y] = tot_sk[y]; }
        return best_y;
    }

    // Combined-Vote TR + Pure Tsetlin ±1 Skip Feedback (clean ±1 bias, exact Tsetlin clamping)
    void backward_batch_tr(const Image* imgs, const Workspace* ws_arr, int bN, FastRNG& rng, int T_comb, int comb_pct) {
        const int T_skip = std::max(500, cfg.T_margin);
        const uint32_t p_den_s = static_cast<uint32_t>(2 * T_skip);
        const int T_eff = std::max(500, T_comb > 0 ? T_comb : cfg.T_margin * 5);
        const uint32_t p_den_c = static_cast<uint32_t>(2 * T_eff);
        std::vector<uint32_t> ps_pos(bN, 0), ps_neg(bN, 0);
        std::vector<int> neg_cls(bN, 0);

        for (int b = 0; b < bN; ++b) {
            int tl = imgs[b].label;
            const bool use_c = (comb_pct > 0 && T_comb > 0);
            const int* svec = use_c ? ws_arr[b].scores.data()
                                    : (cfg.use_skip ? ws_arr[b].skip_c.class_scores.data() : ws_arr[b].scores.data());
            int Tuse = use_c ? T_eff : T_skip;
            ps_pos[b] = static_cast<uint32_t>(Tuse - std::clamp(svec[tl], -Tuse, Tuse));

            int hw = (tl + 1) % cfg.num_classes, hs = -2000000000;
            for (int y = 0; y < cfg.num_classes; ++y) {
                if (y != tl && svec[y] > hs) { hs = svec[y]; hw = y; }
            }
            int ny = hw;
            if (static_cast<int>(rng.bounded(100)) >= cfg.neg_hard_pct) {
                int r = static_cast<int>(rng.bounded(static_cast<uint32_t>(cfg.num_classes - 1)));
                ny = (r >= tl) ? (r + 1) : r;
            }
            neg_cls[b] = ny;
            ps_neg[b] = static_cast<uint32_t>(Tuse + std::clamp(svec[ny], -Tuse, Tuse));
            uint32_t pd = use_c ? p_den_c : p_den_s;
            if (ps_pos[b] > 0 && rng.bernoulli(ps_pos[b], pd)) joint_bias[tl] = std::clamp(joint_bias[tl] + 1, -T_eff * 8, T_eff * 8);
            if (ps_neg[b] > 0 && rng.bernoulli(ps_neg[b], pd)) joint_bias[ny] = std::clamp(joint_bias[ny] - 1, -T_eff * 8, T_eff * 8);
        }
        const uint32_t pd_skip = (comb_pct > 0 && T_comb > 0) ? p_den_c : p_den_s;
        std::vector<uint64_t> hs(7);
        for (int i = 0; i < 7; ++i) hs[i] = rng.next_u64();
        const int nth = std::min(omp_get_max_threads(), 7);
        #pragma omp parallel num_threads(nth)
        {
            std::vector<int8_t> tmp;
            #pragma omp for schedule(dynamic, 1)
            for (int h = 0; h < 7; ++h) {
                FastRNG hrng(hs[h]);
                for (int b = 0; b < bN; ++b) {
                    const int* cs = (comb_pct > 0 && T_comb > 0) ? ws_arr[b].scores.data() : nullptr;
                    int tl = imgs[b].label;
                    if (h == 0 && has_mid)        mid_head.backward_and_update(tl, ws_arr[b].mid_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 1 && has_d2)    d2_head.backward_and_update(tl, ws_arr[b].d2_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 2 && has_k5)    k5_head.backward_and_update(tl, ws_arr[b].k5_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 3 && has_wide)  wide_head.backward_and_update(tl, ws_arr[b].wide_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 4 && has_wide2) wide2_head.backward_and_update(tl, ws_arr[b].wide2_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 5 && has_pyr)   pyr_head.backward_and_update(tl, ws_arr[b].pyr_c, hrng, cs, T_comb, comb_pct);
                    else if (h == 6 && cfg.use_skip) {
                        if (ps_pos[b] > 0) skip_head.update_tm_weights(tl, true,  ws_arr[b].skip_c, ps_pos[b], pd_skip, 256, hrng);
                        if (ps_neg[b] > 0) skip_head.update_tm_weights(neg_cls[b], false, ws_arr[b].skip_c, ps_neg[b], pd_skip, 256, hrng);
                    }
                }
            }
        }
    }

    // Pure Tsetlin ±1 Stochastic JR across Layer-1 Skip + Layer-2 heads (exact ±1 Tsetlin clamping)
    void backward_batch_tm_jr(const Image* imgs, const Workspace* ws_arr, int bN, FastRNG& rng, int T_jr, int w_max_lim) {
        const uint32_t p_den = static_cast<uint32_t>(std::max(2, 2 * T_jr));
        std::vector<uint32_t> p_pos(bN, 0), p_neg(bN, 0);
        std::vector<int> neg_cls(bN, 0);
        for (int b = 0; b < bN; ++b) {
            int tl = imgs[b].label;
            p_pos[b] = static_cast<uint32_t>(T_jr - std::clamp(ws_arr[b].scores[tl], -T_jr, T_jr));
            int hw = (tl + 1) % cfg.num_classes, hs = -2000000000;
            for (int y = 0; y < cfg.num_classes; ++y) {
                if (y != tl && ws_arr[b].scores[y] > hs) { hs = ws_arr[b].scores[y]; hw = y; }
            }
            int ny = hw;
            if (static_cast<int>(rng.bounded(100)) >= cfg.neg_hard_pct) {
                int r = static_cast<int>(rng.bounded(static_cast<uint32_t>(cfg.num_classes - 1)));
                ny = (r >= tl) ? (r + 1) : r;
            }
            neg_cls[b] = ny;
            p_neg[b] = static_cast<uint32_t>(T_jr + std::clamp(ws_arr[b].scores[ny], -T_jr, T_jr));
            if (p_pos[b] > 0 && rng.bernoulli(p_pos[b], p_den)) joint_bias[tl] = std::clamp(joint_bias[tl] + 1, -T_jr * 8, T_jr * 8);
            if (p_neg[b] > 0 && rng.bernoulli(p_neg[b], p_den)) joint_bias[ny] = std::clamp(joint_bias[ny] - 1, -T_jr * 8, T_jr * 8);
        }
        std::vector<uint64_t> hs(7);
        for (int i = 0; i < 7; ++i) hs[i] = rng.next_u64();
        const int nth = std::min(omp_get_max_threads(), 7);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
        for (int h = 0; h < 7; ++h) {
            FastRNG hrng(hs[h]);
            for (int b = 0; b < bN; ++b) {
                auto step = [&](int y, bool ip, uint32_t pn) {
                    if (pn == 0) return;
                    if (h == 0 && has_mid)        mid_head.update_tm_weights(y, ip, ws_arr[b].mid_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 1 && has_d2)    d2_head.update_tm_weights(y, ip, ws_arr[b].d2_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 2 && has_k5)    k5_head.update_tm_weights(y, ip, ws_arr[b].k5_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 3 && has_wide)  wide_head.update_tm_weights(y, ip, ws_arr[b].wide_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 4 && has_wide2) wide2_head.update_tm_weights(y, ip, ws_arr[b].wide2_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 5 && has_pyr)   pyr_head.update_tm_weights(y, ip, ws_arr[b].pyr_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 6 && cfg.use_skip) skip_head.update_tm_weights(y, ip, ws_arr[b].skip_c, pn, p_den, w_max_lim, hrng);
                };
                step(imgs[b].label, true,  p_pos[b]);
                step(neg_cls[b],    false, p_neg[b]);
            }
        }
    }

    void accumulate_swa() {
        if (cfg.use_skip) skip_head.accumulate_swa();
        if (has_mid) mid_head.accumulate_swa(); if (has_d2) d2_head.accumulate_swa(); if (has_k5) k5_head.accumulate_swa();
        if (has_wide) wide_head.accumulate_swa(); if (has_wide2) wide2_head.accumulate_swa(); if (has_pyr) pyr_head.accumulate_swa();
        if (joint_swa_eq) for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] += joint_bias[y];
        else if (joint_swa_count == 0) for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] = static_cast<int64_t>(joint_bias[y]) << 4;
        else for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] += (((static_cast<int64_t>(joint_bias[y]) << 4) - joint_bias_acc[y]) >> 3);
        ++joint_swa_count;
    }
    void prepare_swa_weights() {
        if (cfg.use_skip) skip_head.prepare_swa_weights();
        if (has_mid) mid_head.prepare_swa_weights(); if (has_d2) d2_head.prepare_swa_weights(); if (has_k5) k5_head.prepare_swa_weights();
        if (has_wide) wide_head.prepare_swa_weights(); if (has_wide2) wide2_head.prepare_swa_weights(); if (has_pyr) pyr_head.prepare_swa_weights();
    }
    void reset_swa(bool eq) {
        if (cfg.use_skip) skip_head.reset_swa(eq);
        if (has_mid) mid_head.reset_swa(eq); if (has_d2) d2_head.reset_swa(eq); if (has_k5) k5_head.reset_swa(eq);
        if (has_wide) wide_head.reset_swa(eq); if (has_wide2) wide2_head.reset_swa(eq); if (has_pyr) pyr_head.reset_swa(eq);
        std::fill(joint_bias_acc.begin(), joint_bias_acc.end(), 0);
        joint_swa_count = 0; joint_swa_eq = eq;
    }
    void decay_weights(int div) {
        if (cfg.use_skip) skip_head.decay_weights(div);
        if (has_mid) mid_head.decay_weights(div); if (has_d2) d2_head.decay_weights(div); if (has_k5) k5_head.decay_weights(div);
        if (has_wide) wide_head.decay_weights(div); if (has_wide2) wide2_head.decay_weights(div); if (has_pyr) pyr_head.decay_weights(div);
    }
    void set_drop(uint32_t dn, uint32_t dd) {
        if (has_mid) { mid_head.drop_num = dn; mid_head.drop_den = dd; }
        if (has_d2)  { d2_head.drop_num = dn;  d2_head.drop_den = dd; }
        if (has_k5)  { k5_head.drop_num = dn;  k5_head.drop_den = dd; }
        if (has_wide)  { wide_head.drop_num = dn;  wide_head.drop_den = dd; }
        if (has_wide2) { wide2_head.drop_num = dn; wide2_head.drop_den = dd; }
        if (has_pyr)   { pyr_head.drop_num = dn;   pyr_head.drop_den = dd; }
    }
    int total_clauses() const {
        return (has_mid ? mid_head.K : 0) + (has_d2 ? d2_head.K : 0) + (has_k5 ? k5_head.K : 0)
             + (has_wide ? wide_head.K : 0) + (has_wide2 ? wide2_head.K : 0) + (has_pyr ? pyr_head.K : 0);
    }
    size_t compact_inference_bytes() const {
        size_t s = enc1.compact_inference_bytes() + (has_enc2 ? enc2.compact_inference_bytes() : 0);
        if (cfg.use_skip) s += skip_head.compact_inference_bytes();
        if (has_mid) s += mid_head.compact_inference_bytes(); if (has_d2) s += d2_head.compact_inference_bytes();
        if (has_k5) s += k5_head.compact_inference_bytes(); if (has_wide) s += wide_head.compact_inference_bytes();
        if (has_wide2) s += wide2_head.compact_inference_bytes(); if (has_pyr) s += pyr_head.compact_inference_bytes();
        return s;
    }
};

} // namespace utm
