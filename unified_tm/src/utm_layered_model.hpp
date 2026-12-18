#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>
#include "utm_conv_head.hpp"
#include "utm_layer1.hpp"
#include "utm_rng.hpp"
#include "utm_tensor.hpp"
#include "utm_vision.hpp"

namespace utm {

struct LayeredConfig {
    int H = 32, W = 32, C = 3;
    int num_classes = 10;

    // Layer-1 whitened ternary patch banks (bank 1 = fine e.g. 4x4, bank 2 = optional medium e.g. 6x6)
    int l1_p1 = 4, l1_m1 = 128;
    int l1_p2 = 6, l1_m2 = 0;   // set l1_m2 > 0 for dual-scale whitened Layer 1!
    int tau_q8 = 115;           // ZCA dead-zone threshold in Q8 (~0.45 sigma)
    double eps_zca = 0.1;       // ZCA whitening regularization
    int l1_mis_pen = 2;         // Kleene mismatch penalty in Layer 1 (2 = +1/0/-2, 1 = +1/0/-1)
    int l1_max_inc = 24;        // Max included literals per Layer-1 part clause
    int l1_iters = 300000;      // Competitive TA iterations per Layer-1 bank
    int l1_pos_pct = 22;        // Target % of +1 fires after 2x2 pool
    int l1_neg_pct = 43;        // Target % of -1 absent after 2x2 pool (middle 35% = Kleene unknown)

    // Layer-2 multi-scale clause budgets over the 16x16xM and 8x8xM ternary part maps
    int k_mid   = 7000; // 3x3 s1 d1 on 16x16xM
    int k_d2    = 6000; // 3x3 s1 d2 on 16x16xM
    int k_k5    = 6000; // 5x5 s1 d1 on 16x16xM
    int k_wide  = 4000; // 3x3 s1 d1 on 8x8xM
    int k_wide2 = 3000; // 3x3 s1 d2 on 8x8xM
    int k_pyr   = 2000; // FlatPyrHeadTM on 8x8xM (or 4x4xM if M > 320)

    bool use_skip = true;
    int skip_scale = 2; // Integer weight multiplier for Layer-1 spatial skip vote

    // Tsetlin training hyperparameters
    int T_margin = 5200;
    int max_inc = 40;
    uint32_t spec_den = 128;
    int grade_cap = 4;
    int quad_cap = 6;
    int global_cap = 8;
    uint32_t drop_num = 1;
    uint32_t drop_den = 4;
    int neg_hard_pct = 75;
    int cutout_size = 3; // Cutout box in 16x16 Layer-1 part map (= 6x6 raw pixels)
    bool use_subspace_routing = true;
    uint64_t seed = 42;
};

// Direct Layer-1 -> Class Skip Connection over 21 spatial pyramid bins (4x4 + 2x2 + 1x1).
// Trained strictly with pure Tsetlin ±1 stochastic reward/penalty feedback (no margin/perceptron!).
struct Layer1SkipHead {
    static constexpr int N_BINS = 21; // 16 (4x4) + 4 (2x2) + 1 (1x1)
    int num_classes = 10;
    int C_PAD = 16;
    int M = 0;
    int W_max = 128;
    int skip_cap = 6;

    std::vector<int16_t> W;      // [M * N_BINS * C_PAD]
    std::vector<int16_t> W_swa;
    std::vector<int32_t> W_acc;
    int swa_count = 0;
    bool swa_equal_mode = false;

    struct ForwardCache {
        std::vector<uint8_t> bin_cnt; // [M * N_BINS]
        std::vector<int> class_scores;
    };

    void init(int n_cls, int num_parts, int w_max = 128) {
        num_classes = n_cls;
        C_PAD = (n_cls + 15) & ~15;
        M = num_parts;
        W_max = w_max;
        W.assign(static_cast<size_t>(M) * N_BINS * C_PAD, 0);
        W_acc.assign(W.size(), 0);
        W_swa.clear();
        swa_count = 0;
        swa_equal_mode = false;
    }

    void forward(const TernaryMap& m1, ForwardCache& cache, bool use_swa) const {
        cache.bin_cnt.assign(static_cast<size_t>(M) * N_BINS, 0);
        cache.class_scores.assign(num_classes, 0);
        const int H = m1.H, W_in = m1.W;
        for (int y = 0; y < H; ++y) {
            const int gy4 = std::min(3, (y * 4) / H);
            const int gy2 = std::min(1, (y * 2) / H);
            for (int x = 0; x < W_in; ++x) {
                const int gx4 = std::min(3, (x * 4) / W_in);
                const int gx2 = std::min(1, (x * 2) / W_in);
                const int b4 = gy4 * 4 + gx4;
                const int b2 = 16 + gy2 * 2 + gx2;
                const int8_t* px = m1.pixel_ptr(y, x);
                for (int m = 0; m < M; ++m) {
                    if (px[m] > 0) {
                        uint8_t* bc = cache.bin_cnt.data() + static_cast<size_t>(m) * N_BINS;
                        if (bc[b4] < skip_cap) ++bc[b4];
                        if (bc[b2] < skip_cap) ++bc[b2];
                        if (bc[20] < skip_cap) ++bc[20];
                    }
                }
            }
        }
        const int16_t* wptr = (use_swa && swa_count > 0 && !W_swa.empty()) ? W_swa.data() : W.data();
        const bool fallback_acc = (use_swa && swa_count > 0 && W_swa.empty());
        for (int m = 0; m < M; ++m) {
            const uint8_t* bc = cache.bin_cnt.data() + static_cast<size_t>(m) * N_BINS;
            for (int b = 0; b < N_BINS; ++b) {
                int a = bc[b];
                if (a == 0) continue;
                const size_t row_off = (static_cast<size_t>(m) * N_BINS + b) * C_PAD;
                if (!fallback_acc) {
                    const int16_t* wr = wptr + row_off;
                    for (int y = 0; y < num_classes; ++y) cache.class_scores[y] += a * static_cast<int>(wr[y]);
                } else {
                    const int32_t* wa = W_acc.data() + row_off;
                    for (int y = 0; y < num_classes; ++y) {
                        int wv = swa_equal_mode ? (wa[y] / swa_count) : static_cast<int>((wa[y] + 8) >> 4);
                        cache.class_scores[y] += a * wv;
                    }
                }
            }
        }
    }

    // Pure Tsetlin stochastic ±1 weight feedback on active (part, bin) pairs
    void update_tm_weights(int y, bool is_pos, const ForwardCache& cache,
                           uint32_t prob_num, uint32_t prob_den,
                           int w_max_lim, FastRNG& rng) {
        if (prob_num == 0) return;
        const bool always_fire = (prob_num >= prob_den);
        const uint32_t p_thresh = always_fire ? 0xFFFFFFFFU
                                : static_cast<uint32_t>((static_cast<uint64_t>(prob_num) << 32) / prob_den);
        const int delta = is_pos ? 1 : -1;
        for (int m = 0; m < M; ++m) {
            const uint8_t* bc = cache.bin_cnt.data() + static_cast<size_t>(m) * N_BINS;
            for (int b = 0; b < N_BINS; ++b) {
                if (bc[b] == 0) continue;
                if (!always_fire && rng.next_u32() >= p_thresh) continue;
                int16_t& w = W[(static_cast<size_t>(m) * N_BINS + b) * C_PAD + y];
                w = static_cast<int16_t>(std::clamp(static_cast<int>(w) + delta, -w_max_lim, w_max_lim));
            }
        }
    }

    void accumulate_swa() {
        if (swa_equal_mode) {
            for (size_t i = 0; i < W.size(); ++i) W_acc[i] += static_cast<int32_t>(W[i]);
        } else if (swa_count == 0) {
            for (size_t i = 0; i < W.size(); ++i) W_acc[i] = static_cast<int32_t>(W[i]) << 4;
        } else {
            for (size_t i = 0; i < W.size(); ++i) {
                W_acc[i] += (((static_cast<int32_t>(W[i]) << 4) - W_acc[i]) >> 3);
            }
        }
        ++swa_count;
    }

    void prepare_swa_weights() {
        if (swa_count <= 0) return;
        W_swa.resize(W.size());
        if (swa_equal_mode) {
            for (size_t i = 0; i < W.size(); ++i) W_swa[i] = static_cast<int16_t>(W_acc[i] / swa_count);
        } else {
            for (size_t i = 0; i < W.size(); ++i) W_swa[i] = static_cast<int16_t>((W_acc[i] + 8) >> 4);
        }
    }

    void reset_swa(bool equal_weight) {
        std::fill(W_acc.begin(), W_acc.end(), 0);
        W_swa.clear();
        swa_count = 0;
        swa_equal_mode = equal_weight;
    }

    void decay_weights(int div) {
        if (div <= 1) return;
        for (int16_t& w : W) {
            if (w > 0) w = static_cast<int16_t>(w - std::max(1, w / div));
            else if (w < 0) w = static_cast<int16_t>(w + std::max(1, (-w) / div));
        }
    }

    size_t compact_inference_bytes() const {
        return static_cast<size_t>(M) * N_BINS * num_classes;
    }
};

// Layered Whitened Ternary Tsetlin Machine:
// Raw Image -> ZCA Whitened+DC Ternary Patches -> Layer-1 Competitive TM Clauses
// -> Graded 2x2 Ternary Pooling -> Layer-2 Multi-Scale CSA Clauses + Layer-1 Skip -> Pure Tsetlin ±1 JR.
struct LayeredVisionTM {
    LayeredConfig cfg;
    std::vector<Layer1PartBank> l1_banks;
    int M_tot = 0;
    bool pyr_use_m4 = false;

    Layer1SkipHead  skip_head;
    ConvPatchHeadTM mid_head;
    ConvPatchHeadTM d2_head;
    ConvPatchHeadTM k5_head;
    ConvPatchHeadTM wide_head;
    ConvPatchHeadTM wide2_head;
    FlatPyrHeadTM   pyr_head;

    bool has_mid = false, has_d2 = false, has_k5 = false;
    bool has_wide = false, has_wide2 = false, has_pyr = false;

    std::vector<int32_t> joint_bias;
    std::vector<int64_t> joint_bias_acc;
    int joint_swa_count = 0;
    bool joint_swa_equal_mode = false;

    struct Workspace {
        std::vector<TernaryPatch128> patch_buf;
        TernaryMap m1, m2, m4;
        ChannelPlane p1, p2;
        BitChannelPlane bp1;
        Layer1SkipHead::ForwardCache skip_c;
        ConvPatchHeadTM::ForwardCache mid_c, d2_c, k5_c, wide_c, wide2_c;
        FlatPyrHeadTM::ForwardCache pyr_c;
        std::vector<int> scores;
    };

    void fit_layer1_and_init(const LayeredConfig& c, const std::vector<Image>& imgs,
                             const std::vector<int>& train_indices) {
        cfg = c;
        FastRNG rng(cfg.seed);

        l1_banks.clear();
        if (cfg.l1_m1 > 0) {
            l1_banks.emplace_back();
            l1_banks.back().fit_unsupervised(imgs, train_indices, cfg.l1_m1, cfg.l1_p1,
                                             cfg.tau_q8, cfg.eps_zca, cfg.l1_mis_pen,
                                             cfg.l1_max_inc, cfg.l1_iters,
                                             cfg.l1_pos_pct, cfg.l1_neg_pct, rng);
        }
        if (cfg.l1_m2 > 0) {
            l1_banks.emplace_back();
            int max_inc2 = std::max(cfg.l1_max_inc, (cfg.l1_p2 * cfg.l1_p2 * cfg.C) / 3);
            l1_banks.back().fit_unsupervised(imgs, train_indices, cfg.l1_m2, cfg.l1_p2,
                                             cfg.tau_q8, cfg.eps_zca, cfg.l1_mis_pen,
                                             max_inc2, cfg.l1_iters,
                                             cfg.l1_pos_pct, cfg.l1_neg_pct, rng);
        }
        M_tot = 0;
        for (const auto& b : l1_banks) M_tot += b.M;

        const int h1 = cfg.H / 2, w1 = cfg.W / 2;   // 16x16
        const int h2 = h1 / 2, w2 = w1 / 2;         // 8x8
        const int h4 = std::max(1, h2 / 2), w4 = std::max(1, w2 / 2); // 4x4
        pyr_use_m4 = ((h2 * w2 + 21) * M_tot >= 32000);

        if (cfg.use_skip) skip_head.init(cfg.num_classes, M_tot, 128);

        has_mid   = (cfg.k_mid > 0);
        has_d2    = (cfg.k_d2 > 0);
        has_k5    = (cfg.k_k5 > 0);
        has_wide  = (cfg.k_wide > 0);
        has_wide2 = (cfg.k_wide2 > 0);
        has_pyr   = (cfg.k_pyr > 0);

        // If single bank (one scale), disable half-split subspace routing so every clause sees all parts!
        const bool sub_route = cfg.use_subspace_routing && (l1_banks.size() >= 2);

        if (has_mid) {
            mid_head.init(cfg.num_classes, cfg.k_mid, h1, w1, M_tot, 3, 1, rng,
                          cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2,
                          cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                          cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_route, 1);
        }
        if (has_d2) {
            d2_head.init(cfg.num_classes, cfg.k_d2, h1, w1, M_tot, 3, 1, rng,
                         cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2,
                         cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                         cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_route, 2);
        }
        if (has_k5) {
            k5_head.init(cfg.num_classes, cfg.k_k5, h1, w1, M_tot, 5, 1, rng,
                         cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2,
                         cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                         cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_route, 1);
        }
        if (has_wide) {
            wide_head.init(cfg.num_classes, cfg.k_wide, h2, w2, M_tot, 3, 1, rng,
                           cfg.T_margin, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5,
                           cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                           cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_route, 1);
        }
        if (has_wide2) {
            wide2_head.init(cfg.num_classes, cfg.k_wide2, h2, w2, M_tot, 3, 1, rng,
                            cfg.T_margin, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5,
                            cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                            cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_route, 2);
        }
        if (has_pyr) {
            pyr_head.init(cfg.num_classes, cfg.k_pyr, pyr_use_m4 ? h4 : h2, pyr_use_m4 ? w4 : w2, M_tot, rng,
                          std::max(300, cfg.T_margin / 3), 128, cfg.spec_den, 128, 1, 4, 16,
                          cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_route);
        }

        joint_bias.assign(cfg.num_classes, 0);
        joint_bias_acc.assign(cfg.num_classes, 0);
        joint_swa_count = 0;
        joint_swa_equal_mode = false;
    }

    int forward(const Image& img, Workspace& ws, uint64_t sample_seed = 0,
                bool use_swa = false, int cutout_box = 0, uint64_t cutout_seed = 0) const {
        const int h1 = img.H / 2, w1 = img.W / 2;
        ws.m1.resize(h1, w1, M_tot);
        int ch_off = 0;
        for (const auto& bank : l1_banks) {
            bank.encode_to_pooled_map(img, ws.patch_buf, ws.m1, ch_off);
            ch_off += bank.M;
        }
        if (cutout_box > 0 && cutout_seed != 0) {
            FastRNG crng(cutout_seed);
            if (crng.next_u32() & 1U) apply_kleene_cutout(ws.m1, crng, cutout_box);
        }

        if (cfg.use_skip) skip_head.forward(ws.m1, ws.skip_c, use_swa);

        const bool is_tr = (sample_seed != 0);
        if (has_mid || has_d2 || has_k5) {
            const bool csa_m = has_mid && (mid_head.G_grid <= 256 && mid_head.n_blk >= 3 && mid_head.bank.max_included <= 80);
            const bool csa_d = has_d2  && (d2_head.G_grid <= 256  && d2_head.n_blk >= 3  && d2_head.bank.max_included <= 80);
            const bool csa_k = has_k5  && (k5_head.G_grid <= 256  && k5_head.n_blk >= 3  && k5_head.bank.max_included <= 80);
            if (csa_m || csa_d || csa_k) ws.bp1.build_stride1(ws.m1);
            if ((has_mid && !csa_m) || (has_d2 && !csa_d) || (has_k5 && !csa_k)) ws.p1.build_stride1(ws.m1);
            if (has_mid) {
                if (csa_m) mid_head.forward_csa(ws.m1, ws.bp1, ws.mid_c, is_tr ? (sample_seed ^ 0x1111ULL) : 0ULL, use_swa);
                else       mid_head.forward(ws.m1, ws.p1, ws.mid_c, is_tr ? (sample_seed ^ 0x1111ULL) : 0ULL, use_swa);
            }
            if (has_d2) {
                if (csa_d) d2_head.forward_csa(ws.m1, ws.bp1, ws.d2_c, is_tr ? (sample_seed ^ 0x2222ULL) : 0ULL, use_swa);
                else       d2_head.forward(ws.m1, ws.p1, ws.d2_c, is_tr ? (sample_seed ^ 0x2222ULL) : 0ULL, use_swa);
            }
            if (has_k5) {
                if (csa_k) k5_head.forward_csa(ws.m1, ws.bp1, ws.k5_c, is_tr ? (sample_seed ^ 0x3333ULL) : 0ULL, use_swa);
                else       k5_head.forward(ws.m1, ws.p1, ws.k5_c, is_tr ? (sample_seed ^ 0x3333ULL) : 0ULL, use_swa);
            }
        }
        if (has_wide || has_wide2 || has_pyr) {
            ternary_pool_2x2(ws.m1, ws.m2, 1);
            if (has_wide || has_wide2) {
                ws.p2.build_stride1(ws.m2);
                if (has_wide)  wide_head.forward(ws.m2, ws.p2, ws.wide_c, is_tr ? (sample_seed ^ 0x4444ULL) : 0ULL, use_swa);
                if (has_wide2) wide2_head.forward(ws.m2, ws.p2, ws.wide2_c, is_tr ? (sample_seed ^ 0x5555ULL) : 0ULL, use_swa);
            }
            if (has_pyr) {
                if (pyr_use_m4) {
                    ternary_pool_2x2(ws.m2, ws.m4, 1);
                    pyr_head.forward(ws.m4, ws.pyr_c, is_tr ? (sample_seed ^ 0x6666ULL) : 0ULL, use_swa);
                } else {
                    pyr_head.forward(ws.m2, ws.pyr_c, is_tr ? (sample_seed ^ 0x6666ULL) : 0ULL, use_swa);
                }
            }
        }

        ws.scores.resize(cfg.num_classes);
        int best_y = 0;
        for (int y = 0; y < cfg.num_classes; ++y) {
            int s = (use_swa && joint_swa_count > 0)
                  ? (joint_swa_equal_mode ? static_cast<int>(joint_bias_acc[y] / joint_swa_count)
                                          : static_cast<int>((joint_bias_acc[y] + 8) >> 4))
                  : joint_bias[y];
            if (cfg.use_skip) s += ws.skip_c.class_scores[y] * cfg.skip_scale;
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
        if (scores_out) {
            scores_out->resize(cfg.num_classes);
            for (int y = 0; y < cfg.num_classes; ++y) (*scores_out)[y] = tot[y];
        }
        return best_y;
    }

    // Combined-vote TR across Layer-1 Skip + Layer-2 heads (pure Tsetlin Type I/II + ±1 skip weights!)
    void backward_batch_tr(const Image* imgs, const Workspace* ws_arr, int bN, FastRNG& rng,
                           int T_comb, int comb_pct) {
        const int T_eff = std::max(500, T_comb > 0 ? T_comb : (cfg.T_margin * 5));
        const uint32_t p_den = static_cast<uint32_t>(2 * T_eff);
        std::vector<uint32_t> p_pos(bN, 0), p_neg(bN, 0);
        std::vector<int> neg_cls(bN, 0);
        const int blim = T_eff * 8;

        for (int b = 0; b < bN; ++b) {
            int tl = imgs[b].label;
            int vp = std::clamp(ws_arr[b].scores[tl], -T_eff, T_eff);
            p_pos[b] = static_cast<uint32_t>(T_eff - vp);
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
            int vn = std::clamp(ws_arr[b].scores[ny], -T_eff, T_eff);
            p_neg[b] = static_cast<uint32_t>(T_eff + vn);
            if (p_pos[b] > 0 && rng.bernoulli(p_pos[b], p_den)) joint_bias[tl] = std::clamp(joint_bias[tl] + 1, -blim, blim);
            if (p_neg[b] > 0 && rng.bernoulli(p_neg[b], p_den)) joint_bias[ny] = std::clamp(joint_bias[ny] - 1, -blim, blim);
        }

        std::vector<uint64_t> h_seeds(7);
        for (int h = 0; h < 7; ++h) h_seeds[h] = rng.next_u64();

        const int nth = std::min(omp_get_max_threads(), 7);
        #pragma omp parallel num_threads(nth)
        {
            std::vector<int8_t> tmp_p;
            #pragma omp for schedule(dynamic, 1)
            for (int h = 0; h < 7; ++h) {
                FastRNG hrng(h_seeds[h]);
                for (int b = 0; b < bN; ++b) {
                    const int* cs = (comb_pct > 0 && T_comb > 0) ? ws_arr[b].scores.data() : nullptr;
                    if (h == 0 && has_mid)        mid_head.backward_and_update(imgs[b].label, ws_arr[b].mid_c, hrng, cs, T_comb, comb_pct, &tmp_p);
                    else if (h == 1 && has_d2)    d2_head.backward_and_update(imgs[b].label, ws_arr[b].d2_c, hrng, cs, T_comb, comb_pct, &tmp_p);
                    else if (h == 2 && has_k5)    k5_head.backward_and_update(imgs[b].label, ws_arr[b].k5_c, hrng, cs, T_comb, comb_pct, &tmp_p);
                    else if (h == 3 && has_wide)  wide_head.backward_and_update(imgs[b].label, ws_arr[b].wide_c, hrng, cs, T_comb, comb_pct, &tmp_p);
                    else if (h == 4 && has_wide2) wide2_head.backward_and_update(imgs[b].label, ws_arr[b].wide2_c, hrng, cs, T_comb, comb_pct, &tmp_p);
                    else if (h == 5 && has_pyr)   pyr_head.backward_and_update(imgs[b].label, ws_arr[b].pyr_c, hrng, cs, T_comb, comb_pct);
                    else if (h == 6 && cfg.use_skip) {
                        if (p_pos[b] > 0) skip_head.update_tm_weights(imgs[b].label, true,  ws_arr[b].skip_c, p_pos[b], p_den, 128, hrng);
                        if (p_neg[b] > 0) skip_head.update_tm_weights(neg_cls[b],    false, ws_arr[b].skip_c, p_neg[b], p_den, 128, hrng);
                    }
                }
            }
        }
    }

    // Pure Tsetlin-Faithful ±1 Stochastic JR across Layer-1 Skip + Layer-2 heads (NO hinge margins!)
    void backward_batch_tm_jr(const Image* imgs, const Workspace* ws_arr, int bN, FastRNG& rng,
                              int T_jr, int w_max_lim) {
        const uint32_t p_den = static_cast<uint32_t>(std::max(2, 2 * T_jr));
        std::vector<uint32_t> p_pos(bN, 0), p_neg(bN, 0);
        std::vector<int> neg_cls(bN, 0);
        const int blim = T_jr * 8;

        for (int b = 0; b < bN; ++b) {
            int tl = imgs[b].label;
            int vp = std::clamp(ws_arr[b].scores[tl], -T_jr, T_jr);
            p_pos[b] = static_cast<uint32_t>(T_jr - vp);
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
            int vn = std::clamp(ws_arr[b].scores[ny], -T_jr, T_jr);
            p_neg[b] = static_cast<uint32_t>(T_jr + vn);
            if (p_pos[b] > 0 && rng.bernoulli(p_pos[b], p_den)) joint_bias[tl] = std::clamp(joint_bias[tl] + 1, -blim, blim);
            if (p_neg[b] > 0 && rng.bernoulli(p_neg[b], p_den)) joint_bias[ny] = std::clamp(joint_bias[ny] - 1, -blim, blim);
        }

        std::vector<uint64_t> h_seeds(7);
        for (int h = 0; h < 7; ++h) h_seeds[h] = rng.next_u64();

        const int nth = std::min(omp_get_max_threads(), 7);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
        for (int h = 0; h < 7; ++h) {
            FastRNG hrng(h_seeds[h]);
            for (int b = 0; b < bN; ++b) {
                auto step_head = [&](int y, bool is_pos, uint32_t pn) {
                    if (pn == 0) return;
                    if (h == 0 && has_mid)        mid_head.update_tm_weights(y, is_pos, ws_arr[b].mid_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 1 && has_d2)    d2_head.update_tm_weights(y, is_pos, ws_arr[b].d2_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 2 && has_k5)    k5_head.update_tm_weights(y, is_pos, ws_arr[b].k5_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 3 && has_wide)  wide_head.update_tm_weights(y, is_pos, ws_arr[b].wide_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 4 && has_wide2) wide2_head.update_tm_weights(y, is_pos, ws_arr[b].wide2_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 5 && has_pyr)   pyr_head.update_tm_weights(y, is_pos, ws_arr[b].pyr_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 6 && cfg.use_skip) skip_head.update_tm_weights(y, is_pos, ws_arr[b].skip_c, pn, p_den, w_max_lim, hrng);
                };
                step_head(imgs[b].label, true,  p_pos[b]);
                step_head(neg_cls[b],    false, p_neg[b]);
            }
        }
    }

    void accumulate_swa() {
        if (cfg.use_skip) skip_head.accumulate_swa();
        if (has_mid)   mid_head.accumulate_swa();
        if (has_d2)    d2_head.accumulate_swa();
        if (has_k5)    k5_head.accumulate_swa();
        if (has_wide)  wide_head.accumulate_swa();
        if (has_wide2) wide2_head.accumulate_swa();
        if (has_pyr)   pyr_head.accumulate_swa();
        if (joint_swa_equal_mode) {
            for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] += static_cast<int64_t>(joint_bias[y]);
        } else if (joint_swa_count == 0) {
            for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] = static_cast<int64_t>(joint_bias[y]) << 4;
        } else {
            for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] += (((static_cast<int64_t>(joint_bias[y]) << 4) - joint_bias_acc[y]) >> 3);
        }
        ++joint_swa_count;
    }

    void prepare_swa_weights() {
        if (cfg.use_skip) skip_head.prepare_swa_weights();
        if (has_mid)   mid_head.prepare_swa_weights();
        if (has_d2)    d2_head.prepare_swa_weights();
        if (has_k5)    k5_head.prepare_swa_weights();
        if (has_wide)  wide_head.prepare_swa_weights();
        if (has_wide2) wide2_head.prepare_swa_weights();
        if (has_pyr)   pyr_head.prepare_swa_weights();
    }

    void reset_swa(bool equal_weight = false) {
        if (cfg.use_skip) skip_head.reset_swa(equal_weight);
        if (has_mid)   mid_head.reset_swa(equal_weight);
        if (has_d2)    d2_head.reset_swa(equal_weight);
        if (has_k5)    k5_head.reset_swa(equal_weight);
        if (has_wide)  wide_head.reset_swa(equal_weight);
        if (has_wide2) wide2_head.reset_swa(equal_weight);
        if (has_pyr)   pyr_head.reset_swa(equal_weight);
        std::fill(joint_bias_acc.begin(), joint_bias_acc.end(), 0);
        joint_swa_count = 0;
        joint_swa_equal_mode = equal_weight;
    }

    void decay_weights(int div) {
        if (cfg.use_skip) skip_head.decay_weights(div);
        if (has_mid)   mid_head.decay_weights(div);
        if (has_d2)    d2_head.decay_weights(div);
        if (has_k5)    k5_head.decay_weights(div);
        if (has_wide)  wide_head.decay_weights(div);
        if (has_wide2) wide2_head.decay_weights(div);
        if (has_pyr)   pyr_head.decay_weights(div);
    }

    void set_drop(uint32_t d_num, uint32_t d_den) {
        if (has_mid)   { mid_head.drop_num = d_num;   mid_head.drop_den = d_den; }
        if (has_d2)    { d2_head.drop_num = d_num;    d2_head.drop_den = d_den; }
        if (has_k5)    { k5_head.drop_num = d_num;    k5_head.drop_den = d_den; }
        if (has_wide)  { wide_head.drop_num = d_num;  wide_head.drop_den = d_den; }
        if (has_wide2) { wide2_head.drop_num = d_num; wide2_head.drop_den = d_den; }
        if (has_pyr)   { pyr_head.drop_num = d_num;   pyr_head.drop_den = d_den; }
    }

    int total_clauses() const {
        return M_tot
             + (has_mid ? mid_head.K : 0) + (has_d2 ? d2_head.K : 0) + (has_k5 ? k5_head.K : 0)
             + (has_wide ? wide_head.K : 0) + (has_wide2 ? wide2_head.K : 0) + (has_pyr ? pyr_head.K : 0);
    }

    size_t compact_inference_bytes() const {
        size_t tot = cfg.use_skip ? skip_head.compact_inference_bytes() : 0;
        for (const auto& b : l1_banks) tot += b.compact_inference_bytes();
        if (has_mid)   tot += mid_head.compact_inference_bytes();
        if (has_d2)    tot += d2_head.compact_inference_bytes();
        if (has_k5)    tot += k5_head.compact_inference_bytes();
        if (has_wide)  tot += wide_head.compact_inference_bytes();
        if (has_wide2) tot += wide2_head.compact_inference_bytes();
        if (has_pyr)   tot += pyr_head.compact_inference_bytes();
        return tot;
    }
};

} // namespace utm
