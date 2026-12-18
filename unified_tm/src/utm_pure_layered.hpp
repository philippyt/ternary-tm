#pragma once
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>
#include "utm_conv_head.hpp"
#include "utm_layered_model.hpp"
#include "utm_pure_l1.hpp"
#include "utm_rng.hpp"
#include "utm_tensor.hpp"
#include "utm_vision.hpp"

namespace utm {

struct PureLayeredConfig {
    int H = 32, W = 32, C = 3;
    int num_classes = 10;

    // Layer-1 Pure-Tsetlin Competitive Patch Banks (ZERO k-means, ZERO PCA eigen-filters)
    int l1_p1 = 4, l1_m1 = 128;
    int l1_p2 = 6, l1_m2 = 0;      // Optional second scale (e.g. P=6 M=64 -> +128ch)
    bool dual_tau = true;          // 2-level fine+strong ZCA trits (96 trits for P=4)
    int tau1_q8 = 55;              // Fine ZCA dead-zone (~0.21 sigma)
    int tau2_q8 = 185;             // Strong ZCA dead-zone (~0.72 sigma)
    double eps_zca = 0.1;
    int l1_mis_pen = 1;            // Exact ternary Kleene inner product (mat - mis)
    int l1_max_inc = 56;           // Literal budget for 96-trit dual_tau (or 36 for 48-trit)
    int l1_iters = 400000;
    int l1_pos_pct = 15;           // Balanced sparse +1 target (~15% +1 / 38% ⊥ / 47% -1)
    int l1_neg_pct = 47;

    // Layer-2 Multi-Scale CSA Clause Budgets (total K=28,000 matches [NON-TM K-MEANS REF] exactly!)
    int k_mid   = 7000;
    int k_d2    = 6000;
    int k_k5    = 6000;
    int k_wide  = 4000;
    int k_wide2 = 3000;
    int k_pyr   = 2000;

    bool use_skip = false;
    int skip_shift = 2;            // Right-shift skip votes so skip matches L2 scale cleanly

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
    int cutout_size = 3;
    bool use_subspace_routing = true;
    uint64_t seed = 42;
};

// 100% Pure Tsetlin Layered Architecture (Goal 1):
// Fixed train-only ZCA whitening -> PureTMCompetitiveL1 (pure TA Type I feedback, polarity twins)
// -> Calibrated Kleene 2x2 OR-pool (16x16) + Non-saturating 8x8 pool
// -> Layer-2 Multi-Scale CSA Tsetlin Clauses (+ optional 21-bin pure-TM Skip)
// -> Pure Tsetlin ±1 Stochastic JR + Train-only Class-Mean Centring.
struct PureTMLayeredModel {
    PureLayeredConfig cfg;
    PureTMCompetitiveL1 l1_b1;
    PureTMCompetitiveL1 l1_b2;
    bool has_b2 = false;
    int C_map = 0;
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

    // Train-only class-mean centring offset (computed strictly on train split!)
    std::vector<int32_t> train_mean_offset;
    bool has_train_centring = false;

    struct Workspace {
        std::vector<TernaryPatch128> pbuf1, pbuf2;
        TernaryMap t1, t2, m1, m2, m4;
        ChannelPlane p1, p2;
        BitChannelPlane bp1;
        Layer1SkipHead::ForwardCache skip_c;
        ConvPatchHeadTM::ForwardCache mid_c, d2_c, k5_c, wide_c, wide2_c;
        FlatPyrHeadTM::ForwardCache pyr_c;
        std::vector<int> scores;
    };

    static void pool_2x2_nonsat(const TernaryMap& in, TernaryMap& out) {
        const int oH = std::max(1, in.H / 2), oW = std::max(1, in.W / 2), C = in.C;
        out.resize(oH, oW, C);
        for (int by = 0; by < oH; ++by) {
            int y0 = by * 2, y1 = std::min(in.H - 1, y0 + 1);
            for (int bx = 0; bx < oW; ++bx) {
                int x0 = bx * 2, x1 = std::min(in.W - 1, x0 + 1);
                const int8_t* p00 = in.pixel_ptr(y0, x0);
                const int8_t* p01 = in.pixel_ptr(y0, x1);
                const int8_t* p10 = in.pixel_ptr(y1, x0);
                const int8_t* p11 = in.pixel_ptr(y1, x1);
                int8_t* dst = out.pixel_ptr(by, bx);
                for (int c = 0; c < C; ++c) {
                    int cp = (p00[c] > 0) + (p01[c] > 0) + (p10[c] > 0) + (p11[c] > 0);
                    int cu = (p00[c] == 0) + (p01[c] == 0) + (p10[c] == 0) + (p11[c] == 0);
                    if (cp >= 2) dst[c] = 1;
                    else if (cp == 1 || cu >= 2) dst[c] = 0;
                    else dst[c] = -1;
                }
            }
        }
    }

    void encode_l1_16x16(const Image& img, Workspace& ws) const {
        if (!has_b2) {
            l1_b1.encode_to_16x16(img, ws.pbuf1, ws.m1);
            return;
        }
        l1_b1.encode_to_16x16(img, ws.pbuf1, ws.t1);
        l1_b2.encode_to_16x16(img, ws.pbuf2, ws.t2);
        const int H2 = ws.t1.H, W2 = ws.t1.W;
        ws.m1.resize(H2, W2, C_map);
        const int c1 = ws.t1.C, c2 = ws.t2.C;
        for (int y = 0; y < H2; ++y) {
            for (int x = 0; x < W2; ++x) {
                int8_t* dst = ws.m1.pixel_ptr(y, x);
                std::copy_n(ws.t1.pixel_ptr(y, x), c1, dst);
                std::copy_n(ws.t2.pixel_ptr(y, x), c2, dst + c1);
            }
        }
    }

    void fit_layer1_and_init(const PureLayeredConfig& c, const std::vector<Image>& imgs,
                             const std::vector<int>& train_indices) {
        cfg = c;
        FastRNG rng(cfg.seed);

        has_b2 = (cfg.l1_m2 > 0);
        l1_b1.fit_unsupervised(imgs, train_indices, cfg.l1_m1, cfg.l1_p1, true,
                               cfg.tau1_q8, cfg.eps_zca, cfg.l1_mis_pen, cfg.l1_max_inc,
                               cfg.l1_iters, cfg.l1_pos_pct, cfg.l1_neg_pct, true, rng,
                               cfg.dual_tau, cfg.tau2_q8, true);
        C_map = l1_b1.C_out;
        if (has_b2) {
            int max_inc2 = std::min(48, std::max(cfg.l1_max_inc, (cfg.l1_p2 * cfg.l1_p2 * cfg.C) / 2));
            l1_b2.fit_unsupervised(imgs, train_indices, cfg.l1_m2, cfg.l1_p2, true,
                                   cfg.tau1_q8 + 15, cfg.eps_zca, cfg.l1_mis_pen, max_inc2,
                                   cfg.l1_iters, cfg.l1_pos_pct, cfg.l1_neg_pct, true, rng,
                                   false, cfg.tau2_q8, false);
            C_map += l1_b2.C_out;
        }

        // Audit trit distribution on 1,000 train images (mandatory pre-L2 collapse check!)
        int64_t tp = 0, tu = 0, tn = 0;
        std::vector<int64_t> cp(C_map, 0), ct(C_map, 0);
        const int n_aud = std::min<int>(static_cast<int>(train_indices.size()), 1000);
        #pragma omp parallel
        {
            Workspace lws;
            int64_t lp = 0, lu = 0, ln = 0;
            std::vector<int64_t> lcp(C_map, 0), lct(C_map, 0);
            #pragma omp for schedule(static)
            for (int i = 0; i < n_aud; ++i) {
                encode_l1_16x16(imgs[train_indices[i]], lws);
                for (int y = 0; y < lws.m1.H; ++y) {
                    for (int x = 0; x < lws.m1.W; ++x) {
                        const int8_t* px = lws.m1.pixel_ptr(y, x);
                        for (int ch = 0; ch < C_map; ++ch) {
                            ++lct[ch];
                            if (px[ch] > 0) { ++lp; ++lcp[ch]; }
                            else if (px[ch] < 0) ++ln;
                            else ++lu;
                        }
                    }
                }
            }
            #pragma omp critical
            {
                tp += lp; tu += lu; tn += ln;
                for (int ch = 0; ch < C_map; ++ch) { cp[ch] += lcp[ch]; ct[ch] += lct[ch]; }
            }
        }
        double tot = static_cast<double>(std::max<int64_t>(1, tp + tu + tn));
        double mn_p = 100.0, mx_p = 0.0;
        for (int ch = 0; ch < C_map; ++ch) {
            double pp = 100.0 * cp[ch] / std::max<int64_t>(1, ct[ch]);
            if (pp < mn_p) mn_p = pp;
            if (pp > mx_p) mx_p = pp;
        }
        std::cout << "  [L1 Trit Gate] C_map=" << C_map
                  << " | (-1 / 0=unk / +1) = " << std::fixed << std::setprecision(1)
                  << (100.0 * tn / tot) << "% / " << (100.0 * tu / tot) << "% / " << (100.0 * tp / tot)
                  << "% | ch +1 min/max = " << mn_p << "% / " << mx_p << "%\n" << std::flush;

        const int h1 = cfg.H / 2, w1 = cfg.W / 2;
        const int h2 = h1 / 2, w2 = w1 / 2;
        const int h4 = std::max(1, h2 / 2), w4 = std::max(1, w2 / 2);

        if (cfg.use_skip) skip_head.init(cfg.num_classes, C_map, 128);
        has_mid   = (cfg.k_mid > 0);
        has_d2    = (cfg.k_d2 > 0);
        has_k5    = (cfg.k_k5 > 0);
        has_wide  = (cfg.k_wide > 0);
        has_wide2 = (cfg.k_wide2 > 0);
        has_pyr   = (cfg.k_pyr > 0);
        pyr_use_m4 = ((h2 * w2 + 21) * C_map >= 32000);
        const bool sub_route = cfg.use_subspace_routing && has_b2;

        if (has_mid)   mid_head.init(cfg.num_classes, cfg.k_mid, h1, w1, C_map, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_route, 1);
        if (has_d2)    d2_head.init(cfg.num_classes, cfg.k_d2, h1, w1, C_map, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_route, 2);
        if (has_k5)    k5_head.init(cfg.num_classes, cfg.k_k5, h1, w1, C_map, 5, 1, rng, cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_route, 1);
        if (has_wide)  wide_head.init(cfg.num_classes, cfg.k_wide, h2, w2, C_map, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_route, 1);
        if (has_wide2) wide2_head.init(cfg.num_classes, cfg.k_wide2, h2, w2, C_map, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_route, 2);
        if (has_pyr) {
            pyr_head.init(cfg.num_classes, cfg.k_pyr, pyr_use_m4 ? h4 : h2, pyr_use_m4 ? w4 : w2, C_map, rng,
                          std::max(300, cfg.T_margin / 3), 128, cfg.spec_den, 128, 1, 4, 16,
                          cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_route);
        }

        joint_bias.assign(cfg.num_classes, 0);
        joint_bias_acc.assign(cfg.num_classes, 0);
        joint_swa_count = 0;
        joint_swa_equal_mode = false;
        train_mean_offset.assign(cfg.num_classes, 0);
        has_train_centring = false;
    }

    int total_l2_clauses() const {
        return (has_mid ? mid_head.K : 0) + (has_d2 ? d2_head.K : 0) + (has_k5 ? k5_head.K : 0)
             + (has_wide ? wide_head.K : 0) + (has_wide2 ? wide2_head.K : 0) + (has_pyr ? pyr_head.K : 0);
    }

    int total_clauses() const {
        return l1_b1.M + (has_b2 ? l1_b2.M : 0) + total_l2_clauses();
    }

    size_t compact_inference_bytes() const {
        size_t b = l1_b1.compact_inference_bytes() + (has_b2 ? l1_b2.compact_inference_bytes() : 0);
        if (cfg.use_skip) b += skip_head.compact_inference_bytes();
        if (has_mid) b += mid_head.compact_inference_bytes();
        if (has_d2) b += d2_head.compact_inference_bytes();
        if (has_k5) b += k5_head.compact_inference_bytes();
        if (has_wide) b += wide_head.compact_inference_bytes();
        if (has_wide2) b += wide2_head.compact_inference_bytes();
        if (has_pyr) b += pyr_head.compact_inference_bytes();
        return b;
    }

    int forward(const Image& img, Workspace& ws, uint64_t drop_seed, bool use_swa,
                int cutout_sz = 0, uint64_t cut_seed = 0, bool apply_centring = false) const {
        encode_l1_16x16(img, ws);
        if (cutout_sz > 0 && cut_seed != 0) {
            FastRNG crng(cut_seed);
            int max_y = std::max(1, ws.m1.H - cutout_sz + 1);
            int max_x = std::max(1, ws.m1.W - cutout_sz + 1);
            int cy = static_cast<int>(crng.bounded(static_cast<uint32_t>(max_y)));
            int cx = static_cast<int>(crng.bounded(static_cast<uint32_t>(max_x)));
            for (int y = cy; y < std::min(ws.m1.H, cy + cutout_sz); ++y)
                for (int x = cx; x < std::min(ws.m1.W, cx + cutout_sz); ++x)
                    std::fill_n(ws.m1.pixel_ptr(y, x), ws.m1.C, int8_t{0});
        }

        pool_2x2_nonsat(ws.m1, ws.m2);
        if (has_pyr && pyr_use_m4) pool_2x2_nonsat(ws.m2, ws.m4);

        if (cfg.use_skip) skip_head.forward(ws.m1, ws.skip_c, use_swa);

        const bool is_tr = (drop_seed != 0);
        if (has_mid || has_d2 || has_k5) {
            const bool csa_m = has_mid && (mid_head.G_grid <= 256 && mid_head.n_blk >= 3 && mid_head.bank.max_included <= 80);
            const bool csa_d = has_d2  && (d2_head.G_grid <= 256  && d2_head.n_blk >= 3  && d2_head.bank.max_included <= 80);
            const bool csa_k = has_k5  && (k5_head.G_grid <= 256  && k5_head.n_blk >= 3  && k5_head.bank.max_included <= 80);
            if (csa_m || csa_d || csa_k) ws.bp1.build_stride1(ws.m1);
            if ((has_mid && !csa_m) || (has_d2 && !csa_d) || (has_k5 && !csa_k)) ws.p1.build_stride1(ws.m1);
            if (has_mid) {
                if (csa_m) mid_head.forward_csa(ws.m1, ws.bp1, ws.mid_c, is_tr ? (drop_seed ^ 0x1111ULL) : 0ULL, use_swa);
                else       mid_head.forward(ws.m1, ws.p1, ws.mid_c, is_tr ? (drop_seed ^ 0x1111ULL) : 0ULL, use_swa);
            }
            if (has_d2) {
                if (csa_d) d2_head.forward_csa(ws.m1, ws.bp1, ws.d2_c, is_tr ? (drop_seed ^ 0x2222ULL) : 0ULL, use_swa);
                else       d2_head.forward(ws.m1, ws.p1, ws.d2_c, is_tr ? (drop_seed ^ 0x2222ULL) : 0ULL, use_swa);
            }
            if (has_k5) {
                if (csa_k) k5_head.forward_csa(ws.m1, ws.bp1, ws.k5_c, is_tr ? (drop_seed ^ 0x3333ULL) : 0ULL, use_swa);
                else       k5_head.forward(ws.m1, ws.p1, ws.k5_c, is_tr ? (drop_seed ^ 0x3333ULL) : 0ULL, use_swa);
            }
        }
        if (has_wide || has_wide2) {
            ws.p2.build_stride1(ws.m2);
            if (has_wide)  wide_head.forward(ws.m2, ws.p2, ws.wide_c, is_tr ? (drop_seed ^ 0x4444ULL) : 0ULL, use_swa);
            if (has_wide2) wide2_head.forward(ws.m2, ws.p2, ws.wide2_c, is_tr ? (drop_seed ^ 0x5555ULL) : 0ULL, use_swa);
        }
        if (has_pyr) pyr_head.forward(pyr_use_m4 ? ws.m4 : ws.m2, ws.pyr_c, is_tr ? (drop_seed ^ 0x6666ULL) : 0ULL, use_swa);

        ws.scores.assign(cfg.num_classes, 0);
        for (int y = 0; y < cfg.num_classes; ++y) {
            int s = 0;
            if (use_swa && joint_swa_count > 0)
                s = joint_swa_equal_mode ? static_cast<int>(joint_bias_acc[y] / joint_swa_count)
                                         : static_cast<int>((joint_bias_acc[y] + 8) >> 4);
            else
                s = joint_bias[y];
            if (cfg.use_skip) s += (ws.skip_c.class_scores[y] >> cfg.skip_shift);
            if (has_mid)      s += ws.mid_c.class_scores[y];
            if (has_d2)       s += ws.d2_c.class_scores[y];
            if (has_k5)       s += ws.k5_c.class_scores[y];
            if (has_wide)     s += ws.wide_c.class_scores[y];
            if (has_wide2)    s += ws.wide2_c.class_scores[y];
            if (has_pyr)      s += ws.pyr_c.class_scores[y] * 3;
            if (apply_centring && has_train_centring) s -= train_mean_offset[y];
            ws.scores[y] = s;
        }
        int best_y = 0;
        for (int y = 1; y < cfg.num_classes; ++y) if (ws.scores[y] > ws.scores[best_y]) best_y = y;
        return best_y;
    }

    int forward_tta(const Image& img, Workspace& ws, bool use_swa, int num_views,
                    bool allow_flip, bool zero_border, bool apply_centring = false,
                    std::vector<int32_t>* out_scores = nullptr) const {
        std::vector<int64_t> tot(cfg.num_classes, 0);
        auto add_v = [&](const Image& v, int w) {
            forward(v, ws, 0ULL, use_swa, 0, 0ULL, apply_centring);
            for (int y = 0; y < cfg.num_classes; ++y) tot[y] += static_cast<int64_t>(w) * ws.scores[y];
        };
        int base_w = (num_views >= 5) ? 2 : 1;
        add_v(img, base_w);
        if (num_views >= 2 && allow_flip) {
            Image fl = flip_horizontal(img);
            add_v(fl, base_w);
            if (num_views >= 6) {
                add_v(shift_image(img, -2, 0), 1); add_v(shift_image(img, +2, 0), 1);
                add_v(shift_image(fl, -2, 0), 1);  add_v(shift_image(fl, +2, 0), 1);
            }
            if (num_views >= 10) {
                add_v(shift_image(img, 0, -2), 1); add_v(shift_image(img, 0, +2), 1);
                add_v(shift_image(fl, 0, -2), 1);  add_v(shift_image(fl, 0, +2), 1);
            }
            if (num_views >= 14) {
                add_v(shift_image(img, +1, +1), 1); add_v(shift_image(fl, +1, +1), 1);
                add_v(affine_image_int(img, -5, 1060, 0, 0, 0, zero_border), 1);
                add_v(affine_image_int(img, +5, 1060, 0, 0, 0, zero_border), 1);
            }
        }
        if (out_scores) {
            out_scores->resize(cfg.num_classes);
            for (int y = 0; y < cfg.num_classes; ++y) (*out_scores)[y] = static_cast<int32_t>(tot[y]);
        }
        int best_y = 0;
        for (int y = 1; y < cfg.num_classes; ++y) if (tot[y] > tot[best_y]) best_y = y;
        return best_y;
    }

    // Compute class-mean score offset strictly on a subset of TRAIN images (zero val/test leakage!)
    void compute_train_centring(const std::vector<Image>& imgs, const std::vector<int>& train_indices,
                                bool use_swa, int max_samples = 5000) {
        if (use_swa) prepare_swa_weights();
        const int n_tr = static_cast<int>(train_indices.size());
        const int n_sub = std::min(n_tr, max_samples);
        const int stride = std::max(1, n_tr / n_sub);
        std::vector<int64_t> sum(cfg.num_classes, 0);
        int cnt = 0;
        #pragma omp parallel
        {
            Workspace lws;
            std::vector<int64_t> lsum(cfg.num_classes, 0);
            int lcnt = 0;
            #pragma omp for schedule(static)
            for (int k = 0; k < n_sub; ++k) {
                int idx = train_indices[(k * stride) % n_tr];
                forward(imgs[idx], lws, 0ULL, use_swa, 0, 0ULL, false);
                for (int y = 0; y < cfg.num_classes; ++y) lsum[y] += lws.scores[y];
                ++lcnt;
            }
            #pragma omp critical
            {
                for (int y = 0; y < cfg.num_classes; ++y) sum[y] += lsum[y];
                cnt += lcnt;
            }
        }
        int64_t grand = 0;
        for (int y = 0; y < cfg.num_classes; ++y) grand += sum[y];
        int64_t grand_mean = grand / std::max<int64_t>(1, static_cast<int64_t>(cnt) * cfg.num_classes);
        train_mean_offset.assign(cfg.num_classes, 0);
        for (int y = 0; y < cfg.num_classes; ++y) {
            train_mean_offset[y] = static_cast<int32_t>(sum[y] / std::max(1, cnt) - grand_mean);
        }
        has_train_centring = true;
    }

    void backward_batch_tr(const Image* batch_imgs, const Workspace* batch_ws, int B, FastRNG& master_rng,
                           int comb_T = 0, int comb_pct = 0) {
        const int T_eff = std::max(500, comb_T > 0 ? comb_T : (cfg.T_margin * 5));
        const uint32_t p_den = static_cast<uint32_t>(2 * T_eff);
        std::vector<uint32_t> p_pos(B, 0), p_neg(B, 0);
        std::vector<int> neg_cls(B, 0);
        const int blim = T_eff * 8;

        for (int b = 0; b < B; ++b) {
            int tl = batch_imgs[b].label;
            int vp = std::clamp(batch_ws[b].scores[tl], -T_eff, T_eff);
            p_pos[b] = static_cast<uint32_t>(T_eff - vp);
            int hw = (tl + 1) % cfg.num_classes, hs = -2000000000;
            for (int y = 0; y < cfg.num_classes; ++y)
                if (y != tl && batch_ws[b].scores[y] > hs) { hs = batch_ws[b].scores[y]; hw = y; }
            int ny = hw;
            if (static_cast<int>(master_rng.bounded(100U)) >= cfg.neg_hard_pct) {
                int r = static_cast<int>(master_rng.bounded(static_cast<uint32_t>(cfg.num_classes - 1)));
                ny = (r >= tl) ? (r + 1) : r;
            }
            neg_cls[b] = ny;
            int vn = std::clamp(batch_ws[b].scores[ny], -T_eff, T_eff);
            p_neg[b] = static_cast<uint32_t>(T_eff + vn);
            if (p_pos[b] > 0 && master_rng.bernoulli(p_pos[b], p_den)) joint_bias[tl] = std::clamp(joint_bias[tl] + 1, -blim, blim);
            if (p_neg[b] > 0 && master_rng.bernoulli(p_neg[b], p_den)) joint_bias[ny] = std::clamp(joint_bias[ny] - 1, -blim, blim);
        }

        std::vector<uint64_t> hseeds(7);
        for (int i = 0; i < 7; ++i) hseeds[i] = master_rng.next_u64() | 1ULL;
        const int nth = std::min(omp_get_max_threads(), 7);
        #pragma omp parallel num_threads(nth)
        {
            std::vector<int8_t> tmp_p;
            #pragma omp for schedule(dynamic, 1)
            for (int h = 0; h < 7; ++h) {
                FastRNG hr(hseeds[h]);
                for (int b = 0; b < B; ++b) {
                    const int* cs = (comb_pct > 0 && comb_T > 0) ? batch_ws[b].scores.data() : nullptr;
                    if (h == 0 && has_mid)        mid_head.backward_and_update(batch_imgs[b].label, batch_ws[b].mid_c, hr, cs, comb_T, comb_pct, &tmp_p);
                    else if (h == 1 && has_d2)    d2_head.backward_and_update(batch_imgs[b].label, batch_ws[b].d2_c, hr, cs, comb_T, comb_pct, &tmp_p);
                    else if (h == 2 && has_k5)    k5_head.backward_and_update(batch_imgs[b].label, batch_ws[b].k5_c, hr, cs, comb_T, comb_pct, &tmp_p);
                    else if (h == 3 && has_wide)  wide_head.backward_and_update(batch_imgs[b].label, batch_ws[b].wide_c, hr, cs, comb_T, comb_pct, &tmp_p);
                    else if (h == 4 && has_wide2) wide2_head.backward_and_update(batch_imgs[b].label, batch_ws[b].wide2_c, hr, cs, comb_T, comb_pct, &tmp_p);
                    else if (h == 5 && has_pyr)   pyr_head.backward_and_update(batch_imgs[b].label, batch_ws[b].pyr_c, hr, cs, comb_T, comb_pct);
                    else if (h == 6 && cfg.use_skip) {
                        if (p_pos[b] > 0) skip_head.update_tm_weights(batch_imgs[b].label, true,  batch_ws[b].skip_c, p_pos[b], p_den, 128, hr);
                        if (p_neg[b] > 0) skip_head.update_tm_weights(neg_cls[b],          false, batch_ws[b].skip_c, p_neg[b], p_den, 128, hr);
                    }
                }
            }
        }
    }

    // Pure Tsetlin ±1 Stochastic JR (zero margin/perceptron updates!)
    void backward_batch_tm_jr(const Image* batch_imgs, const Workspace* batch_ws, int B, FastRNG& master_rng,
                              int T_jr, int w_max_lim) {
        const uint32_t p_den = static_cast<uint32_t>(2 * std::max(1, T_jr));
        std::vector<int> neg_cls(B);
        std::vector<uint32_t> p_pos_vec(B), p_neg_vec(B);

        for (int b = 0; b < B; ++b) {
            const int tl = batch_imgs[b].label;
            const auto& sc = batch_ws[b].scores;
            int hard_y = (tl + 1) % cfg.num_classes, hard_s = -2000000000;
            for (int y = 0; y < cfg.num_classes; ++y)
                if (y != tl && sc[y] > hard_s) { hard_s = sc[y]; hard_y = y; }
            int ny = hard_y;
            if (static_cast<int>(master_rng.bounded(100U)) >= cfg.neg_hard_pct) {
                ny = static_cast<int>(master_rng.bounded(static_cast<uint32_t>(cfg.num_classes - 1)));
                if (ny >= tl) ++ny;
            }
            neg_cls[b] = ny;
            uint32_t pp = static_cast<uint32_t>(T_jr - std::clamp(sc[tl], -T_jr, T_jr));
            uint32_t pn = static_cast<uint32_t>(T_jr + std::clamp(sc[ny], -T_jr, T_jr));
            p_pos_vec[b] = pp;
            p_neg_vec[b] = pn;
            if (pp > 0 && master_rng.bounded(p_den) < pp) joint_bias[tl] += 1;
            if (pn > 0 && master_rng.bounded(p_den) < pn) joint_bias[ny] -= 1;
        }

        std::vector<uint64_t> hseeds(7);
        for (int i = 0; i < 7; ++i) hseeds[i] = master_rng.next_u64() | 1ULL;

        #pragma omp parallel sections
        {
            #pragma omp section
            if (has_mid) { FastRNG hr(hseeds[0]); for (int b = 0; b < B; ++b) { mid_head.update_tm_weights(batch_imgs[b].label, true, batch_ws[b].mid_c, p_pos_vec[b], p_den, w_max_lim, hr); mid_head.update_tm_weights(neg_cls[b], false, batch_ws[b].mid_c, p_neg_vec[b], p_den, w_max_lim, hr); } }
            #pragma omp section
            if (has_d2)  { FastRNG hr(hseeds[1]); for (int b = 0; b < B; ++b) { d2_head.update_tm_weights(batch_imgs[b].label, true, batch_ws[b].d2_c, p_pos_vec[b], p_den, w_max_lim, hr); d2_head.update_tm_weights(neg_cls[b], false, batch_ws[b].d2_c, p_neg_vec[b], p_den, w_max_lim, hr); } }
            #pragma omp section
            if (has_k5)  { FastRNG hr(hseeds[2]); for (int b = 0; b < B; ++b) { k5_head.update_tm_weights(batch_imgs[b].label, true, batch_ws[b].k5_c, p_pos_vec[b], p_den, w_max_lim, hr); k5_head.update_tm_weights(neg_cls[b], false, batch_ws[b].k5_c, p_neg_vec[b], p_den, w_max_lim, hr); } }
            #pragma omp section
            if (has_wide){ FastRNG hr(hseeds[3]); for (int b = 0; b < B; ++b) { wide_head.update_tm_weights(batch_imgs[b].label, true, batch_ws[b].wide_c, p_pos_vec[b], p_den, w_max_lim, hr); wide_head.update_tm_weights(neg_cls[b], false, batch_ws[b].wide_c, p_neg_vec[b], p_den, w_max_lim, hr); } }
            #pragma omp section
            if (has_wide2){ FastRNG hr(hseeds[4]); for (int b = 0; b < B; ++b) { wide2_head.update_tm_weights(batch_imgs[b].label, true, batch_ws[b].wide2_c, p_pos_vec[b], p_den, w_max_lim, hr); wide2_head.update_tm_weights(neg_cls[b], false, batch_ws[b].wide2_c, p_neg_vec[b], p_den, w_max_lim, hr); } }
            #pragma omp section
            if (has_pyr) { FastRNG hr(hseeds[5]); for (int b = 0; b < B; ++b) { pyr_head.update_tm_weights(batch_imgs[b].label, true, batch_ws[b].pyr_c, p_pos_vec[b], p_den, w_max_lim, hr); pyr_head.update_tm_weights(neg_cls[b], false, batch_ws[b].pyr_c, p_neg_vec[b], p_den, w_max_lim, hr); } }
            #pragma omp section
            if (cfg.use_skip) { FastRNG hr(hseeds[6]); for (int b = 0; b < B; ++b) { skip_head.update_tm_weights(batch_imgs[b].label, true, batch_ws[b].skip_c, p_pos_vec[b], p_den, w_max_lim, hr); skip_head.update_tm_weights(neg_cls[b], false, batch_ws[b].skip_c, p_neg_vec[b], p_den, w_max_lim, hr); } }
        }
    }

    void set_drop(uint32_t num, uint32_t den) {
        if (has_mid)   { mid_head.drop_num = num;   mid_head.drop_den = den; }
        if (has_d2)    { d2_head.drop_num = num;    d2_head.drop_den = den; }
        if (has_k5)    { k5_head.drop_num = num;    k5_head.drop_den = den; }
        if (has_wide)  { wide_head.drop_num = num;  wide_head.drop_den = den; }
        if (has_wide2) { wide2_head.drop_num = num; wide2_head.drop_den = den; }
        if (has_pyr)   { pyr_head.drop_num = num;   pyr_head.drop_den = den; }
    }

    void reset_swa(bool equal_weight) {
        if (cfg.use_skip) skip_head.reset_swa(equal_weight);
        if (has_mid) mid_head.reset_swa(equal_weight);
        if (has_d2) d2_head.reset_swa(equal_weight);
        if (has_k5) k5_head.reset_swa(equal_weight);
        if (has_wide) wide_head.reset_swa(equal_weight);
        if (has_wide2) wide2_head.reset_swa(equal_weight);
        if (has_pyr) pyr_head.reset_swa(equal_weight);
        std::fill(joint_bias_acc.begin(), joint_bias_acc.end(), 0);
        joint_swa_count = 0;
        joint_swa_equal_mode = equal_weight;
    }

    void accumulate_swa() {
        if (cfg.use_skip) skip_head.accumulate_swa();
        if (has_mid) mid_head.accumulate_swa();
        if (has_d2) d2_head.accumulate_swa();
        if (has_k5) k5_head.accumulate_swa();
        if (has_wide) wide_head.accumulate_swa();
        if (has_wide2) wide2_head.accumulate_swa();
        if (has_pyr) pyr_head.accumulate_swa();
        if (joint_swa_equal_mode) {
            for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] += joint_bias[y];
        } else if (joint_swa_count == 0) {
            for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] = static_cast<int64_t>(joint_bias[y]) << 4;
        } else {
            for (int y = 0; y < cfg.num_classes; ++y)
                joint_bias_acc[y] += (((static_cast<int64_t>(joint_bias[y]) << 4) - joint_bias_acc[y]) >> 3);
        }
        ++joint_swa_count;
    }

    void prepare_swa_weights() {
        if (cfg.use_skip) skip_head.prepare_swa_weights();
        if (has_mid) mid_head.prepare_swa_weights();
        if (has_d2) d2_head.prepare_swa_weights();
        if (has_k5) k5_head.prepare_swa_weights();
        if (has_wide) wide_head.prepare_swa_weights();
        if (has_wide2) wide2_head.prepare_swa_weights();
        if (has_pyr) pyr_head.prepare_swa_weights();
    }

    void decay_weights(int div) {
        if (cfg.use_skip) skip_head.decay_weights(div);
        if (has_mid) mid_head.decay_weights(div);
        if (has_d2) d2_head.decay_weights(div);
        if (has_k5) k5_head.decay_weights(div);
        if (has_wide) wide_head.decay_weights(div);
        if (has_wide2) wide2_head.decay_weights(div);
        if (has_pyr) pyr_head.decay_weights(div);
    }
};

} // namespace utm
