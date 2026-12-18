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
#include "utm_rng.hpp"
#include "utm_tensor.hpp"
#include "utm_vision.hpp"
#include "utm_zca.hpp"

namespace utm {

struct Greedy2Config {
    int H = 32, W = 32, C = 3;
    int num_classes = 10;

    // Stage 0: Whitened Dense Ternary Encoder
    int nf3 = 12;          // 3x3 whitened eigen-filters (x2 polarity-split)
    int nf5 = 12;          // 5x5 whitened eigen-filters (x2 polarity-split)
    int tau_lo_q8 = 32;    // ~0.125 sigma
    int tau_hi_q8 = 175;   // ~0.68 sigma
    double eps_zca = 0.1;
    bool add_v0_branch = false; // false = 100% pure data-driven ZCA whitened (zero HOG!)

    // Layer-1 clause budget (distributed across 6 multi-scale heads on 32x32 / 16x16 / 8x8)
    int l1_clauses = 28000;
    int l1_T = 5200;

    // Greedy Layer-1 -> Layer-2 part extraction
    int l2_parts = 192;    // Number of top Layer-1 local part clauses extracted as ternary channels
    int l2_unk_band = 3;   // Score band below threshold mapped to Kleene unknown (0)
    bool l2_concat_l0 = false; // If true, concatenate 16x16 whitened L0 channels alongside L1 part channels

    // Layer-2 clause budget over 16x16 and 8x8 Layer-1 ternary part maps
    int l2_clauses = 28000;
    int l2_T = 5200;
    int l1_skip_num = 1;   // Skip weight ratio l1_skip_num / l1_skip_den when fusing L1 + L2
    int l1_skip_den = 1;

    // Shared Tsetlin hyperparameters
    int max_inc = 40;
    uint32_t spec_den = 128;
    int grade_cap = 4;
    int quad_cap = 6;
    int global_cap = 8;
    uint32_t drop_num = 1;
    uint32_t drop_den = 4;
    int neg_hard_pct = 75;
    int cutout_size = 6;
    bool dense_k5 = true;
    uint64_t seed = 42;
};

struct PartRef {
    int head_id = 0;   // 0=hires, 1=hires2, 2=mid (all from L1 whitened branch 0)
    int clause_k = 0;
    int8_t polarity = 1;
};

// Pure-Integer Greedy 2-Layer Whitened Ternary Tsetlin Machine:
//   Raw Image -> Whitened Polarity-Split Ternary Map (32x32xC_w) + Kleene 2x2 OR-Pool
//   -> Layer 1 Multi-Scale Local Part Clauses (Combined TR + Pure Tsetlin ±1 JR)
//   -> Extract Top M_part Layer-1 Spatial Fire Maps as Kleene Trits + 2x2 Kleene OR-Pool
//   -> Layer 2 Spatial Part-Combination Clauses + Layer-1 Skip Vote (Pure Tsetlin ±1 JR).
struct Greedy2LayerTM {
    Greedy2Config cfg;
    WhitenedDenseEncoder enc;
    int l0_C = 64;

    // Layer-1 heads (branch 0 = pure whitened; optional branch 1 = View 0 if add_v0_branch)
    ConvPatchHeadTM l1_hires, l1_hires2, l1_mid, l1_coarse, l1_wide;
    FlatPyrHeadTM   l1_pyr;
    ConvPatchHeadTM v0_hires, v0_hires2, v0_mid, v0_coarse, v0_wide;
    FlatPyrHeadTM   v0_pyr;
    std::vector<int32_t> l1_bias;
    std::vector<int64_t> l1_bias_acc;
    int l1_swa_count = 0;
    bool l1_swa_eq = false;

    // Selected Layer-1 local part clauses feeding Layer 2
    std::vector<PartRef> part_refs;
    int l2_in_C = 0;
    bool l2_pyr_use_m4 = false;

    // Layer-2 heads (over 16x16 x l2_in_C and Kleene 2x2 OR-pooled 8x8 x l2_in_C)
    ConvPatchHeadTM l2_mid, l2_d2, l2_k5, l2_wide, l2_wide2;
    FlatPyrHeadTM   l2_pyr;
    std::vector<int32_t> l2_bias;
    std::vector<int64_t> l2_bias_acc;
    int l2_swa_count = 0;
    bool l2_swa_eq = false;

    struct Workspace {
        VisionScratch vsc;
        TernaryMap m1, m2, m4;
        ChannelPlane p1, p2, p4;
        BitChannelPlane bp1, bp2;
        ConvPatchHeadTM::ForwardCache h1_c, h2_c, m_c, c_c, w_c;
        FlatPyrHeadTM::ForwardCache p_c;

        // Optional V0 branch scratch
        TernaryMap vm1, vm2, vm4;
        ChannelPlane vp1, vp2, vp4;
        BitChannelPlane vbp1, vbp2;
        ConvPatchHeadTM::ForwardCache vh1_c, vh2_c, vm_c, vc_c, vw_c;
        FlatPyrHeadTM::ForwardCache vp_c;

        // Layer-2 part maps & caches
        TernaryMap pmap16, pmap8, pmap4;
        ChannelPlane pp16, pp8;
        BitChannelPlane pbp16;
        ConvPatchHeadTM::ForwardCache l2m_c, l2d_c, l2k_c, l2w_c, l2w2_c;
        FlatPyrHeadTM::ForwardCache l2p_c;

        std::vector<int> l1_scores;
        std::vector<int> l2_scores;
        std::vector<int> total_scores;
    };

    static void split_6heads(int k_tot, int n_cls, int& kh, int& kh2, int& km, int& kc, int& kw, int& kp) {
        double r = static_cast<double>(k_tot) / 14000.0;
        kh  = std::max(n_cls * 2, static_cast<int>(2800 * r));
        kh2 = std::max(n_cls * 2, static_cast<int>(2800 * r));
        km  = std::max(n_cls * 2, static_cast<int>(2800 * r));
        kc  = std::max(n_cls * 2, static_cast<int>(2400 * r));
        kw  = std::max(n_cls * 2, static_cast<int>(1600 * r));
        kp  = std::max(n_cls * 2, static_cast<int>(1600 * r));
    }

    void init_l1(const Greedy2Config& c, const std::vector<Image>& imgs, const std::vector<int>& train_indices) {
        cfg = c;
        FastRNG rng(cfg.seed);
        enc.fit(imgs, train_indices, cfg.nf3, cfg.nf5, cfg.tau_lo_q8, cfg.tau_hi_q8, cfg.eps_zca, rng);
        l0_C = enc.C_out;

        const int h1 = cfg.H, w1 = cfg.W;
        const int h2 = h1 / 2, w2 = w1 / 2;
        const int h4 = h2 / 2, w4 = w2 / 2;
        const int ck = cfg.dense_k5 ? 5 : 3;
        const int cd = cfg.dense_k5 ? 1 : 2;

        int k_main = cfg.add_v0_branch ? (cfg.l1_clauses * 50 / 100) : cfg.l1_clauses;
        int t_main = cfg.add_v0_branch ? (cfg.l1_T * 50 / 100) : cfg.l1_T;
        int kh, kh2, km, kc, kw, kp;
        split_6heads(k_main, cfg.num_classes, kh, kh2, km, kc, kw, kp);

        l1_hires.init(cfg.num_classes, kh, h1, w1, l0_C, 3, 2, rng, t_main, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, true, 1);
        l1_hires2.init(cfg.num_classes, kh2, h1, w1, l0_C, 3, 2, rng, t_main, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, true, 2);
        l1_mid.init(cfg.num_classes, km, h2, w2, l0_C, 3, 1, rng, t_main, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, true, 1);
        l1_coarse.init(cfg.num_classes, kc, h2, w2, l0_C, ck, 1, rng, t_main, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, true, cd);
        l1_wide.init(cfg.num_classes, kw, h4, w4, l0_C, ck, 1, rng, t_main, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, true, cd);
        l1_pyr.init(cfg.num_classes, kp, h4, w4, l0_C, rng, std::max(300, t_main / 3), 128, cfg.spec_den, 128, 1, 4, 16, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, true);

        if (cfg.add_v0_branch) {
            int k_v0 = cfg.l1_clauses - k_main;
            int t_v0 = cfg.l1_T - t_main;
            int v0_C = universal_vision_channels(cfg.C);
            split_6heads(k_v0, cfg.num_classes, kh, kh2, km, kc, kw, kp);
            v0_hires.init(cfg.num_classes, kh, h1, w1, v0_C, 3, 2, rng, t_v0, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, true, 1);
            v0_hires2.init(cfg.num_classes, kh2, h1, w1, v0_C, 3, 2, rng, t_v0, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, true, 2);
            v0_mid.init(cfg.num_classes, km, h2, w2, v0_C, 3, 1, rng, t_v0, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, true, 1);
            v0_coarse.init(cfg.num_classes, kc, h2, w2, v0_C, ck, 1, rng, t_v0, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, true, cd);
            v0_wide.init(cfg.num_classes, kw, h4, w4, v0_C, ck, 1, rng, t_v0, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, true, cd);
            v0_pyr.init(cfg.num_classes, kp, h4, w4, v0_C, rng, std::max(300, t_v0 / 3), 128, cfg.spec_den, 128, 1, 4, 16, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, true);
        }

        l1_bias.assign(cfg.num_classes, 0);
        l1_bias_acc.assign(cfg.num_classes, 0);
        l1_swa_count = 0;
        l1_swa_eq = false;
    }

    int forward_l1(const Image& img, Workspace& ws, uint64_t sample_seed, bool use_swa,
                   int cutout_box = 0, uint64_t cutout_seed = 0) const {
        enc.encode(img, ws.m1);
        if (cutout_box > 0 && cutout_seed != 0) {
            FastRNG crng(cutout_seed);
            if (crng.next_u32() & 1U) apply_kleene_cutout(ws.m1, crng, cutout_box);
        }
        const bool is_tr = (sample_seed != 0);
        ws.bp1.build_stride2(ws.m1);
        l1_hires.forward_csa(ws.m1, ws.bp1, ws.h1_c,  is_tr ? (sample_seed ^ 0x1111ULL) : 0ULL, use_swa);
        l1_hires2.forward_csa(ws.m1, ws.bp1, ws.h2_c, is_tr ? (sample_seed ^ 0x2222ULL) : 0ULL, use_swa);

        enc.pool_2x2_kleene(ws.m1, ws.m2);
        ws.bp2.build_stride1(ws.m2);
        l1_mid.forward_csa(ws.m2, ws.bp2, ws.m_c,    is_tr ? (sample_seed ^ 0x3333ULL) : 0ULL, use_swa);
        l1_coarse.forward_csa(ws.m2, ws.bp2, ws.c_c, is_tr ? (sample_seed ^ 0x4444ULL) : 0ULL, use_swa);

        enc.pool_2x2_kleene(ws.m2, ws.m4);
        ws.p4.build_stride1(ws.m4);
        l1_wide.forward(ws.m4, ws.p4, ws.w_c, is_tr ? (sample_seed ^ 0x5555ULL) : 0ULL, use_swa);
        l1_pyr.forward(ws.m4, ws.p_c, is_tr ? (sample_seed ^ 0x6666ULL) : 0ULL, use_swa);

        if (cfg.add_v0_branch) {
            encode_vision_dispatch(img, ws.vm1, ws.vsc, 0, false);
            if (cutout_box > 0 && cutout_seed != 0) {
                FastRNG crng(cutout_seed);
                if (crng.next_u32() & 1U) apply_kleene_cutout(ws.vm1, crng, cutout_box);
            }
            ws.vbp1.build_stride2(ws.vm1);
            v0_hires.forward_csa(ws.vm1, ws.vbp1, ws.vh1_c,  is_tr ? (sample_seed ^ 0x7111ULL) : 0ULL, use_swa);
            v0_hires2.forward_csa(ws.vm1, ws.vbp1, ws.vh2_c, is_tr ? (sample_seed ^ 0x7222ULL) : 0ULL, use_swa);
            ternary_pool_2x2(ws.vm1, ws.vm2, 1);
            ws.vbp2.build_stride1(ws.vm2);
            v0_mid.forward_csa(ws.vm2, ws.vbp2, ws.vm_c,    is_tr ? (sample_seed ^ 0x7333ULL) : 0ULL, use_swa);
            v0_coarse.forward_csa(ws.vm2, ws.vbp2, ws.vc_c, is_tr ? (sample_seed ^ 0x7444ULL) : 0ULL, use_swa);
            ternary_pool_2x2(ws.vm2, ws.vm4, 1);
            ws.vp4.build_stride1(ws.vm4);
            v0_wide.forward(ws.vm4, ws.vp4, ws.vw_c, is_tr ? (sample_seed ^ 0x7555ULL) : 0ULL, use_swa);
            v0_pyr.forward(ws.vm4, ws.vp_c, is_tr ? (sample_seed ^ 0x7666ULL) : 0ULL, use_swa);
        }

        ws.l1_scores.resize(cfg.num_classes);
        int best_y = 0;
        for (int y = 0; y < cfg.num_classes; ++y) {
            int s = (use_swa && l1_swa_count > 0)
                  ? (l1_swa_eq ? static_cast<int>(l1_bias_acc[y] / l1_swa_count) : static_cast<int>((l1_bias_acc[y] + 8) >> 4))
                  : l1_bias[y];
            s += ws.h1_c.class_scores[y] + ws.h2_c.class_scores[y]
               + ws.m_c.class_scores[y]  + ws.c_c.class_scores[y]
               + ws.w_c.class_scores[y]  + ws.p_c.class_scores[y] * 3;
            if (cfg.add_v0_branch) {
                s += ws.vh1_c.class_scores[y] + ws.vh2_c.class_scores[y]
                   + ws.vm_c.class_scores[y]  + ws.vc_c.class_scores[y]
                   + ws.vw_c.class_scores[y]  + ws.vp_c.class_scores[y] * 3;
            }
            ws.l1_scores[y] = s;
            if (s > ws.l1_scores[best_y]) best_y = y;
        }
        return best_y;
    }

    void backward_l1_tr(const Image* imgs, const Workspace* ws_arr, int bN, FastRNG& rng, int T_comb, int comb_pct) {
        const int T_eff = std::max(500, T_comb > 0 ? T_comb : cfg.l1_T * 5);
        const uint32_t p_den = static_cast<uint32_t>(2 * T_eff);
        for (int b = 0; b < bN; ++b) {
            int tl = imgs[b].label;
            int vp = std::clamp(ws_arr[b].l1_scores[tl], -T_eff, T_eff);
            uint32_t pp = static_cast<uint32_t>(T_eff - vp);
            int hw = (tl + 1) % cfg.num_classes, hs = -2000000000;
            for (int y = 0; y < cfg.num_classes; ++y)
                if (y != tl && ws_arr[b].l1_scores[y] > hs) { hs = ws_arr[b].l1_scores[y]; hw = y; }
            int vn = std::clamp(ws_arr[b].l1_scores[hw], -T_eff, T_eff);
            uint32_t pn = static_cast<uint32_t>(T_eff + vn);
            if (pp > 0 && rng.bernoulli(pp, p_den)) l1_bias[tl] = std::clamp(l1_bias[tl] + 1, -T_eff * 8, T_eff * 8);
            if (pn > 0 && rng.bernoulli(pn, p_den)) l1_bias[hw] = std::clamp(l1_bias[hw] - 1, -T_eff * 8, T_eff * 8);
        }
        const int total_h = cfg.add_v0_branch ? 12 : 6;
        std::vector<uint64_t> hs(total_h);
        for (int i = 0; i < total_h; ++i) hs[i] = rng.next_u64();
        const int nth = std::min(omp_get_max_threads(), total_h);
        #pragma omp parallel num_threads(nth)
        {
            std::vector<int8_t> tmp;
            #pragma omp for schedule(dynamic, 1)
            for (int h = 0; h < total_h; ++h) {
                FastRNG hrng(hs[h]);
                for (int b = 0; b < bN; ++b) {
                    const int* cs = (comb_pct > 0 && T_comb > 0) ? ws_arr[b].l1_scores.data() : nullptr;
                    int tl = imgs[b].label;
                    if (h == 0)       l1_hires.backward_and_update(tl, ws_arr[b].h1_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 1)  l1_hires2.backward_and_update(tl, ws_arr[b].h2_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 2)  l1_mid.backward_and_update(tl, ws_arr[b].m_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 3)  l1_coarse.backward_and_update(tl, ws_arr[b].c_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 4)  l1_wide.backward_and_update(tl, ws_arr[b].w_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 5)  l1_pyr.backward_and_update(tl, ws_arr[b].p_c, hrng, cs, T_comb, comb_pct);
                    else if (h == 6)  v0_hires.backward_and_update(tl, ws_arr[b].vh1_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 7)  v0_hires2.backward_and_update(tl, ws_arr[b].vh2_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 8)  v0_mid.backward_and_update(tl, ws_arr[b].vm_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 9)  v0_coarse.backward_and_update(tl, ws_arr[b].vc_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 10) v0_wide.backward_and_update(tl, ws_arr[b].vw_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 11) v0_pyr.backward_and_update(tl, ws_arr[b].vp_c, hrng, cs, T_comb, comb_pct);
                }
            }
        }
    }

    // Pure Tsetlin ±1 Stochastic JR for Layer 1
    void backward_l1_tm_jr(const Image* imgs, const Workspace* ws_arr, int bN, FastRNG& rng, int T_jr, int w_max_lim) {
        const uint32_t p_den = static_cast<uint32_t>(std::max(2, 2 * T_jr));
        std::vector<uint32_t> p_pos(bN, 0), p_neg(bN, 0);
        std::vector<int> neg_cls(bN, 0);
        for (int b = 0; b < bN; ++b) {
            int tl = imgs[b].label;
            p_pos[b] = static_cast<uint32_t>(T_jr - std::clamp(ws_arr[b].l1_scores[tl], -T_jr, T_jr));
            int hw = (tl + 1) % cfg.num_classes, hs = -2000000000;
            for (int y = 0; y < cfg.num_classes; ++y)
                if (y != tl && ws_arr[b].l1_scores[y] > hs) { hs = ws_arr[b].l1_scores[y]; hw = y; }
            int ny = hw;
            if (static_cast<int>(rng.bounded(100)) >= cfg.neg_hard_pct) {
                int r = static_cast<int>(rng.bounded(static_cast<uint32_t>(cfg.num_classes - 1)));
                ny = (r >= tl) ? (r + 1) : r;
            }
            neg_cls[b] = ny;
            p_neg[b] = static_cast<uint32_t>(T_jr + std::clamp(ws_arr[b].l1_scores[ny], -T_jr, T_jr));
            if (p_pos[b] > 0 && rng.bernoulli(p_pos[b], p_den)) l1_bias[tl] = std::clamp(l1_bias[tl] + 1, -T_jr * 8, T_jr * 8);
            if (p_neg[b] > 0 && rng.bernoulli(p_neg[b], p_den)) l1_bias[ny] = std::clamp(l1_bias[ny] - 1, -T_jr * 8, T_jr * 8);
        }
        const int total_h = cfg.add_v0_branch ? 12 : 6;
        std::vector<uint64_t> hs(total_h);
        for (int i = 0; i < total_h; ++i) hs[i] = rng.next_u64();
        const int nth = std::min(omp_get_max_threads(), total_h);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
        for (int h = 0; h < total_h; ++h) {
            FastRNG hrng(hs[h]);
            for (int b = 0; b < bN; ++b) {
                auto step = [&](int y, bool ip, uint32_t pn) {
                    if (pn == 0) return;
                    if (h == 0)       l1_hires.update_tm_weights(y, ip, ws_arr[b].h1_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 1)  l1_hires2.update_tm_weights(y, ip, ws_arr[b].h2_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 2)  l1_mid.update_tm_weights(y, ip, ws_arr[b].m_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 3)  l1_coarse.update_tm_weights(y, ip, ws_arr[b].c_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 4)  l1_wide.update_tm_weights(y, ip, ws_arr[b].w_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 5)  l1_pyr.update_tm_weights(y, ip, ws_arr[b].p_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 6)  v0_hires.update_tm_weights(y, ip, ws_arr[b].vh1_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 7)  v0_hires2.update_tm_weights(y, ip, ws_arr[b].vh2_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 8)  v0_mid.update_tm_weights(y, ip, ws_arr[b].vm_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 9)  v0_coarse.update_tm_weights(y, ip, ws_arr[b].vc_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 10) v0_wide.update_tm_weights(y, ip, ws_arr[b].vw_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 11) v0_pyr.update_tm_weights(y, ip, ws_arr[b].vp_c, pn, p_den, w_max_lim, hrng);
                };
                step(imgs[b].label, true,  p_pos[b]);
                step(neg_cls[b],    false, p_neg[b]);
            }
        }
    }

    // Freeze Layer 1, select top discriminative local part clauses across classes, and initialize Layer 2!
    void freeze_l1_and_init_l2() {
        prepare_l1_swa();
        part_refs.clear();

        // Collect (importance, PartRef) per class from hires, hires2, mid (and v0_hires/v0_mid if enabled)
        std::vector<std::vector<std::pair<int64_t, PartRef>>> by_cls(cfg.num_classes);
        auto scan_head = [&](const ConvPatchHeadTM& hd, int hid) {
            const int16_t* wp = (!hd.W_swa.empty()) ? hd.W_swa.data() : hd.W.data();
            for (int k = 0; k < hd.K; ++k) {
                if (hd.bank.inc_count[k] < 6) continue;
                int oc = hd.owner_class[k];
                int64_t imp = 0;
                const int16_t* wb = wp + static_cast<size_t>(k) * ConvPatchHeadTM::Q_BINS * hd.C_PAD;
                for (int q = 0; q < ConvPatchHeadTM::Q_BINS; ++q) {
                    int v = wb[static_cast<size_t>(q) * hd.C_PAD + oc];
                    imp += std::abs(v);
                }
                by_cls[oc].push_back({imp, PartRef{hid, k, hd.owner_pol[k]}});
            }
        };
        scan_head(l1_hires, 0);
        scan_head(l1_hires2, 1);
        scan_head(l1_mid, 2);
        if (cfg.add_v0_branch) {
            scan_head(v0_hires, 3);
            scan_head(v0_mid, 4);
        }

        const int per_cls = std::max(2, cfg.l2_parts / cfg.num_classes);
        for (int y = 0; y < cfg.num_classes; ++y) {
            auto& vec = by_cls[y];
            std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            int take = std::min(per_cls, static_cast<int>(vec.size()));
            for (int i = 0; i < take; ++i) part_refs.push_back(vec[i].second);
        }
        // Pad to even channel count for ConvPatchHeadTM half-major layout
        if (part_refs.size() & 1U) part_refs.pop_back();

        l2_in_C = static_cast<int>(part_refs.size()) + (cfg.l2_concat_l0 ? l0_C : 0);
        const int h1 = cfg.H / 2, w1 = cfg.W / 2;   // 16x16
        const int h2 = h1 / 2, w2 = w1 / 2;         // 8x8
        const int h4 = std::max(1, h2 / 2), w4 = std::max(1, w2 / 2);
        l2_pyr_use_m4 = ((h2 * w2 + 21) * l2_in_C >= 32000);

        FastRNG rng(cfg.seed + 7777ULL);
        double r = static_cast<double>(cfg.l2_clauses) / 28000.0;
        int km  = std::max(cfg.num_classes * 2, static_cast<int>(7000 * r));
        int kd2 = std::max(cfg.num_classes * 2, static_cast<int>(6000 * r));
        int kk5 = std::max(cfg.num_classes * 2, static_cast<int>(6000 * r));
        int kw  = std::max(cfg.num_classes * 2, static_cast<int>(4000 * r));
        int kw2 = std::max(cfg.num_classes * 2, static_cast<int>(3000 * r));
        int kp  = std::max(cfg.num_classes * 2, static_cast<int>(2000 * r));

        // Subspace routing disabled when all L2 channels are L1 parts so clauses freely combine any two parts!
        const bool sub_r = cfg.l2_concat_l0;
        l2_mid.init(cfg.num_classes, km, h1, w1, l2_in_C, 3, 1, rng, cfg.l2_T, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_r, 1);
        l2_d2.init(cfg.num_classes, kd2, h1, w1, l2_in_C, 3, 1, rng, cfg.l2_T, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_r, 2);
        l2_k5.init(cfg.num_classes, kk5, h1, w1, l2_in_C, 5, 1, rng, cfg.l2_T, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_r, 1);
        l2_wide.init(cfg.num_classes, kw, h2, w2, l2_in_C, 3, 1, rng, cfg.l2_T, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_r, 1);
        l2_wide2.init(cfg.num_classes, kw2, h2, w2, l2_in_C, 3, 1, rng, cfg.l2_T, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_r, 2);
        l2_pyr.init(cfg.num_classes, kp, l2_pyr_use_m4 ? h4 : h2, l2_pyr_use_m4 ? w4 : w2, l2_in_C, rng, std::max(300, cfg.l2_T / 3), 128, cfg.spec_den, 128, 1, 4, 16, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, sub_r);

        l2_bias.assign(cfg.num_classes, 0);
        l2_bias_acc.assign(cfg.num_classes, 0);
        l2_swa_count = 0;
        l2_swa_eq = false;
        std::cout << "  [Greedy L1->L2] extracted " << part_refs.size() << " L1 local part clauses -> L2 in_C="
                  << l2_in_C << " (16x16 + Kleene 2x2 OR-pooled 8x8)\n" << std::flush;
    }

    // Build 16x16 x l2_in_C spatial Kleene ternary part map from Layer-1 caches + exact Kleene 2x2 OR-pool to 8x8!
    void build_l2_part_map(Workspace& ws, int cutout_box = 0, uint64_t cutout_seed = 0) const {
        const int H16 = cfg.H / 2, W16 = cfg.W / 2;
        ws.pmap16.resize(H16, W16, l2_in_C);
        std::fill(ws.pmap16.data.begin(), ws.pmap16.data.end(), int8_t{-1});

        const int M = static_cast<int>(part_refs.size());
        uint64_t pos_m[4], lo_m[4];
        for (int m = 0; m < M; ++m) {
            const PartRef& pr = part_refs[m];
            const ConvPatchHeadTM* hd = nullptr;
            const ConvPatchHeadTM::ForwardCache* fc = nullptr;
            if (pr.head_id == 0)      { hd = &l1_hires;  fc = &ws.h1_c; }
            else if (pr.head_id == 1) { hd = &l1_hires2; fc = &ws.h2_c; }
            else if (pr.head_id == 2) { hd = &l1_mid;    fc = &ws.m_c; }
            else if (pr.head_id == 3) { hd = &v0_hires;  fc = &ws.vh1_c; }
            else                      { hd = &v0_mid;    fc = &ws.vm_c; }

            hd->bank.eval_clause_csa_trit_masks(pr.clause_k, fc->bit_pair.data(), hd->valid_masks64,
                                                cfg.l2_unk_band, pos_m, lo_m);
            const int oH = hd->oH, oW = hd->oW;
            const int y_off = (H16 - oH) / 2;
            const int x_off = (W16 - oW) / 2;
            for (int oy = 0; oy < oH; ++oy) {
                int ty = oy + y_off;
                if (ty < 0 || ty >= H16) continue;
                for (int ox = 0; ox < oW; ++ox) {
                    int tx = ox + x_off;
                    if (tx < 0 || tx >= W16) continue;
                    int g = (hd->stride == 1) ? (oy * hd->sW + (hd->sx + ox)) : (oy * hd->sW + ox);
                    uint64_t bit = 1ULL << (g & 63);
                    int w = g >> 6;
                    int8_t tr = (pos_m[w] & bit) ? int8_t{1} : ((lo_m[w] & bit) ? int8_t{0} : int8_t{-1});
                    ws.pmap16.pixel_ptr(ty, tx)[m] = tr;
                }
            }
        }
        if (cfg.l2_concat_l0) {
            for (int y = 0; y < H16; ++y) {
                for (int x = 0; x < W16; ++x) {
                    const int8_t* src = ws.m2.pixel_ptr(y, x);
                    int8_t* dst = ws.pmap16.pixel_ptr(y, x) + M;
                    std::copy(src, src + l0_C, dst);
                }
            }
        }
        if (cutout_box > 0 && cutout_seed != 0) {
            FastRNG crng(cutout_seed);
            if (crng.next_u32() & 1U) apply_kleene_cutout(ws.pmap16, crng, cutout_box);
        }

        // Exact Kleene 2x2 OR-pooling (max in {-1, 0, +1}) for L1 part channels!
        const int H8 = H16 / 2, W8 = W16 / 2;
        ws.pmap8.resize(H8, W8, l2_in_C);
        for (int by = 0; by < H8; ++by) {
            int y0 = by * 2, y1 = y0 + 1;
            for (int bx = 0; bx < W8; ++bx) {
                int x0 = bx * 2, x1 = x0 + 1;
                const int8_t* p00 = ws.pmap16.pixel_ptr(y0, x0);
                const int8_t* p01 = ws.pmap16.pixel_ptr(y0, x1);
                const int8_t* p10 = ws.pmap16.pixel_ptr(y1, x0);
                const int8_t* p11 = ws.pmap16.pixel_ptr(y1, x1);
                int8_t* dst = ws.pmap8.pixel_ptr(by, bx);
                for (int c = 0; c < M; ++c) dst[c] = std::max({p00[c], p01[c], p10[c], p11[c]});
                for (int c = M; c < l2_in_C; ++c) {
                    int s = p00[c] + p01[c] + p10[c] + p11[c];
                    dst[c] = (s >= 1) ? int8_t{1} : ((s <= -1) ? int8_t{-1} : int8_t{0});
                }
            }
        }
    }

    int forward_full(const Image& img, Workspace& ws, uint64_t l2_seed, bool use_l2_swa,
                     int l2_cutout = 0, uint64_t l2_cseed = 0) const {
        // Frozen Layer 1 always uses SWA eval weights (no L1 dropout)
        forward_l1(img, ws, 0ULL, l1_swa_count > 0, 0, 0ULL);
        build_l2_part_map(ws, l2_cutout, l2_cseed);

        const bool is_tr = (l2_seed != 0);
        ws.pbp16.build_stride1(ws.pmap16);
        l2_mid.forward_csa(ws.pmap16, ws.pbp16, ws.l2m_c, is_tr ? (l2_seed ^ 0xA111ULL) : 0ULL, use_l2_swa);
        l2_d2.forward_csa(ws.pmap16, ws.pbp16, ws.l2d_c,  is_tr ? (l2_seed ^ 0xA222ULL) : 0ULL, use_l2_swa);
        l2_k5.forward_csa(ws.pmap16, ws.pbp16, ws.l2k_c,  is_tr ? (l2_seed ^ 0xA333ULL) : 0ULL, use_l2_swa);

        ws.pp8.build_stride1(ws.pmap8);
        l2_wide.forward(ws.pmap8, ws.pp8, ws.l2w_c,   is_tr ? (l2_seed ^ 0xA444ULL) : 0ULL, use_l2_swa);
        l2_wide2.forward(ws.pmap8, ws.pp8, ws.l2w2_c, is_tr ? (l2_seed ^ 0xA555ULL) : 0ULL, use_l2_swa);
        if (l2_pyr_use_m4) {
            ternary_pool_2x2(ws.pmap8, ws.pmap4, 1);
            l2_pyr.forward(ws.pmap4, ws.l2p_c, is_tr ? (l2_seed ^ 0xA666ULL) : 0ULL, use_l2_swa);
        } else {
            l2_pyr.forward(ws.pmap8, ws.l2p_c, is_tr ? (l2_seed ^ 0xA666ULL) : 0ULL, use_l2_swa);
        }

        ws.l2_scores.resize(cfg.num_classes);
        ws.total_scores.resize(cfg.num_classes);
        int best_y = 0;
        for (int y = 0; y < cfg.num_classes; ++y) {
            int b2 = (use_l2_swa && l2_swa_count > 0)
                   ? (l2_swa_eq ? static_cast<int>(l2_bias_acc[y] / l2_swa_count) : static_cast<int>((l2_bias_acc[y] + 8) >> 4))
                   : l2_bias[y];
            int s2 = b2 + ws.l2m_c.class_scores[y] + ws.l2d_c.class_scores[y] + ws.l2k_c.class_scores[y]
                        + ws.l2w_c.class_scores[y] + ws.l2w2_c.class_scores[y] + ws.l2p_c.class_scores[y] * 3;
            ws.l2_scores[y] = s2;
            int tot = (ws.l1_scores[y] * cfg.l1_skip_num) / std::max(1, cfg.l1_skip_den) + s2;
            ws.total_scores[y] = tot;
            if (tot > ws.total_scores[best_y]) best_y = y;
        }
        return best_y;
    }

    void backward_l2_tr(const Image* imgs, const Workspace* ws_arr, int bN, FastRNG& rng, int T_comb, int comb_pct) {
        const int T_eff = std::max(500, T_comb > 0 ? T_comb : cfg.l2_T * 5);
        const uint32_t p_den = static_cast<uint32_t>(2 * T_eff);
        for (int b = 0; b < bN; ++b) {
            int tl = imgs[b].label;
            uint32_t pp = static_cast<uint32_t>(T_eff - std::clamp(ws_arr[b].total_scores[tl], -T_eff, T_eff));
            int hw = (tl + 1) % cfg.num_classes, hs = -2000000000;
            for (int y = 0; y < cfg.num_classes; ++y)
                if (y != tl && ws_arr[b].total_scores[y] > hs) { hs = ws_arr[b].total_scores[y]; hw = y; }
            uint32_t pn = static_cast<uint32_t>(T_eff + std::clamp(ws_arr[b].total_scores[hw], -T_eff, T_eff));
            if (pp > 0 && rng.bernoulli(pp, p_den)) l2_bias[tl] = std::clamp(l2_bias[tl] + 1, -T_eff * 8, T_eff * 8);
            if (pn > 0 && rng.bernoulli(pn, p_den)) l2_bias[hw] = std::clamp(l2_bias[hw] - 1, -T_eff * 8, T_eff * 8);
        }
        std::vector<uint64_t> hs(6);
        for (int i = 0; i < 6; ++i) hs[i] = rng.next_u64();
        const int nth = std::min(omp_get_max_threads(), 6);
        #pragma omp parallel num_threads(nth)
        {
            std::vector<int8_t> tmp;
            #pragma omp for schedule(dynamic, 1)
            for (int h = 0; h < 6; ++h) {
                FastRNG hrng(hs[h]);
                for (int b = 0; b < bN; ++b) {
                    // Use joint (L1 Skip + L2) score for combined-vote TR so L2 covers L1's mistakes!
                    const int* cs = (comb_pct > 0 && T_comb > 0) ? ws_arr[b].total_scores.data() : nullptr;
                    int tl = imgs[b].label;
                    if (h == 0)      l2_mid.backward_and_update(tl, ws_arr[b].l2m_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 1) l2_d2.backward_and_update(tl, ws_arr[b].l2d_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 2) l2_k5.backward_and_update(tl, ws_arr[b].l2k_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 3) l2_wide.backward_and_update(tl, ws_arr[b].l2w_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else if (h == 4) l2_wide2.backward_and_update(tl, ws_arr[b].l2w2_c, hrng, cs, T_comb, comb_pct, &tmp);
                    else             l2_pyr.backward_and_update(tl, ws_arr[b].l2p_c, hrng, cs, T_comb, comb_pct);
                }
            }
        }
    }

    // Pure Tsetlin ±1 Stochastic JR on Layer-2 weights driven by joint (L1 Skip + L2) vote
    void backward_l2_tm_jr(const Image* imgs, const Workspace* ws_arr, int bN, FastRNG& rng, int T_jr, int w_max_lim) {
        const uint32_t p_den = static_cast<uint32_t>(std::max(2, 2 * T_jr));
        std::vector<uint32_t> p_pos(bN, 0), p_neg(bN, 0);
        std::vector<int> neg_cls(bN, 0);
        for (int b = 0; b < bN; ++b) {
            int tl = imgs[b].label;
            p_pos[b] = static_cast<uint32_t>(T_jr - std::clamp(ws_arr[b].total_scores[tl], -T_jr, T_jr));
            int hw = (tl + 1) % cfg.num_classes, hs = -2000000000;
            for (int y = 0; y < cfg.num_classes; ++y)
                if (y != tl && ws_arr[b].total_scores[y] > hs) { hs = ws_arr[b].total_scores[y]; hw = y; }
            int ny = hw;
            if (static_cast<int>(rng.bounded(100)) >= cfg.neg_hard_pct) {
                int r = static_cast<int>(rng.bounded(static_cast<uint32_t>(cfg.num_classes - 1)));
                ny = (r >= tl) ? (r + 1) : r;
            }
            neg_cls[b] = ny;
            p_neg[b] = static_cast<uint32_t>(T_jr + std::clamp(ws_arr[b].total_scores[ny], -T_jr, T_jr));
            if (p_pos[b] > 0 && rng.bernoulli(p_pos[b], p_den)) l2_bias[tl] = std::clamp(l2_bias[tl] + 1, -T_jr * 8, T_jr * 8);
            if (p_neg[b] > 0 && rng.bernoulli(p_neg[b], p_den)) l2_bias[ny] = std::clamp(l2_bias[ny] - 1, -T_jr * 8, T_jr * 8);
        }
        std::vector<uint64_t> hs(6);
        for (int i = 0; i < 6; ++i) hs[i] = rng.next_u64();
        const int nth = std::min(omp_get_max_threads(), 6);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
        for (int h = 0; h < 6; ++h) {
            FastRNG hrng(hs[h]);
            for (int b = 0; b < bN; ++b) {
                auto step = [&](int y, bool ip, uint32_t pn) {
                    if (pn == 0) return;
                    if (h == 0)      l2_mid.update_tm_weights(y, ip, ws_arr[b].l2m_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 1) l2_d2.update_tm_weights(y, ip, ws_arr[b].l2d_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 2) l2_k5.update_tm_weights(y, ip, ws_arr[b].l2k_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 3) l2_wide.update_tm_weights(y, ip, ws_arr[b].l2w_c, pn, p_den, w_max_lim, hrng);
                    else if (h == 4) l2_wide2.update_tm_weights(y, ip, ws_arr[b].l2w2_c, pn, p_den, w_max_lim, hrng);
                    else             l2_pyr.update_tm_weights(y, ip, ws_arr[b].l2p_c, pn, p_den, w_max_lim, hrng);
                };
                step(imgs[b].label, true,  p_pos[b]);
                step(neg_cls[b],    false, p_neg[b]);
            }
        }
    }

    int forward_tta(const Image& img, Workspace& ws, bool use_l2, bool use_swa, int tta_views,
                    bool allow_flip, bool zero_border, std::vector<int32_t>* scores_out = nullptr,
                    std::vector<int32_t>* l2_only_out = nullptr) const {
        std::vector<int> tot(cfg.num_classes, 0), tot_l2(cfg.num_classes, 0);
        auto add_v = [&](const Image& v, int w) {
            if (use_l2) {
                forward_full(v, ws, 0, use_swa);
                for (int y = 0; y < cfg.num_classes; ++y) {
                    tot[y]    += w * ws.total_scores[y];
                    tot_l2[y] += w * ws.l2_scores[y];
                }
            } else {
                forward_l1(v, ws, 0, use_swa);
                for (int y = 0; y < cfg.num_classes; ++y) tot[y] += w * ws.l1_scores[y];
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
        if (l2_only_out) { l2_only_out->resize(cfg.num_classes); for (int y = 0; y < cfg.num_classes; ++y) (*l2_only_out)[y] = tot_l2[y]; }
        return best_y;
    }

    void accumulate_l1_swa() {
        l1_hires.accumulate_swa(); l1_hires2.accumulate_swa(); l1_mid.accumulate_swa();
        l1_coarse.accumulate_swa(); l1_wide.accumulate_swa(); l1_pyr.accumulate_swa();
        if (cfg.add_v0_branch) {
            v0_hires.accumulate_swa(); v0_hires2.accumulate_swa(); v0_mid.accumulate_swa();
            v0_coarse.accumulate_swa(); v0_wide.accumulate_swa(); v0_pyr.accumulate_swa();
        }
        if (l1_swa_eq) for (int y = 0; y < cfg.num_classes; ++y) l1_bias_acc[y] += l1_bias[y];
        else if (l1_swa_count == 0) for (int y = 0; y < cfg.num_classes; ++y) l1_bias_acc[y] = static_cast<int64_t>(l1_bias[y]) << 4;
        else for (int y = 0; y < cfg.num_classes; ++y) l1_bias_acc[y] += (((static_cast<int64_t>(l1_bias[y]) << 4) - l1_bias_acc[y]) >> 3);
        ++l1_swa_count;
    }
    void prepare_l1_swa() {
        l1_hires.prepare_swa_weights(); l1_hires2.prepare_swa_weights(); l1_mid.prepare_swa_weights();
        l1_coarse.prepare_swa_weights(); l1_wide.prepare_swa_weights(); l1_pyr.prepare_swa_weights();
        if (cfg.add_v0_branch) {
            v0_hires.prepare_swa_weights(); v0_hires2.prepare_swa_weights(); v0_mid.prepare_swa_weights();
            v0_coarse.prepare_swa_weights(); v0_wide.prepare_swa_weights(); v0_pyr.prepare_swa_weights();
        }
    }
    void reset_l1_swa(bool eq) {
        l1_hires.reset_swa(eq); l1_hires2.reset_swa(eq); l1_mid.reset_swa(eq);
        l1_coarse.reset_swa(eq); l1_wide.reset_swa(eq); l1_pyr.reset_swa(eq);
        if (cfg.add_v0_branch) {
            v0_hires.reset_swa(eq); v0_hires2.reset_swa(eq); v0_mid.reset_swa(eq);
            v0_coarse.reset_swa(eq); v0_wide.reset_swa(eq); v0_pyr.reset_swa(eq);
        }
        std::fill(l1_bias_acc.begin(), l1_bias_acc.end(), 0);
        l1_swa_count = 0; l1_swa_eq = eq;
    }
    void decay_l1_weights(int div) {
        l1_hires.decay_weights(div); l1_hires2.decay_weights(div); l1_mid.decay_weights(div);
        l1_coarse.decay_weights(div); l1_wide.decay_weights(div); l1_pyr.decay_weights(div);
        if (cfg.add_v0_branch) {
            v0_hires.decay_weights(div); v0_hires2.decay_weights(div); v0_mid.decay_weights(div);
            v0_coarse.decay_weights(div); v0_wide.decay_weights(div); v0_pyr.decay_weights(div);
        }
    }
    void set_l1_drop(uint32_t dn, uint32_t dd) {
        l1_hires.drop_num = dn; l1_hires.drop_den = dd; l1_hires2.drop_num = dn; l1_hires2.drop_den = dd;
        l1_mid.drop_num = dn; l1_mid.drop_den = dd; l1_coarse.drop_num = dn; l1_coarse.drop_den = dd;
        l1_wide.drop_num = dn; l1_wide.drop_den = dd; l1_pyr.drop_num = dn; l1_pyr.drop_den = dd;
        if (cfg.add_v0_branch) {
            v0_hires.drop_num = dn; v0_hires.drop_den = dd; v0_hires2.drop_num = dn; v0_hires2.drop_den = dd;
            v0_mid.drop_num = dn; v0_mid.drop_den = dd; v0_coarse.drop_num = dn; v0_coarse.drop_den = dd;
            v0_wide.drop_num = dn; v0_wide.drop_den = dd; v0_pyr.drop_num = dn; v0_pyr.drop_den = dd;
        }
    }

    void accumulate_l2_swa() {
        l2_mid.accumulate_swa(); l2_d2.accumulate_swa(); l2_k5.accumulate_swa();
        l2_wide.accumulate_swa(); l2_wide2.accumulate_swa(); l2_pyr.accumulate_swa();
        if (l2_swa_eq) for (int y = 0; y < cfg.num_classes; ++y) l2_bias_acc[y] += l2_bias[y];
        else if (l2_swa_count == 0) for (int y = 0; y < cfg.num_classes; ++y) l2_bias_acc[y] = static_cast<int64_t>(l2_bias[y]) << 4;
        else for (int y = 0; y < cfg.num_classes; ++y) l2_bias_acc[y] += (((static_cast<int64_t>(l2_bias[y]) << 4) - l2_bias_acc[y]) >> 3);
        ++l2_swa_count;
    }
    void prepare_l2_swa() {
        l2_mid.prepare_swa_weights(); l2_d2.prepare_swa_weights(); l2_k5.prepare_swa_weights();
        l2_wide.prepare_swa_weights(); l2_wide2.prepare_swa_weights(); l2_pyr.prepare_swa_weights();
    }
    void reset_l2_swa(bool eq) {
        l2_mid.reset_swa(eq); l2_d2.reset_swa(eq); l2_k5.reset_swa(eq);
        l2_wide.reset_swa(eq); l2_wide2.reset_swa(eq); l2_pyr.reset_swa(eq);
        std::fill(l2_bias_acc.begin(), l2_bias_acc.end(), 0);
        l2_swa_count = 0; l2_swa_eq = eq;
    }
    void decay_l2_weights(int div) {
        l2_mid.decay_weights(div); l2_d2.decay_weights(div); l2_k5.decay_weights(div);
        l2_wide.decay_weights(div); l2_wide2.decay_weights(div); l2_pyr.decay_weights(div);
    }
    void set_l2_drop(uint32_t dn, uint32_t dd) {
        l2_mid.drop_num = dn; l2_mid.drop_den = dd; l2_d2.drop_num = dn; l2_d2.drop_den = dd;
        l2_k5.drop_num = dn; l2_k5.drop_den = dd; l2_wide.drop_num = dn; l2_wide.drop_den = dd;
        l2_wide2.drop_num = dn; l2_wide2.drop_den = dd; l2_pyr.drop_num = dn; l2_pyr.drop_den = dd;
    }

    size_t l1_compact_bytes() const {
        size_t s = enc.compact_inference_bytes()
                 + l1_hires.compact_inference_bytes() + l1_hires2.compact_inference_bytes()
                 + l1_mid.compact_inference_bytes() + l1_coarse.compact_inference_bytes()
                 + l1_wide.compact_inference_bytes() + l1_pyr.compact_inference_bytes();
        if (cfg.add_v0_branch) {
            s += v0_hires.compact_inference_bytes() + v0_hires2.compact_inference_bytes()
               + v0_mid.compact_inference_bytes() + v0_coarse.compact_inference_bytes()
               + v0_wide.compact_inference_bytes() + v0_pyr.compact_inference_bytes();
        }
        return s;
    }
    size_t l2_compact_bytes() const {
        return l2_mid.compact_inference_bytes() + l2_d2.compact_inference_bytes()
             + l2_k5.compact_inference_bytes() + l2_wide.compact_inference_bytes()
             + l2_wide2.compact_inference_bytes() + l2_pyr.compact_inference_bytes();
    }
};

} // namespace utm
