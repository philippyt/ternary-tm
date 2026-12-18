#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <istream>
#include <ostream>
#include <vector>
#include "utm_clause_bank.hpp"
#include "utm_rng.hpp"
#include "utm_tensor.hpp"

namespace utm {

// Channel-Half-Major AVX2 LUT Builder:
//   Patch vector layout [0 .. D_total):
//     [0 .. H_dim)              = Half 0 channels [0 .. C/2) across K_patch x K_patch
//     [H_dim .. H_dim + 6)      = 6 spatial location tags (shared by Half 0, Half 1, and Joint!)
//     [H_dim + 6 .. 2*H_dim + 6)= Half 1 channels [C/2 .. C) across K_patch x K_patch
//   This makes Shape-Only, Tone/Color-Only, and Joint subspaces ALL 100% AVX2-contiguous!
inline void compute_loc_tags(int oy, int ox, int oH, int oW, int8_t loc[6]) {
    loc[0] = (oy * 3 < oH) ? -1 : ((oy * 3 >= 2 * oH) ? 1 : 0);
    loc[1] = (oy * 2 < oH) ? -1 : 1;
    loc[2] = (ox * 3 < oW) ? -1 : ((ox * 3 >= 2 * oW) ? 1 : 0);
    loc[3] = (ox * 2 < oW) ? -1 : 1;
    bool is_border = (oy == 0 || oy == oH - 1 || ox == 0 || ox == oW - 1);
    bool is_center = (oy >= oH / 4 && oy < oH - oH / 4 && ox >= oW / 4 && ox < oW - oW / 4);
    loc[4] = is_border ? -1 : (is_center ? 1 : 0);
    loc[5] = (loc[1] == loc[3]) ? 1 : -1;
}

inline void build_halfmajor_avx2_lut(const TernaryMap& in_map,
                                     int K_patch, int stride, int dilation,
                                     int start_y, int start_x,
                                     int oH, int oW,
                                     std::vector<int8_t>& lut_out,
                                     int& stride32_out) {
    const int n_pos = oH * oW;
    const int C = in_map.C;
    const int C_half = C / 2;
    const int H_dim = K_patch * K_patch * C_half;
    const int D_total = 2 * H_dim + 6;
    stride32_out = (n_pos + 31) & ~31;
    lut_out.assign(static_cast<size_t>(2 * D_total) * stride32_out, 0);

    const int half_k = K_patch / 2;
    for (int oy = 0; oy < oH; ++oy) {
        int cy = start_y + oy * stride;
        for (int ox = 0; ox < oW; ++ox) {
            int cx = start_x + ox * stride;
            int p = oy * oW + ox;
            int pix_idx = 0;
            for (int dy = -half_k; dy <= half_k; ++dy) {
                int y = cy + dy * dilation;
                if (y < 0 || y >= in_map.H) {
                    pix_idx += K_patch;
                    continue;
                }
                for (int dx = -half_k; dx <= half_k; ++dx) {
                    int x = cx + dx * dilation;
                    if (x >= 0 && x < in_map.W) {
                        const int8_t* src = in_map.pixel_ptr(y, x);
                        const int base0 = pix_idx * C_half;
                        const int base1 = H_dim + 6 + pix_idx * C_half;
                        for (int c = 0; c < C_half; ++c) {
                            int8_t v0 = src[c];
                            if (v0 > 0) {
                                lut_out[static_cast<size_t>((base0 + c) << 1) * stride32_out + p] = 1;
                                lut_out[static_cast<size_t>(((base0 + c) << 1) | 1) * stride32_out + p] = -2;
                            } else if (v0 < 0) {
                                lut_out[static_cast<size_t>((base0 + c) << 1) * stride32_out + p] = -2;
                                lut_out[static_cast<size_t>(((base0 + c) << 1) | 1) * stride32_out + p] = 1;
                            }
                            int8_t v1 = src[C_half + c];
                            if (v1 > 0) {
                                lut_out[static_cast<size_t>((base1 + c) << 1) * stride32_out + p] = 1;
                                lut_out[static_cast<size_t>(((base1 + c) << 1) | 1) * stride32_out + p] = -2;
                            } else if (v1 < 0) {
                                lut_out[static_cast<size_t>((base1 + c) << 1) * stride32_out + p] = -2;
                                lut_out[static_cast<size_t>(((base1 + c) << 1) | 1) * stride32_out + p] = 1;
                            }
                        }
                    }
                    ++pix_idx;
                }
            }
            int8_t loc[6];
            compute_loc_tags(oy, ox, oH, oW, loc);
            for (int t = 0; t < 6; ++t) {
                int f = H_dim + t;
                if (loc[t] > 0) {
                    lut_out[static_cast<size_t>(f << 1) * stride32_out + p] = 1;
                    lut_out[static_cast<size_t>((f << 1) | 1) * stride32_out + p] = -2;
                } else if (loc[t] < 0) {
                    lut_out[static_cast<size_t>(f << 1) * stride32_out + p] = -2;
                    lut_out[static_cast<size_t>((f << 1) | 1) * stride32_out + p] = 1;
                }
            }
        }
    }
}

inline void extract_halfmajor_patch_i8(const TernaryMap& in_map, int K_patch, int dilation,
                                       int cy, int cx, int oy, int ox, int oH, int oW,
                                       int8_t* dst) {
    const int half_k = K_patch / 2;
    const int C = in_map.C;
    const int C_half = C / 2;
    const int H_dim = K_patch * K_patch * C_half;
    std::fill(dst, dst + 2 * H_dim + 6, int8_t{0});

    int pix_idx = 0;
    for (int dy = -half_k; dy <= half_k; ++dy) {
        int y = cy + dy * dilation;
        if (y < 0 || y >= in_map.H) { pix_idx += K_patch; continue; }
        for (int dx = -half_k; dx <= half_k; ++dx) {
            int x = cx + dx * dilation;
            if (x >= 0 && x < in_map.W) {
                const int8_t* src = in_map.pixel_ptr(y, x);
                std::copy(src, src + C_half, dst + pix_idx * C_half);
                std::copy(src + C_half, src + C, dst + H_dim + 6 + pix_idx * C_half);
            }
            ++pix_idx;
        }
    }
    int8_t loc[6];
    compute_loc_tags(oy, ox, oH, oW, loc);
    for (int t = 0; t < 6; ++t) dst[H_dim + t] = loc[t];
}

// Unified Multi-Scale Convolutional Patch-TM Head (ANY num_classes: 10 or 100!)
// Features: Dilated Receptive Fields (dilation=1,2), Internal Subspace Routing (30% Shape /
//           30% Tone-Color / 40% Joint), 12-Bin Spatial Pyramid, Native Drop-Clause, AVX2 Graded Kleene.
struct ConvPatchHeadTM {
    static constexpr int Q_BINS = 12; // 4 Quads + 3 Y-strips + 3 X-strips + Center + Global

    int num_classes = 10;
    int C_PAD = 16;
    int K = 0;
    int H_in = 0, W_in = 0, C_in = 0;
    int K_patch = 3, stride = 1, dilation = 1;
    int D_total = 0;

    int T_margin = 3000;
    int W_max = 128;
    int grade_cap = 4;
    int quad_cap = 6;
    int global_cap = 8;
    uint32_t drop_num = 1;
    uint32_t drop_den = 4;
    int neg_hard_pct = 75;

    TernaryClauseBank bank;
    std::vector<int16_t> W;      // [K * Q_BINS * C_PAD]
    std::vector<int32_t> bias;   // [num_classes]
    std::vector<int32_t> W_acc;
    std::vector<int64_t> bias_acc;
    int swa_count = 0;

    std::vector<int> owner_class;
    std::vector<int8_t> owner_pol;
    std::vector<std::vector<int>> class_clauses;
    std::vector<uint16_t> pos_quad_mask;

    void init(int n_cls, int num_clauses, int h_in, int w_in, int c_in,
              int k_patch, int strd, FastRNG& rng,
              int t_margin = 3000, int w_max = 128,
              uint32_t s_den = 128, int max_inc = 40,
              int abs_num = 1, int abs_den = 2,
              int gr_cap = 4, int q_cap = 6, int g_cap = 8,
              uint32_t d_num = 1, uint32_t d_den = 4, int nh_pct = 75,
              bool use_subspace_routing = true, int dil = 1) {
        num_classes = n_cls;
        C_PAD = (n_cls + 15) & ~15;
        K = num_clauses;
        H_in = h_in; W_in = w_in; C_in = c_in;
        K_patch = k_patch; stride = strd; dilation = std::max(1, dil);
        const int C_half = c_in / 2;
        const int H_dim = k_patch * k_patch * C_half;
        D_total = 2 * H_dim + 6;
        T_margin = t_margin; W_max = w_max;
        grade_cap = std::max(1, gr_cap);
        quad_cap = std::max(1, q_cap);
        global_cap = std::max(1, g_cap);
        drop_num = d_num; drop_den = d_den;
        neg_hard_pct = nh_pct;

        std::vector<int> sub_off(K, 0), sub_len(K, D_total);
        if (use_subspace_routing && C_half > 0) {
            for (int k = 0; k < K; ++k) {
                int bucket = (k / std::max(1, num_classes)) % 10;
                if (bucket < 3) {
                    sub_off[k] = 0;
                    sub_len[k] = H_dim + 6;
                } else if (bucket < 6) {
                    sub_off[k] = H_dim;
                    sub_len[k] = H_dim + 6;
                } else {
                    sub_off[k] = 0;
                    sub_len[k] = D_total;
                }
            }
        }
        bank.init(K, D_total, rng, s_den, max_inc, abs_num, abs_den, 12, &sub_off, &sub_len);

        const size_t w_sz = static_cast<size_t>(K) * Q_BINS * C_PAD;
        W.assign(w_sz, 0);
        bias.assign(num_classes, 0);
        W_acc.assign(w_sz, 0);
        bias_acc.assign(num_classes, 0);
        swa_count = 0;

        owner_class.resize(K);
        owner_pol.resize(K);
        class_clauses.assign(num_classes, {});
        for (int k = 0; k < K; ++k) {
            int y = k % num_classes;
            int8_t pol = ((k / num_classes) & 1) ? -1 : 1;
            owner_class[k] = y;
            owner_pol[k] = pol;
            class_clauses[y].push_back(k);
            for (int q = 0; q < Q_BINS - 1; ++q) {
                W[(static_cast<size_t>(k) * Q_BINS + q) * C_PAD + y] = static_cast<int16_t>(pol * 2);
            }
            W[(static_cast<size_t>(k) * Q_BINS + (Q_BINS - 1)) * C_PAD + y] = static_cast<int16_t>(pol * 3);
        }

        const int eff_span = (K_patch - 1) * dilation + 1;
        const int half = eff_span / 2;
        const int sy = (H_in >= eff_span) ? half : 0;
        const int sx = (W_in >= eff_span) ? half : 0;
        const int ey = (H_in >= eff_span) ? (H_in - half) : H_in;
        const int ex = (W_in >= eff_span) ? (W_in - half) : W_in;
        int oH = (ey - sy + stride - 1) / stride;
        int oW = (ex - sx + stride - 1) / stride;
        pos_quad_mask.assign(static_cast<size_t>(oH) * oW, 0);
        for (int oy = 0; oy < oH; ++oy) {
            bool top = (oy * 2 <= oH - 1), bot = (oy * 2 >= oH - 1);
            int y3 = std::min(2, (oy * 3) / std::max(1, oH));
            bool cy_mid = (oy >= oH / 4 && oy < oH - oH / 4);
            for (int ox = 0; ox < oW; ++ox) {
                bool left = (ox * 2 <= oW - 1), right = (ox * 2 >= oW - 1);
                int x3 = std::min(2, (ox * 3) / std::max(1, oW));
                bool cx_mid = (ox >= oW / 4 && ox < oW - oW / 4);
                uint16_t qm = 0;
                if (top && left)  qm |= 1U;
                if (top && right) qm |= 2U;
                if (bot && left)  qm |= 4U;
                if (bot && right) qm |= 8U;
                qm |= static_cast<uint16_t>(16U << y3);
                qm |= static_cast<uint16_t>(128U << x3);
                if (cy_mid && cx_mid) qm |= 1024U;
                pos_quad_mask[oy * oW + ox] = qm;
            }
        }
    }

    void accumulate_swa() {
        for (size_t i = 0; i < W.size(); ++i) W_acc[i] += W[i];
        for (int y = 0; y < num_classes; ++y) bias_acc[y] += bias[y];
        ++swa_count;
    }

    void reset_swa() {
        std::fill(W_acc.begin(), W_acc.end(), 0);
        std::fill(bias_acc.begin(), bias_acc.end(), 0);
        swa_count = 0;
    }

    struct ForwardCache {
        int oH = 0, oW = 0, n_pos = 0, stride32 = 0;
        std::vector<int8_t> lut;
        std::vector<int8_t> patch_i8;
        std::vector<uint8_t> clause_fired;
        std::vector<uint8_t> clause_dropped;
        std::vector<uint8_t> clause_quad; // [K * 8]
        std::vector<int16_t> best_pos;
        std::vector<int> active_clauses;
        std::vector<int> class_scores;
    };

    int forward(const TernaryMap& in_map, ForwardCache& cache, uint64_t sample_seed = 0, bool use_swa = false) const {
        const int eff_span = (K_patch - 1) * dilation + 1;
        const int half = eff_span / 2;
        const int sy = (in_map.H >= eff_span) ? half : 0;
        const int sx = (in_map.W >= eff_span) ? half : 0;
        const int ey = (in_map.H >= eff_span) ? (in_map.H - half) : in_map.H;
        const int ex = (in_map.W >= eff_span) ? (in_map.W - half) : in_map.W;
        const int oH = (ey - sy + stride - 1) / stride;
        const int oW = (ex - sx + stride - 1) / stride;
        const int n_pos = oH * oW;
        const bool is_train = (sample_seed != 0);

        cache.oH = oH; cache.oW = oW; cache.n_pos = n_pos;
        build_halfmajor_avx2_lut(in_map, K_patch, stride, dilation, sy, sx, oH, oW, cache.lut, cache.stride32);

        if (is_train) {
            cache.patch_i8.resize(static_cast<size_t>(n_pos) * D_total);
            for (int oy = 0; oy < oH; ++oy) {
                int cy = sy + oy * stride;
                for (int ox = 0; ox < oW; ++ox) {
                    int cx = sx + ox * stride;
                    int p = oy * oW + ox;
                    extract_halfmajor_patch_i8(in_map, K_patch, dilation, cy, cx, oy, ox, oH, oW,
                                               cache.patch_i8.data() + static_cast<size_t>(p) * D_total);
                }
            }
        }

        cache.clause_fired.assign(K, 0);
        cache.clause_dropped.assign(K, 0);
        cache.clause_quad.assign(static_cast<size_t>(K) * Q_BINS, 0);
        cache.best_pos.assign(K, 0);
        cache.active_clauses.clear();

        const bool do_drop = is_train && (drop_num > 0 && drop_den > 1);
        FastRNG local_rng(sample_seed ? sample_seed : 1ULL);
        std::vector<uint8_t> fire_buf;
        if (is_train) fire_buf.resize(n_pos);
        const uint16_t* qm_ptr = pos_quad_mask.data();

        for (int k = 0; k < K; ++k) {
            if (do_drop && drop_clause_skip(sample_seed, k, drop_num, drop_den)) {
                cache.clause_dropped[k] = 1;
                continue;
            }
            uint8_t* qout = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
            if (!is_train) {
                int fp = -1;
                int cnt = bank.eval_clause_avx2_quad(k, cache.lut.data(), cache.stride32, n_pos, qm_ptr,
                                                     grade_cap, quad_cap, global_cap, qout, nullptr, &fp, nullptr);
                if (cnt > 0) {
                    cache.clause_fired[k] = 1;
                    cache.best_pos[k] = static_cast<int16_t>(fp >= 0 ? fp : 0);
                    cache.active_clauses.push_back(k);
                }
            } else {
                int fp = -1, bp = 0;
                int cnt = bank.eval_clause_avx2_quad(k, cache.lut.data(), cache.stride32, n_pos, qm_ptr,
                                                     grade_cap, quad_cap, global_cap, qout, fire_buf.data(), &fp, &bp);
                if (cnt > 0) {
                    cache.clause_fired[k] = 1;
                    cache.active_clauses.push_back(k);
                    int pick = static_cast<int>(local_rng.bounded(static_cast<uint32_t>(cnt)));
                    int chosen = fp;
                    for (int p = fp; p < n_pos; ++p) {
                        if (fire_buf[p] && pick-- == 0) { chosen = p; break; }
                    }
                    cache.best_pos[k] = static_cast<int16_t>(chosen);
                } else {
                    cache.best_pos[k] = static_cast<int16_t>(bp);
                }
            }
        }

        const bool swa_on = use_swa && (swa_count > 0);
        cache.class_scores.assign(num_classes, 0);
        for (int y = 0; y < num_classes; ++y) {
            cache.class_scores[y] = swa_on ? static_cast<int>(bias_acc[y] / swa_count) : bias[y];
        }

        if (swa_on) {
            const int sc = swa_count;
            for (int k : cache.active_clauses) {
                const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
                const int32_t* wb = W_acc.data() + static_cast<size_t>(k) * Q_BINS * C_PAD;
                for (int q = 0; q < Q_BINS; ++q) {
                    int a = qv[q];
                    if (a == 0) continue;
                    const int32_t* wr = wb + static_cast<size_t>(q) * C_PAD;
                    for (int y = 0; y < num_classes; ++y) cache.class_scores[y] += a * static_cast<int>(wr[y] / sc);
                }
            }
        } else {
            for (int k : cache.active_clauses) {
                const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
                const int16_t* wb = W.data() + static_cast<size_t>(k) * Q_BINS * C_PAD;
                for (int q = 0; q < Q_BINS; ++q) {
                    int a = qv[q];
                    if (a == 0) continue;
                    const int16_t* wr = wb + static_cast<size_t>(q) * C_PAD;
                    for (int y = 0; y < num_classes; ++y) cache.class_scores[y] += a * wr[y];
                }
            }
        }

        int best_y = 0;
        for (int y = 1; y < num_classes; ++y) {
            if (cache.class_scores[y] > cache.class_scores[best_y]) best_y = y;
        }
        return best_y;
    }

    void update_joint_weights(int true_label, int hardest_wrong,
                              const ForwardCache& cache, uint32_t p_num, uint32_t p_den,
                              int w_max_lim, FastRNG& rng) {
        for (int k : cache.active_clauses) {
            if (p_num < p_den && !rng.bernoulli(p_num, p_den)) continue;
            const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
            int16_t* wb = W.data() + static_cast<size_t>(k) * Q_BINS * C_PAD;
            for (int q = 0; q < Q_BINS; ++q) {
                int a = qv[q];
                if (a == 0) continue;
                int step = (a >= 3) ? 2 : 1;
                int16_t* wr = wb + static_cast<size_t>(q) * C_PAD;
                wr[true_label]    = static_cast<int16_t>(std::clamp(static_cast<int>(wr[true_label]) + step, -w_max_lim, w_max_lim));
                wr[hardest_wrong] = static_cast<int16_t>(std::clamp(static_cast<int>(wr[hardest_wrong]) - step, -w_max_lim, w_max_lim));
            }
        }
    }

    void decay_weights(int div) {
        if (div <= 1) return;
        for (int16_t& w : W) {
            if (w > 0) w = static_cast<int16_t>(w - std::max(1, w / div));
            else if (w < 0) w = static_cast<int16_t>(w + std::max(1, (-w) / div));
        }
    }

    void backward_and_update(int true_label, const ForwardCache& cache, FastRNG& rng) {
        const int T = T_margin;
        const int denom = 2 * T;

        auto update_class = [&](int y, bool is_pos) {
            int s = std::clamp(cache.class_scores[y], -T, T);
            uint32_t prob_num = static_cast<uint32_t>(is_pos ? (T - s) : (T + s));
            if (prob_num == 0) return;

            if (rng.bernoulli(prob_num, static_cast<uint32_t>(denom))) {
                int b_delta = is_pos ? 1 : -1;
                bias[y] = std::clamp(bias[y] + b_delta, -T * 2, T * 2);
            }

            // Update weights of firing clauses for class y
            for (int k : cache.active_clauses) {
                const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
                int16_t* wb = W.data() + static_cast<size_t>(k) * Q_BINS * C_PAD;
                if (rng.bernoulli(prob_num, static_cast<uint32_t>(denom))) {
                    for (int q = 0; q < Q_BINS; ++q) {
                        int a = qv[q];
                        if (a == 0) continue;
                        int step = (a >= 3) ? 2 : 1;
                        int16_t& w = wb[static_cast<size_t>(q) * C_PAD + y];
                        w = static_cast<int16_t>(std::clamp(static_cast<int>(w) + (is_pos ? step : -step), -W_max, W_max));
                    }
                }
            }

            // Update automata of owner clauses for class y (pure AVX2 SIMD!)
            for (int k : class_clauses[y]) {
                if (cache.clause_dropped[k]) continue;
                if (!rng.bernoulli(prob_num, static_cast<uint32_t>(denom))) continue;
                int8_t pol = owner_pol[k];
                uint8_t fired = cache.clause_fired[k];
                int p = cache.best_pos[k];
                const int8_t* z_patch = cache.patch_i8.data() + static_cast<size_t>(p) * D_total;

                bool do_t1 = (is_pos && pol > 0) || (!is_pos && pol < 0);
                if (do_t1) {
                    bank.feedback_type1_avx2(k, fired, z_patch, rng);
                } else if (fired) {
                    bank.feedback_type2_avx2(k, z_patch, rng);
                }
            }
        };

        // Positive update on true_label
        update_class(true_label, true);

        // Negative update: hardest_wrong (neg_hard_pct%) or random wrong class (supports 10 OR 100 classes!)
        int hardest_wrong = (true_label + 1) % num_classes;
        int hardest_s = -2000000000;
        for (int y = 0; y < num_classes; ++y) {
            if (y == true_label) continue;
            if (cache.class_scores[y] > hardest_s) {
                hardest_s = cache.class_scores[y];
                hardest_wrong = y;
            }
        }
        int neg_y = hardest_wrong;
        if (static_cast<int>(rng.bounded(100)) >= neg_hard_pct) {
            int r = static_cast<int>(rng.bounded(static_cast<uint32_t>(num_classes - 1)));
            neg_y = (r >= true_label) ? (r + 1) : r;
        }
        update_class(neg_y, false);
    }

    // Dead-clause recycling: re-seed clauses with tiny total L1 weight norm
    int recycle_dead_clauses(FastRNG& rng, int min_l1 = 4) {
        int rec = 0;
        for (int k = 0; k < K; ++k) {
            int l1 = 0;
            const int16_t* wb = W.data() + static_cast<size_t>(k) * Q_BINS * C_PAD;
            for (int q = 0; q < Q_BINS; ++q) {
                for (int y = 0; y < num_classes; ++y) {
                    int v = wb[static_cast<size_t>(q) * C_PAD + y];
                    l1 += (v < 0 ? -v : v);
                }
            }
            if (l1 <= min_l1) {
                bank.reset_clause(k, rng, 12);
                int16_t* wmut = W.data() + static_cast<size_t>(k) * Q_BINS * C_PAD;
                std::fill(wmut, wmut + static_cast<size_t>(Q_BINS) * C_PAD, int16_t{0});
                int y = owner_class[k];
                int8_t pol = owner_pol[k];
                for (int q = 0; q < Q_BINS - 1; ++q) wmut[static_cast<size_t>(q) * C_PAD + y] = static_cast<int16_t>(pol * 2);
                wmut[static_cast<size_t>(Q_BINS - 1) * C_PAD + y] = static_cast<int16_t>(pol * 3);
                ++rec;
            }
        }
        return rec;
    }

    // Exact compact stripped inference bytes: uint16 active lits + unpadded int8 weights (only non-zero clauses!)
    size_t compact_inference_bytes() const {
        return bank.compact_literal_bytes() + static_cast<size_t>(K) * Q_BINS * num_classes;
    }

    void save_bin(std::ostream& os) const {
        bank.save_bin(os);
        os.write(reinterpret_cast<const char*>(W.data()), W.size() * sizeof(int16_t));
        os.write(reinterpret_cast<const char*>(bias.data()), bias.size() * sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(W_acc.data()), W_acc.size() * sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(bias_acc.data()), bias_acc.size() * sizeof(int64_t));
        os.write(reinterpret_cast<const char*>(&swa_count), sizeof(int));
    }

    void load_bin(std::istream& is) {
        bank.load_bin(is);
        is.read(reinterpret_cast<char*>(W.data()), W.size() * sizeof(int16_t));
        is.read(reinterpret_cast<char*>(bias.data()), bias.size() * sizeof(int32_t));
        is.read(reinterpret_cast<char*>(W_acc.data()), W_acc.size() * sizeof(int32_t));
        is.read(reinterpret_cast<char*>(bias_acc.data()), bias_acc.size() * sizeof(int64_t));
        is.read(reinterpret_cast<char*>(&swa_count), sizeof(int));
    }
};

// Global Spatial-Pyramid Head (4x4 + 2x2 + 1x1 = 21 * C features, Half-Major Subspace Routed!)
struct FlatPyrHeadTM {
    int num_classes = 10;
    int C_PAD = 16;
    int K = 0;
    int D = 0;
    int T_margin = 3000;
    int W_max = 128;
    int grade_cap = 4;
    uint32_t drop_num = 1;
    uint32_t drop_den = 4;
    int neg_hard_pct = 75;

    TernaryClauseBank bank;
    std::vector<int16_t> W;    // [K * C_PAD]
    std::vector<int32_t> bias; // [num_classes]
    std::vector<int32_t> W_acc;
    std::vector<int64_t> bias_acc;
    int swa_count = 0;

    std::vector<int> owner_class;
    std::vector<int8_t> owner_pol;
    std::vector<std::vector<int>> class_clauses;

    void init(int n_cls, int num_clauses, int c_in, FastRNG& rng,
              int t_margin = 3000, int w_max = 128,
              uint32_t s_den = 128, int max_inc = 48,
              int abs_num = 1, int abs_den = 3, int gr_cap = 4,
              uint32_t d_num = 1, uint32_t d_den = 4, int nh_pct = 75,
              bool use_subspace_routing = true) {
        num_classes = n_cls;
        C_PAD = (n_cls + 15) & ~15;
        K = num_clauses;
        const int H_dim = 21 * (c_in / 2);
        D = 2 * H_dim;
        T_margin = t_margin; W_max = w_max;
        grade_cap = std::max(1, gr_cap);
        drop_num = d_num; drop_den = d_den;
        neg_hard_pct = nh_pct;

        std::vector<int> sub_off(K, 0), sub_len(K, D);
        if (use_subspace_routing && H_dim > 0) {
            for (int k = 0; k < K; ++k) {
                int bucket = (k / std::max(1, num_classes)) % 10;
                if (bucket < 3)      { sub_off[k] = 0;     sub_len[k] = H_dim; }
                else if (bucket < 6) { sub_off[k] = H_dim; sub_len[k] = H_dim; }
                else                 { sub_off[k] = 0;     sub_len[k] = D; }
            }
        }
        bank.init(K, D, rng, s_den, max_inc, abs_num, abs_den, 12, &sub_off, &sub_len);

        W.assign(static_cast<size_t>(K) * C_PAD, 0);
        bias.assign(num_classes, 0);
        W_acc.assign(static_cast<size_t>(K) * C_PAD, 0);
        bias_acc.assign(num_classes, 0);
        swa_count = 0;

        owner_class.resize(K);
        owner_pol.resize(K);
        class_clauses.assign(num_classes, {});
        for (int k = 0; k < K; ++k) {
            int y = k % num_classes;
            int8_t pol = ((k / num_classes) & 1) ? -1 : 1;
            owner_class[k] = y;
            owner_pol[k] = pol;
            class_clauses[y].push_back(k);
            W[static_cast<size_t>(k) * C_PAD + y] = static_cast<int16_t>(pol * 3);
        }
    }

    void accumulate_swa() {
        for (size_t i = 0; i < W.size(); ++i) W_acc[i] += W[i];
        for (int y = 0; y < num_classes; ++y) bias_acc[y] += bias[y];
        ++swa_count;
    }
    void reset_swa() {
        std::fill(W_acc.begin(), W_acc.end(), 0);
        std::fill(bias_acc.begin(), bias_acc.end(), 0);
        swa_count = 0;
    }

    struct ForwardCache {
        std::vector<int8_t> pyr_vec; // Half-major [21 * C_half | 21 * C_half]
        std::vector<uint8_t> act;
        std::vector<uint8_t> dropped;
        std::vector<int> active_clauses;
        std::vector<int> class_scores;
    };

    // Builds half-major 4x4 + 2x2 + 1x1 spatial pyramid from an 8x8 (or 7x7) map
    static void build_pyramid_halfmajor(const TernaryMap& m, std::vector<int8_t>& out) {
        const int C = m.C, Ch = C / 2;
        const int H_dim = 21 * Ch;
        out.assign(2 * H_dim, 0);
        auto emit_grid = [&](int gy, int gx, int slot_base) {
            for (int r = 0; r < gy; ++r) {
                int y0 = (r * m.H) / gy, y1 = ((r + 1) * m.H) / gy;
                for (int c = 0; c < gx; ++c) {
                    int x0 = (c * m.W) / gx, x1 = ((c + 1) * m.W) / gx;
                    int slot = slot_base + r * gx + c;
                    for (int ch = 0; ch < Ch; ++ch) {
                        int s0 = 0, s1 = 0;
                        for (int y = y0; y < y1; ++y) {
                            for (int x = x0; x < x1; ++x) {
                                const int8_t* p = m.pixel_ptr(y, x);
                                s0 += p[ch];
                                s1 += p[Ch + ch];
                            }
                        }
                        int th = std::max(1, ((y1 - y0) * (x1 - x0)) / 4);
                        out[slot * Ch + ch] = (s0 >= th) ? 1 : ((s0 <= -th) ? -1 : 0);
                        out[H_dim + slot * Ch + ch] = (s1 >= th) ? 1 : ((s1 <= -th) ? -1 : 0);
                    }
                }
            }
        };
        emit_grid(4, 4, 0);
        emit_grid(2, 2, 16);
        emit_grid(1, 1, 20);
    }

    int forward(const TernaryMap& in_map, ForwardCache& cache, uint64_t sample_seed = 0, bool use_swa = false) const {
        build_pyramid_halfmajor(in_map, cache.pyr_vec);
        cache.act.assign(K, 0);
        cache.dropped.assign(K, 0);
        cache.active_clauses.clear();
        const bool do_drop = (sample_seed != 0 && drop_num > 0 && drop_den > 1);
        for (int k = 0; k < K; ++k) {
            if (do_drop && drop_clause_skip(sample_seed, k, drop_num, drop_den)) {
                cache.dropped[k] = 1;
                continue;
            }
            uint8_t g = bank.eval_clause_vec_graded(k, cache.pyr_vec.data(), grade_cap);
            cache.act[k] = g;
            if (g) cache.active_clauses.push_back(k);
        }

        const bool swa_on = use_swa && (swa_count > 0);
        cache.class_scores.assign(num_classes, 0);
        for (int y = 0; y < num_classes; ++y) {
            cache.class_scores[y] = swa_on ? static_cast<int>(bias_acc[y] / swa_count) : bias[y];
        }
        if (swa_on) {
            const int sc = swa_count;
            for (int k : cache.active_clauses) {
                int a = cache.act[k];
                const int32_t* wr = W_acc.data() + static_cast<size_t>(k) * C_PAD;
                for (int y = 0; y < num_classes; ++y) cache.class_scores[y] += a * static_cast<int>(wr[y] / sc);
            }
        } else {
            for (int k : cache.active_clauses) {
                int a = cache.act[k];
                const int16_t* wr = W.data() + static_cast<size_t>(k) * C_PAD;
                for (int y = 0; y < num_classes; ++y) cache.class_scores[y] += a * wr[y];
            }
        }
        int best_y = 0;
        for (int y = 1; y < num_classes; ++y) if (cache.class_scores[y] > cache.class_scores[best_y]) best_y = y;
        return best_y;
    }

    void update_joint_weights(int true_label, int hardest_wrong,
                              const ForwardCache& cache, uint32_t p_num, uint32_t p_den,
                              int w_max_lim, FastRNG& rng) {
        for (int k : cache.active_clauses) {
            if (p_num < p_den && !rng.bernoulli(p_num, p_den)) continue;
            int step = (cache.act[k] >= 3) ? 2 : 1;
            int16_t* wr = W.data() + static_cast<size_t>(k) * C_PAD;
            wr[true_label]    = static_cast<int16_t>(std::clamp(static_cast<int>(wr[true_label]) + step, -w_max_lim, w_max_lim));
            wr[hardest_wrong] = static_cast<int16_t>(std::clamp(static_cast<int>(wr[hardest_wrong]) - step, -w_max_lim, w_max_lim));
        }
    }

    void decay_weights(int div) {
        if (div <= 1) return;
        for (int16_t& w : W) {
            if (w > 0) w = static_cast<int16_t>(w - std::max(1, w / div));
            else if (w < 0) w = static_cast<int16_t>(w + std::max(1, (-w) / div));
        }
    }

    void backward_and_update(int true_label, const ForwardCache& cache, FastRNG& rng) {
        const int T = T_margin, denom = 2 * T;
        auto update_class = [&](int y, bool is_pos) {
            int s = std::clamp(cache.class_scores[y], -T, T);
            uint32_t prob_num = static_cast<uint32_t>(is_pos ? (T - s) : (T + s));
            if (prob_num == 0) return;
            if (rng.bernoulli(prob_num, static_cast<uint32_t>(denom))) {
                bias[y] = std::clamp(bias[y] + (is_pos ? 1 : -1), -T * 2, T * 2);
            }
            for (int k : cache.active_clauses) {
                if (rng.bernoulli(prob_num, static_cast<uint32_t>(denom))) {
                    int step = (cache.act[k] >= 3) ? 2 : 1;
                    int16_t& w = W[static_cast<size_t>(k) * C_PAD + y];
                    w = static_cast<int16_t>(std::clamp(static_cast<int>(w) + (is_pos ? step : -step), -W_max, W_max));
                }
            }
            for (int k : class_clauses[y]) {
                if (cache.dropped[k]) continue;
                if (!rng.bernoulli(prob_num, static_cast<uint32_t>(denom))) continue;
                int8_t pol = owner_pol[k];
                uint8_t fired = cache.act[k] > 0 ? 1 : 0;
                bool do_t1 = (is_pos && pol > 0) || (!is_pos && pol < 0);
                if (do_t1) bank.feedback_type1_avx2(k, fired, cache.pyr_vec.data(), rng);
                else if (fired) bank.feedback_type2_avx2(k, cache.pyr_vec.data(), rng);
            }
        };
        update_class(true_label, true);
        int hardest_wrong = (true_label + 1) % num_classes;
        int hardest_s = -2000000000;
        for (int y = 0; y < num_classes; ++y) {
            if (y != true_label && cache.class_scores[y] > hardest_s) {
                hardest_s = cache.class_scores[y]; hardest_wrong = y;
            }
        }
        int neg_y = hardest_wrong;
        if (static_cast<int>(rng.bounded(100)) >= neg_hard_pct) {
            int r = static_cast<int>(rng.bounded(static_cast<uint32_t>(num_classes - 1)));
            neg_y = (r >= true_label) ? (r + 1) : r;
        }
        update_class(neg_y, false);
    }

    size_t compact_inference_bytes() const {
        return bank.compact_literal_bytes() + static_cast<size_t>(K) * num_classes;
    }

    void save_bin(std::ostream& os) const {
        bank.save_bin(os);
        os.write(reinterpret_cast<const char*>(W.data()), W.size() * sizeof(int16_t));
        os.write(reinterpret_cast<const char*>(bias.data()), bias.size() * sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(W_acc.data()), W_acc.size() * sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(bias_acc.data()), bias_acc.size() * sizeof(int64_t));
        os.write(reinterpret_cast<const char*>(&swa_count), sizeof(int));
    }

    void load_bin(std::istream& is) {
        bank.load_bin(is);
        is.read(reinterpret_cast<char*>(W.data()), W.size() * sizeof(int16_t));
        is.read(reinterpret_cast<char*>(bias.data()), bias.size() * sizeof(int32_t));
        is.read(reinterpret_cast<char*>(W_acc.data()), W_acc.size() * sizeof(int32_t));
        is.read(reinterpret_cast<char*>(bias_acc.data()), bias_acc.size() * sizeof(int64_t));
        is.read(reinterpret_cast<char*>(&swa_count), sizeof(int));
    }
};

} // namespace utm
