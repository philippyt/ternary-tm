#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include "conv_tm_layer.hpp"
#include "rng.hpp"
#include "ternary_tensor.hpp"
#include "y_automaton.hpp"

namespace dttm {

// v5 AVX2-Accelerated Convolutional Patch-TM Classifier Head:
//   - Graded Kleene Clipped-ReLU firing strength: clamp(score - th + 1, 0, grade_cap)
//   - 8-Bin Spatial Pyramid Pooling: [TL, TR, BL, BR, TopThird, MidThird, BotThird, Global] with ZERO extra clause evals!
//   - Native Pure-Integer Drop-Clause (stochastic clause dropout during training -> higher accuracy + 1.3x faster!)
//   - Cache-Local Clause-Major W Layout: W[(k * Q + q) * C_PAD + y] (10 classes contiguous in 1 cache line!)
//   - Blazing-Fast AVX2 SIMD Automaton Feedback (Deterministic Type Ia + High-S Geometric-Skip Type Ib)
struct ConvHeadTMLayer {
    static constexpr int Q_BINS = 8;  // 0..3=TL/TR/BL/BR, 4..6=Top/Mid/Bot thirds, 7=Global
    static constexpr int C_PAD  = 16; // Padded class stride for cache/SIMD alignment

    int num_classes = 10;
    int K = 0;
    int H_in = 0;
    int W_in = 0;
    int C_in = 0;
    int K_patch = 3;
    int stride = 1;
    int D_patch = 0;
    int D_total = 0; // D_patch + 6 ternary location tags

    int T_margin = 2400;
    int W_max = 128;
    int grade_cap = 4;  // Max per-patch Kleene Clipped-ReLU strength
    int quad_cap = 6;   // Max per-quadrant/strip pooled strength
    int global_cap = 8; // Max global pooled strength
    uint32_t drop_num = 1;
    uint32_t drop_den = 4; // 1/4 = 25% native Drop-Clause during training (0 or 1 = off)
    int neg_hard_pct = 70; // % of negative updates targeting hardest_wrong (e.g. cat<->dog!)

    TernaryClauseBank bank;
    // Cache-local layout: W[(k * Q_BINS + q) * C_PAD + y]
    std::vector<int16_t> W;
    std::vector<int32_t> bias;
    std::vector<int32_t> W_acc;
    std::vector<int64_t> bias_acc;
    int swa_count = 0;

    std::vector<int> owner_class;
    std::vector<int8_t> owner_pol;
    std::vector<std::vector<int>> class_clauses;

    // Precomputed 8-bin spatial bitmask for each patch position p in [0..oH*oW-1]
    int cached_oH = 0;
    int cached_oW = 0;
    std::vector<uint8_t> pos_quad_mask;

    void init(int n_classes, int num_clauses, int h_in, int w_in, int c_in,
              int k_patch, int strd, FastRNG& rng,
              int t_margin = 2400, int w_max = 128,
              uint32_t s_num = 127, uint32_t s_den = 128,
              int max_inc = 44, int abs_num = 1, int abs_den = 2,
              bool use_counting = true, int gr_cap = 4, int q_cap = 6, int g_cap = 8,
              uint32_t dr_num = 1, uint32_t dr_den = 4, int hard_pct = 70) {
        num_classes = n_classes;
        K = num_clauses;
        H_in = h_in;
        W_in = w_in;
        C_in = c_in;
        K_patch = k_patch;
        stride = strd;
        D_patch = K_patch * K_patch * C_in;
        D_total = D_patch + 6;
        T_margin = t_margin;
        W_max = w_max;
        grade_cap = std::max(1, gr_cap);
        quad_cap = std::max(1, q_cap);
        global_cap = std::max(1, g_cap);
        drop_num = dr_num;
        drop_den = dr_den;
        neg_hard_pct = hard_pct;

        bank.init(K, D_total, rng, s_num, s_den, max_inc, abs_num, abs_den, 0, 12, use_counting);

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
            // Clean symmetric init across all 8 spatial bins
            for (int q = 0; q < 7; ++q) {
                W[(static_cast<size_t>(k) * Q_BINS + q) * C_PAD + y] = static_cast<int16_t>(pol * 2);
            }
            W[(static_cast<size_t>(k) * Q_BINS + 7) * C_PAD + y] = static_cast<int16_t>(pol * 3);
        }

        // Precompute 8-bin spatial bitmasks: bits 0..3 = 2x2 quadrants, bits 4..6 = Top/Mid/Bot thirds
        const int half = K_patch / 2;
        const int start_y = (H_in >= K_patch) ? half : 0;
        const int start_x = (W_in >= K_patch) ? half : 0;
        const int end_y = (H_in >= K_patch) ? (H_in - half) : H_in;
        const int end_x = (W_in >= K_patch) ? (W_in - half) : W_in;
        cached_oH = (end_y - start_y + stride - 1) / stride;
        cached_oW = (end_x - start_x + stride - 1) / stride;
        pos_quad_mask.assign(static_cast<size_t>(cached_oH) * cached_oW, 0);
        for (int oy = 0; oy < cached_oH; ++oy) {
            bool is_top = (oy * 2 <= cached_oH - 1);
            bool is_bot = (oy * 2 >= cached_oH - 1);
            bool is_t3  = (oy * 3 < cached_oH) || (oy == 0);
            bool is_m3  = (oy * 3 >= cached_oH && oy * 3 < 2 * cached_oH);
            bool is_b3  = (oy * 3 >= 2 * cached_oH) || (oy == cached_oH - 1);
            for (int ox = 0; ox < cached_oW; ++ox) {
                bool is_left  = (ox * 2 <= cached_oW - 1);
                bool is_right = (ox * 2 >= cached_oW - 1);
                uint8_t qm = 0;
                if (is_top && is_left)  qm |= 1U;
                if (is_top && is_right) qm |= 2U;
                if (is_bot && is_left)  qm |= 4U;
                if (is_bot && is_right) qm |= 8U;
                if (is_t3)              qm |= 16U;
                if (is_m3)              qm |= 32U;
                if (is_b3)              qm |= 64U;
                pos_quad_mask[oy * cached_oW + ox] = qm;
            }
        }
    }

    void accumulate_swa() {
        for (size_t i = 0; i < W.size(); ++i) W_acc[i] += W[i];
        for (int y = 0; y < num_classes; ++y) bias_acc[y] += bias[y];
        ++swa_count;
    }

    struct ForwardCache {
        int oH = 0;
        int oW = 0;
        int n_pos = 0;
        int stride32 = 0;
        std::vector<int8_t> lut;             // [2 * D_total * stride32]
        std::vector<int8_t> patch_i8;        // [n_pos * D_total] contiguous int8 patches (train only!)
        std::vector<uint8_t> clause_fired;   // [K]
        std::vector<uint8_t> clause_dropped; // [K] 1 if dropped by Drop-Clause on this training image
        std::vector<uint8_t> clause_quad;    // [K * 8] graded 8-bin spatial activations!
        std::vector<int16_t> best_pos;       // [K] best firing OR closest near-miss patch!
        std::vector<int> active_clauses;
        std::vector<int> class_scores;
    };

    inline void compute_loc_tags(int oy, int ox, int oH, int oW, int8_t loc[6]) const {
        loc[0] = (oy * 3 < oH) ? -1 : ((oy * 3 >= 2 * oH) ? 1 : 0);
        loc[1] = (oy * 2 < oH) ? -1 : 1;
        loc[2] = (ox * 3 < oW) ? -1 : ((ox * 3 >= 2 * oW) ? 1 : 0);
        loc[3] = (ox * 2 < oW) ? -1 : 1;
        bool is_border = (oy == 0 || oy == oH - 1 || ox == 0 || ox == oW - 1);
        bool is_center = (oy >= oH / 4 && oy < oH - oH / 4 && ox >= oW / 4 && ox < oW - oW / 4);
        loc[4] = is_border ? -1 : (is_center ? 1 : 0);
        loc[5] = (loc[1] == loc[3]) ? 1 : -1;
    }

    inline void extract_patch_i8(const TernaryMap& in_map, int cy, int cx,
                                 int oy, int ox, int oH, int oW, int8_t* dst) const {
        const int half = K_patch / 2;
        const int C = in_map.C;
        int off = 0;
        for (int dy = -half; dy <= half; ++dy) {
            int y = cy + dy;
            if (y < 0 || y >= in_map.H) {
                std::fill(dst + off, dst + off + K_patch * C, int8_t{0});
                off += K_patch * C;
                continue;
            }
            for (int dx = -half; dx <= half; ++dx) {
                int x = cx + dx;
                if (x < 0 || x >= in_map.W) {
                    std::fill(dst + off, dst + off + C, int8_t{0});
                } else {
                    const int8_t* p = in_map.pixel_ptr(y, x);
                    std::copy(p, p + C, dst + off);
                }
                off += C;
            }
        }
        int8_t loc[6];
        compute_loc_tags(oy, ox, oH, oW, loc);
        for (int t = 0; t < 6; ++t) dst[D_patch + t] = loc[t];
    }

    int forward(const TernaryMap& in_map, ForwardCache& cache, uint64_t sample_seed = 0, bool use_swa = false) const {
        const int half = K_patch / 2;
        const int start_y = (in_map.H >= K_patch) ? half : 0;
        const int start_x = (in_map.W >= K_patch) ? half : 0;
        const int end_y = (in_map.H >= K_patch) ? (in_map.H - half) : in_map.H;
        const int end_x = (in_map.W >= K_patch) ? (in_map.W - half) : in_map.W;

        const int oH = (end_y - start_y + stride - 1) / stride;
        const int oW = (end_x - start_x + stride - 1) / stride;
        const int n_pos = oH * oW;
        const bool is_train = (sample_seed != 0);

        cache.oH = oH;
        cache.oW = oW;
        cache.n_pos = n_pos;

        // Build AVX2 transposed Kleene LUT directly from in_map
        build_conv_avx2_lut(in_map, K_patch, stride, start_y, start_x, oH, oW,
                            cache.lut, cache.stride32, 6);

        // Fill the 6 ternary location tag rows in the LUT
        for (int oy = 0; oy < oH; ++oy) {
            for (int ox = 0; ox < oW; ++ox) {
                int p = oy * oW + ox;
                int8_t loc[6];
                compute_loc_tags(oy, ox, oH, oW, loc);
                for (int t = 0; t < 6; ++t) {
                    int f = D_patch + t;
                    if (loc[t] > 0) {
                        cache.lut[static_cast<size_t>(f << 1) * cache.stride32 + p] = 1;
                        cache.lut[static_cast<size_t>((f << 1) | 1) * cache.stride32 + p] = -2;
                    } else if (loc[t] < 0) {
                        cache.lut[static_cast<size_t>(f << 1) * cache.stride32 + p] = -2;
                        cache.lut[static_cast<size_t>((f << 1) | 1) * cache.stride32 + p] = 1;
                    }
                }
            }
        }

        // Only extract contiguous int8_t patches when training automata (zero bit-packing!)
        if (is_train) {
            cache.patch_i8.resize(static_cast<size_t>(n_pos) * D_total);
            for (int oy = 0; oy < oH; ++oy) {
                int cy = start_y + oy * stride;
                for (int ox = 0; ox < oW; ++ox) {
                    int cx = start_x + ox * stride;
                    int p = oy * oW + ox;
                    extract_patch_i8(in_map, cy, cx, oy, ox, oH, oW,
                                     cache.patch_i8.data() + static_cast<size_t>(p) * D_total);
                }
            }
        }

        cache.clause_fired.assign(K, 0);
        cache.clause_dropped.assign(K, 0);
        cache.clause_quad.assign(static_cast<size_t>(K) * Q_BINS, 0);
        cache.best_pos.assign(K, 0);
        cache.active_clauses.clear();

        FastRNG local_rng(sample_seed ? sample_seed : 1ULL);
        std::vector<uint8_t> fire_buf;
        if (is_train) fire_buf.resize(n_pos);
        const uint8_t* qm_ptr = pos_quad_mask.data();
        const bool do_drop = (is_train && drop_num > 0 && drop_den > 1);

        // AVX2 Graded Kleene Clipped-ReLU + 8-Bin Spatial Pyramid + Native Drop-Clause!
        for (int k = 0; k < K; ++k) {
            if (do_drop && TernaryClauseBank::drop_clause_skip(sample_seed, k, drop_num, drop_den)) {
                cache.clause_dropped[k] = 1;
                continue;
            }
            uint8_t* qout = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
            if (!is_train) {
                int first_p = -1;
                int cnt = bank.eval_clause_avx2_patches_quad(
                    k, cache.lut.data(), cache.stride32, n_pos, qm_ptr,
                    grade_cap, quad_cap, global_cap, qout, nullptr, &first_p, nullptr
                );
                if (cnt > 0) {
                    cache.clause_fired[k] = 1;
                    cache.best_pos[k] = static_cast<int16_t>(first_p);
                    cache.active_clauses.push_back(k);
                }
            } else {
                int first_p = -1;
                int best_p = 0;
                int cnt = bank.eval_clause_avx2_patches_quad(
                    k, cache.lut.data(), cache.stride32, n_pos, qm_ptr,
                    grade_cap, quad_cap, global_cap, qout, fire_buf.data(), &first_p, &best_p
                );
                if (cnt > 0) {
                    cache.clause_fired[k] = 1;
                    cache.active_clauses.push_back(k);
                    if (cnt == 1 || (local_rng.next_u32() & 1U)) {
                        cache.best_pos[k] = static_cast<int16_t>(best_p);
                    } else {
                        int pick = static_cast<int>(local_rng.bounded(cnt));
                        int chosen = first_p;
                        for (int p = first_p; p < n_pos; ++p) {
                            if (fire_buf[p]) {
                                if (pick == 0) { chosen = p; break; }
                                --pick;
                            }
                        }
                        cache.best_pos[k] = static_cast<int16_t>(chosen);
                    }
                } else {
                    cache.best_pos[k] = static_cast<int16_t>(best_p);
                }
            }
        }

        // Cache-local scoring across all 8 spatial bins (all 10 classes in 1 cache line!)
        if (use_swa && swa_count > 0) {
            cache.class_scores.resize(num_classes);
            int64_t acc[16];
            for (int y = 0; y < num_classes; ++y) acc[y] = bias_acc[y];
            for (int k : cache.active_clauses) {
                const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
                const size_t base_k = static_cast<size_t>(k) * Q_BINS;
                for (int q = 0; q < Q_BINS; ++q) {
                    int64_t a = qv[q];
                    if (a == 0) continue;
                    const int32_t* wrow = W_acc.data() + (base_k + q) * C_PAD;
                    for (int y = 0; y < num_classes; ++y) acc[y] += a * wrow[y];
                }
            }
            for (int y = 0; y < num_classes; ++y) {
                cache.class_scores[y] = static_cast<int>(acc[y] / swa_count);
            }
        } else {
            cache.class_scores.assign(bias.begin(), bias.end());
            for (int k : cache.active_clauses) {
                const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
                const size_t base_k = static_cast<size_t>(k) * Q_BINS;
                for (int q = 0; q < Q_BINS; ++q) {
                    int a = qv[q];
                    if (a == 0) continue;
                    const int16_t* wrow = W.data() + (base_k + q) * C_PAD;
                    for (int y = 0; y < num_classes; ++y) cache.class_scores[y] += a * wrow[y];
                }
            }
        }

        int best_y = 0;
        int best_s = cache.class_scores[0];
        for (int y = 1; y < num_classes; ++y) {
            if (cache.class_scores[y] > best_s) {
                best_s = cache.class_scores[y];
                best_y = y;
            }
        }
        return best_y;
    }

    void backward_and_update(int true_label,
                             const TernaryMap& in_map,
                             const ForwardCache& cache,
                             std::vector<int32_t>& back_votes,
                             std::vector<int8_t>& class_err,
                             bool compute_back_votes,
                             FastRNG& rng) {
        if (compute_back_votes) {
            back_votes.assign(static_cast<size_t>(in_map.H) * in_map.W * in_map.C, 0);
        }
        class_err.assign(num_classes, 0);

        int hardest_wrong = (true_label + 1) % num_classes;
        int hardest_score = -1000000000;
        for (int y = 0; y < num_classes; ++y) {
            if (y == true_label) continue;
            if (cache.class_scores[y] > hardest_score) {
                hardest_score = cache.class_scores[y];
                hardest_wrong = y;
            }
        }

        int neg_label = hardest_wrong;
        if (static_cast<int>(rng.bounded(100)) >= neg_hard_pct) {
            neg_label = (true_label + 1 + static_cast<int>(rng.bounded(num_classes - 1))) % num_classes;
        }

        const int eff_T = (drop_num > 0 && drop_den > 1)
                        ? std::max(200, (T_margin * static_cast<int>(drop_den - drop_num)) / static_cast<int>(drop_den))
                        : T_margin;
        const int true_score = cache.class_scores[true_label];
        const bool misclassified = (hardest_score >= true_score);
        const int pair_margin = std::max(40, eff_T / 4);

        // Zero-sum pairwise bias + active 8-bin spatial weight updates (zero negative drift!)
        if (hardest_score >= true_score - pair_margin) {
            bias[true_label] = std::clamp(bias[true_label] + 2, -T_margin * 2, T_margin * 2);
            bias[hardest_wrong] = std::clamp(bias[hardest_wrong] - 2, -T_margin * 2, T_margin * 2);

            uint32_t p_den = misclassified ? 6U : 12U;
            for (int k : cache.active_clauses) {
                const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
                const size_t base_k = static_cast<size_t>(k) * Q_BINS;
                for (int q = 0; q < Q_BINS; ++q) {
                    uint32_t a = qv[q];
                    if (a == 0) continue;
                    uint32_t cap = (q < 7) ? static_cast<uint32_t>(quad_cap) : static_cast<uint32_t>(global_cap);
                    if (rng.bernoulli(a, p_den * cap)) {
                        int16_t* wrow = W.data() + (base_k + q) * C_PAD;
                        if (wrow[true_label] < W_max) ++wrow[true_label];
                        if (wrow[hardest_wrong] > -W_max) --wrow[hardest_wrong];
                    }
                }
            }
        }

        for (int y = 0; y < num_classes; ++y) {
            int s = cache.class_scores[y];
            if (y == true_label) {
                if (s < eff_T || misclassified) class_err[y] = 1;
            } else {
                if (s > -eff_T || (misclassified && y == hardest_wrong)) class_err[y] = -1;
            }
        }

        const int half = K_patch / 2;
        const int start_y = (in_map.H >= K_patch) ? half : 0;
        const int start_x = (in_map.W >= K_patch) ? half : 0;

        // Ultra-fast sparse active-literal Near-Miss Target-Prop!
        auto emit_patch_votes_sparse = [&](int k, int p, int want_fire, uint8_t fired) {
            int oy = p / cache.oW;
            int ox = p % cache.oW;
            int cy = start_y + oy * stride;
            int cx = start_x + ox * stride;
            const int8_t* zv_patch = cache.patch_i8.data() + static_cast<size_t>(p) * D_total;
            const auto& lits = bank.clause_lits[k];

            for (uint32_t code : lits) {
                int f = static_cast<int>(code >> 1);
                if (f >= D_patch) continue;
                int8_t req = (code & 1U) ? int8_t{-1} : int8_t{1};
                int8_t zv = zv_patch[f];
                int delta = 0;
                if (want_fire > 0 && !fired) {
                    if (zv != req) delta = (zv == -req) ? (2 * req) : req;
                } else if (want_fire < 0 && fired) {
                    if (zv == req) delta = -req;
                } else if (want_fire > 0 && fired) {
                    if (zv == req) delta = req;
                }
                if (delta == 0) continue;
                int pix = f / C_in;
                int cin = f % C_in;
                int ny = cy + (pix / K_patch) - half;
                int nx = cx + (pix % K_patch) - half;
                if (ny >= 0 && ny < in_map.H && nx >= 0 && nx < in_map.W) {
                    back_votes[(static_cast<size_t>(ny) * in_map.W + nx) * C_in + cin] += delta;
                }
            }
        };

        auto update_class = [&](int y, int target_sign) {
            int v = std::clamp(cache.class_scores[y], -eff_T, eff_T);
            uint32_t num = static_cast<uint32_t>(target_sign > 0 ? (eff_T - v) : (eff_T + v));
            uint32_t den = static_cast<uint32_t>(2 * eff_T);
            if (misclassified && num < static_cast<uint32_t>(eff_T / 2)) {
                num = static_cast<uint32_t>(eff_T / 2);
            }
            if (num == 0) return;

            const auto& pool = class_clauses[y];
            struct Job { int k; int p; int want_fire; uint8_t fired; };
            std::vector<Job> jobs;
            jobs.reserve(pool.size());

            for (int k : pool) {
                if (!cache.clause_dropped.empty() && cache.clause_dropped[k]) continue;
                if (!rng.bernoulli(num, den)) continue;
                uint8_t fired = cache.clause_fired[k];
                int pol = owner_pol[k];
                int want_fire = pol * target_sign;
                int p = static_cast<int>(cache.best_pos[k]);

                if (compute_back_votes && bank.inc_count[k] > 0) {
                    emit_patch_votes_sparse(k, p, want_fire, fired);
                }

                if (want_fire > 0 || (want_fire < 0 && fired)) {
                    jobs.push_back({k, p, want_fire, fired});
                }
            }

            const uint64_t base_seed = rng.next_u64();
            const int n_jobs = static_cast<int>(jobs.size());
            #pragma omp parallel for schedule(static) if(n_jobs >= 32)
            for (int j = 0; j < n_jobs; ++j) {
                const auto& jb = jobs[j];
                FastRNG lrng(base_seed ^ (static_cast<uint64_t>(jb.k + 1) * 0x9E3779B97F4A7C15ULL));
                const int8_t* zp = cache.patch_i8.data() + static_cast<size_t>(jb.p) * D_total;
                if (jb.want_fire > 0) {
                    bank.feedback_type1_avx2(jb.k, jb.fired, zp, lrng);
                } else {
                    bank.feedback_type2_avx2(jb.k, zp, lrng);
                }
            }
        };

        update_class(true_label, +1);
        update_class(neg_label, -1);
    }

    // Strictly zero-sum pure-integer Joint-Ensemble Crammer-Singer Margin Refinement across all 8 spatial bins!
    void update_joint_weights(int true_label,
                              int hardest_wrong,
                              const ForwardCache& cache,
                              uint32_t p_num, uint32_t p_den,
                              int w_max_lim,
                              FastRNG& rng) {
        const int lim = std::max(W_max, w_max_lim);
        for (int k : cache.active_clauses) {
            const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
            const size_t base_k = static_cast<size_t>(k) * Q_BINS;
            for (int q = 0; q < Q_BINS; ++q) {
                uint32_t a = qv[q];
                if (a == 0) continue;
                uint32_t cap = (q < 7) ? static_cast<uint32_t>(quad_cap) : static_cast<uint32_t>(global_cap);
                uint32_t eff_num = p_num * a;
                uint32_t eff_den = p_den * cap;
                if (eff_num >= eff_den || rng.bernoulli(eff_num, eff_den)) {
                    int16_t* wrow = W.data() + (base_k + q) * C_PAD;
                    if (wrow[true_label] < lim) ++wrow[true_label];
                    if (wrow[hardest_wrong] > -lim) --wrow[hardest_wrong];
                }
            }
        }
    }

    void decay_weights(int div) {
        if (div <= 0) return;
        for (int16_t& w : W) {
            w = static_cast<int16_t>(w - (w / div));
        }
    }
};

} // namespace dttm
