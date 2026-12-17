#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include "rng.hpp"
#include "ternary_tensor.hpp"
#include "y_automaton.hpp"

namespace dttm {

// v4 Global Spatial-Pyramid Ternary TM Classifier Head:
//   - Graded Kleene Clipped-ReLU firing strength: clamp(score - th + 1, 0, grade_cap)
//   - Cache-local clause-major W layout: W[k * 16 + y]
//   - Blazing-fast AVX2 SIMD feedback directly on int8_t input map (zero bit-packing!)
struct HeadTMLayer {
    static constexpr int C_PAD = 16;

    int num_classes = 10;
    int K = 0;
    int D = 0;
    int T_margin = 2000;
    int W_max = 128;
    int grade_cap = 4;
    uint32_t drop_num = 1;
    uint32_t drop_den = 4;
    int neg_hard_pct = 70;

    TernaryClauseBank bank;
    // Cache-local layout: W[k * C_PAD + y]
    std::vector<int16_t> W;
    std::vector<int32_t> bias;
    std::vector<int32_t> W_acc;
    std::vector<int64_t> bias_acc;
    int swa_count = 0;

    std::vector<int> owner_class;
    std::vector<int8_t> owner_pol;
    std::vector<std::vector<int>> class_clauses;

    void init(int n_classes, int num_clauses, int input_dim, FastRNG& rng,
              int t_margin = 2000, int w_max = 128,
              uint32_t s_num = 127, uint32_t s_den = 128,
              int max_inc = 48, int abs_num = 1, int abs_den = 3,
              bool use_counting = true, int gr_cap = 4,
              uint32_t dr_num = 1, uint32_t dr_den = 4, int hard_pct = 70) {
        num_classes = n_classes;
        K = num_clauses;
        D = input_dim;
        T_margin = t_margin;
        W_max = w_max;
        grade_cap = std::max(1, gr_cap);
        drop_num = dr_num;
        drop_den = dr_den;
        neg_hard_pct = hard_pct;

        bank.init(K, D, rng, s_num, s_den, max_inc, abs_num, abs_den, 0, 12, use_counting);

        const size_t w_sz = static_cast<size_t>(K) * C_PAD;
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
            W[static_cast<size_t>(k) * C_PAD + y] = static_cast<int16_t>(pol * 4);
        }
    }

    void accumulate_swa() {
        for (size_t i = 0; i < W.size(); ++i) W_acc[i] += W[i];
        for (int y = 0; y < num_classes; ++y) bias_acc[y] += bias[y];
        ++swa_count;
    }

    struct ForwardCache {
        std::vector<uint8_t> clause_act;     // [K] graded Kleene strength in [0..grade_cap]
        std::vector<uint8_t> clause_dropped; // [K] 1 if dropped by Drop-Clause
        std::vector<int> active_clauses;
        std::vector<int> class_scores;
    };

    int forward(const TernaryMap& in_map, ForwardCache& cache, bool use_swa = false, uint64_t sample_seed = 0) const {
        const bool do_drop = (sample_seed != 0 && drop_num > 0 && drop_den > 1);
        bank.eval_all_sparse_graded(in_map.data.data(), grade_cap, cache.clause_act, cache.active_clauses,
                                    do_drop ? sample_seed : 0ULL, drop_num, drop_den, &cache.clause_dropped);

        if (use_swa && swa_count > 0) {
            cache.class_scores.resize(num_classes);
            int64_t acc[16];
            for (int y = 0; y < num_classes; ++y) acc[y] = bias_acc[y];
            for (int k : cache.active_clauses) {
                int64_t a = cache.clause_act[k];
                const int32_t* wrow = W_acc.data() + static_cast<size_t>(k) * C_PAD;
                for (int y = 0; y < num_classes; ++y) acc[y] += a * wrow[y];
            }
            for (int y = 0; y < num_classes; ++y) {
                cache.class_scores[y] = static_cast<int>(acc[y] / swa_count);
            }
        } else {
            cache.class_scores.assign(bias.begin(), bias.end());
            for (int k : cache.active_clauses) {
                int a = cache.clause_act[k];
                const int16_t* wrow = W.data() + static_cast<size_t>(k) * C_PAD;
                for (int y = 0; y < num_classes; ++y) cache.class_scores[y] += a * wrow[y];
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
            back_votes.assign(D, 0);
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

        // Zero-sum pairwise bias + graded weight updates
        if (hardest_score >= true_score - pair_margin) {
            bias[true_label] = std::clamp(bias[true_label] + 2, -T_margin * 2, T_margin * 2);
            bias[hardest_wrong] = std::clamp(bias[hardest_wrong] - 2, -T_margin * 2, T_margin * 2);

            uint32_t p_den = misclassified ? 2U : 4U;
            for (int k : cache.active_clauses) {
                uint32_t a = cache.clause_act[k];
                if (rng.bernoulli(a, p_den * static_cast<uint32_t>(grade_cap))) {
                    int16_t* wrow = W.data() + static_cast<size_t>(k) * C_PAD;
                    if (wrow[true_label] < W_max) ++wrow[true_label];
                    if (wrow[hardest_wrong] > -W_max) --wrow[hardest_wrong];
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

        const int8_t* z_vec = in_map.data.data();

        auto update_class = [&](int y, int target_sign) {
            int v = std::clamp(cache.class_scores[y], -eff_T, eff_T);
            uint32_t num = static_cast<uint32_t>(target_sign > 0 ? (eff_T - v) : (eff_T + v));
            uint32_t den = static_cast<uint32_t>(2 * eff_T);
            if (misclassified && num < static_cast<uint32_t>(eff_T / 2)) {
                num = static_cast<uint32_t>(eff_T / 2);
            }
            if (num == 0) return;

            const auto& pool = class_clauses[y];
            struct Job { int k; int want_fire; uint8_t fired; };
            std::vector<Job> jobs;
            jobs.reserve(pool.size());

            for (int k : pool) {
                if (!cache.clause_dropped.empty() && cache.clause_dropped[k]) continue;
                if (!rng.bernoulli(num, den)) continue;
                uint8_t fired = (cache.clause_act[k] > 0) ? 1 : 0;
                int pol = owner_pol[k];
                int want_fire = pol * target_sign;

                if (compute_back_votes && bank.inc_count[k] > 0) {
                    const auto& lits = bank.clause_lits[k];
                    for (uint32_t code : lits) {
                        int f = static_cast<int>(code >> 1);
                        if (f >= D) continue;
                        int8_t req = (code & 1U) ? int8_t{-1} : int8_t{1};
                        int8_t zv = z_vec[f];
                        if (want_fire > 0 && !fired) {
                            if (zv != req) back_votes[f] += (zv == -req) ? (2 * req) : req;
                        } else if (want_fire < 0 && fired) {
                            if (zv == req) back_votes[f] -= req;
                        } else if (want_fire > 0 && fired) {
                            if (zv == req) back_votes[f] += req;
                        }
                    }
                }

                if (want_fire > 0 || (want_fire < 0 && fired)) {
                    jobs.push_back({k, want_fire, fired});
                }
            }

            const uint64_t base_seed = rng.next_u64();
            const int n_jobs = static_cast<int>(jobs.size());
            #pragma omp parallel for schedule(static) if(n_jobs >= 32)
            for (int j = 0; j < n_jobs; ++j) {
                const auto& jb = jobs[j];
                FastRNG lrng(base_seed ^ (static_cast<uint64_t>(jb.k + 1) * 0x9E3779B97F4A7C15ULL));
                if (jb.want_fire > 0) {
                    bank.feedback_type1_avx2(jb.k, jb.fired, z_vec, lrng);
                } else {
                    bank.feedback_type2_avx2(jb.k, z_vec, lrng);
                }
            }
        };

        update_class(true_label, +1);
        update_class(neg_label, -1);
    }

    // Strictly zero-sum pure-integer Joint-Ensemble Crammer-Singer Margin Refinement
    void update_joint_weights(int true_label,
                              int hardest_wrong,
                              const ForwardCache& cache,
                              uint32_t p_num, uint32_t p_den,
                              int w_max_lim,
                              FastRNG& rng) {
        const int lim = std::max(W_max, w_max_lim);
        const uint32_t eff_den = p_den * static_cast<uint32_t>(grade_cap);
        for (int k : cache.active_clauses) {
            uint32_t eff_num = p_num * static_cast<uint32_t>(cache.clause_act[k]);
            if (eff_num >= eff_den || rng.bernoulli(eff_num, eff_den)) {
                int16_t* wrow = W.data() + static_cast<size_t>(k) * C_PAD;
                if (wrow[true_label] < lim) ++wrow[true_label];
                if (wrow[hardest_wrong] > -lim) --wrow[hardest_wrong];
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
