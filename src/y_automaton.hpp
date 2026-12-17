#pragma once
#include <algorithm>
#include <cstdint>
#include <immintrin.h>
#include <istream>
#include <ostream>
#include <vector>
#include "rng.hpp"

namespace dttm {

// Asymmetric Polarized Ternary Tsetlin Automaton Clause Bank (AVX2-Accelerated).
//
// Each feature f in clause k has a single signed int8_t state s in [-64, +63]:
//   s >=  INC_THRESH  -> ARM_POS (+1, include x)
//   s <= -INC_THRESH  -> ARM_NEG (-1, include NOT x)
//   |s| < INC_THRESH  -> ARM_IGN (0,  ignore; s == 0 is deepest ignore!)
//
// Performance breakthrough for deep vision:
//   - Maintains a compact per-clause active-literal list `clause_lits[k]` (each entry packs
//     `(f << 1) | is_neg`), synced in O(1) via swap-remove whenever an automaton crosses +/-16.
//   - Enables AVX2 32-patches-at-a-time Kleene evaluation (`_mm256_adds_epi8`), evaluating
//     a clause across 32 spatial patches in ~20 CPU cycles AND returning both the exact
//     firing mask AND the exact highest-scoring near-miss patch index!
struct TernaryClauseBank {
    static constexpr uint8_t ARM_IGN = 0;
    static constexpr uint8_t ARM_POS = 1;
    static constexpr uint8_t ARM_NEG = 2;

    static constexpr int8_t INC_THRESH = 16; // [-15 .. +15] = IGNORE, >= +16 = POS, <= -16 = NEG
    static constexpr int8_t MIN_STATE = -64;
    static constexpr int8_t MAX_STATE = 63;

    int K = 0;        // Number of clauses
    int D = 0;        // Number of ternary input features
    int n_words = 0;  // ceil(D / 64)

    // Hyperparameters (pure integer)
    uint32_t spec_num = 15;
    uint32_t spec_den = 16;
    int max_contra = 0;
    int abstain_num = 1;
    int abstain_den = 2;
    bool kleene_counting = true; // match=+1, abstain=0, contra=-2
    int max_included = 32;

    std::vector<int8_t> states;         // [K * D]
    std::vector<uint64_t> mask_pos;     // [K * n_words]
    std::vector<uint64_t> mask_neg;     // [K * n_words]
    std::vector<uint16_t> inc_count;    // [K]

    // Compact sparse active-literal list per clause for AVX2 evaluation:
    // Each uint32_t encodes (f << 1) | (arm == ARM_NEG ? 1 : 0).
    // lit_pos[k * D + f] holds index inside clause_lits[k] (or -1 if IGN) for O(1) swap-remove!
    std::vector<std::vector<uint32_t>> clause_lits;
    std::vector<int16_t> lit_pos;       // [K * D]

    static inline uint8_t state_to_arm(int8_t s) {
        if (s >= INC_THRESH) return ARM_POS;
        if (s <= -INC_THRESH) return ARM_NEG;
        return ARM_IGN;
    }

    void init(int num_clauses, int num_features, FastRNG& rng,
              uint32_t s_num = 15, uint32_t s_den = 16,
              int max_inc = 32, int abs_num = 1, int abs_den = 2, int max_c = 0,
              int init_radius = 12, bool use_counting = true) {
        K = num_clauses;
        D = num_features;
        n_words = (D + 63) / 64;
        spec_num = s_num;
        spec_den = s_den;
        max_included = max_inc;
        abstain_num = abs_num;
        abstain_den = abs_den;
        max_contra = max_c;
        kleene_counting = use_counting;

        states.resize(static_cast<size_t>(K) * D);
        mask_pos.assign(static_cast<size_t>(K) * n_words, 0ULL);
        mask_neg.assign(static_cast<size_t>(K) * n_words, 0ULL);
        inc_count.assign(K, 0);

        clause_lits.assign(K, {});
        for (int k = 0; k < K; ++k) clause_lits[k].reserve(std::max(16, max_inc + 4));
        lit_pos.assign(static_cast<size_t>(K) * D, -1);

        int rad = std::clamp(init_radius, 0, static_cast<int>(INC_THRESH) - 1);
        uint32_t span = static_cast<uint32_t>(2 * rad + 1);
        for (int k = 0; k < K; ++k) {
            int8_t* st = states.data() + static_cast<size_t>(k) * D;
            for (int f = 0; f < D; ++f) {
                st[f] = static_cast<int8_t>(static_cast<int>(rng.bounded(span)) - rad);
            }
        }
    }

    inline void sync_arm_transition(int k, int f, uint8_t old_arm, uint8_t new_arm) {
        if (old_arm == new_arm) return;
        int w = f >> 6;
        uint64_t bit = 1ULL << (f & 63);
        uint64_t* cp = mask_pos.data() + static_cast<size_t>(k) * n_words;
        uint64_t* cn = mask_neg.data() + static_cast<size_t>(k) * n_words;
        int16_t* lp = lit_pos.data() + static_cast<size_t>(k) * D;
        auto& lits = clause_lits[k];

        if (old_arm == ARM_POS) {
            cp[w] &= ~bit;
            --inc_count[k];
        } else if (old_arm == ARM_NEG) {
            cn[w] &= ~bit;
            --inc_count[k];
        }

        if (old_arm != ARM_IGN && new_arm == ARM_IGN) {
            // O(1) swap-remove from active literal list
            int16_t idx = lp[f];
            if (idx >= 0) {
                uint32_t last_code = lits.back();
                lits[idx] = last_code;
                lp[last_code >> 1] = idx;
                lits.pop_back();
                lp[f] = -1;
            }
        }

        if (new_arm == ARM_POS) {
            cp[w] |= bit;
            ++inc_count[k];
            uint32_t code = static_cast<uint32_t>(f) << 1;
            if (old_arm == ARM_IGN) {
                lp[f] = static_cast<int16_t>(lits.size());
                lits.push_back(code);
            } else {
                lits[lp[f]] = code;
            }
        } else if (new_arm == ARM_NEG) {
            cn[w] |= bit;
            ++inc_count[k];
            uint32_t code = (static_cast<uint32_t>(f) << 1) | 1U;
            if (old_arm == ARM_IGN) {
                lp[f] = static_cast<int16_t>(lits.size());
                lits.push_back(code);
            } else {
                lits[lp[f]] = code;
            }
        }
    }

    inline void set_state(int k, int f, int8_t new_s) {
        int8_t& slot = states[static_cast<size_t>(k) * D + f];
        uint8_t old_arm = state_to_arm(slot);
        slot = new_s;
        uint8_t new_arm = state_to_arm(new_s);
        if (old_arm != new_arm) {
            sync_arm_transition(k, f, old_arm, new_arm);
        }
    }

    inline void set_arm_hub(int k, int f, uint8_t /*old_arm*/, uint8_t new_arm) {
        int8_t ns = (new_arm == ARM_POS) ? INC_THRESH
                  : (new_arm == ARM_NEG) ? static_cast<int8_t>(-INC_THRESH)
                  : int8_t{0};
        set_state(k, f, ns);
    }

    // Exact Kleene counting threshold: minimum required score = ceil(inc * abstain_num / abstain_den), >= 1.
    inline int kleene_threshold(int inc) const {
        int th = (inc * abstain_num + abstain_den - 1) / abstain_den;
        return th < 1 ? 1 : th;
    }

    // Sparse literal-list Kleene evaluation for single vector z in {-1, 0, +1}^D (e.g. FlatHead!).
    // Touches ONLY the ~25 active literals of clause k instead of scanning 32 uint64_t words!
    inline uint8_t eval_clause_sparse(int k, const int8_t* z) const {
        const auto& lits = clause_lits[k];
        const int inc = static_cast<int>(lits.size());
        if (inc == 0) return 1;

        int score = 0;
        for (int i = 0; i < inc; ++i) {
            uint32_t code = lits[i];
            int8_t zv = z[code >> 1];
            if (zv != 0) {
                bool is_neg = (code & 1U) != 0;
                bool match = is_neg ? (zv < 0) : (zv > 0);
                score += match ? 1 : -2;
            }
        }
        return (score >= kleene_threshold(inc)) ? 1 : 0;
    }

    // Hardware POPCNT Kleene 3-valued clause evaluation (single bit-packed vector).
    inline uint8_t eval_clause(int k, const uint64_t* z_pos, const uint64_t* z_neg) const {
        uint16_t inc = inc_count[k];
        if (inc == 0) return 1;

        const uint64_t* cp = mask_pos.data() + static_cast<size_t>(k) * n_words;
        const uint64_t* cn = mask_neg.data() + static_cast<size_t>(k) * n_words;

        int contra = 0;
        int matches = 0;
        if (kleene_counting) {
            int max_c_early = (static_cast<int>(inc) * (abstain_den - abstain_num)) / (3 * abstain_den);
            for (int w = 0; w < n_words; ++w) {
                uint64_t cb = (cp[w] & z_neg[w]) | (cn[w] & z_pos[w]);
                contra += __builtin_popcountll(cb);
                if (contra > max_c_early) return 0;
                uint64_t mb = (cp[w] & z_pos[w]) | (cn[w] & z_neg[w]);
                matches += __builtin_popcountll(mb);
            }
            if (matches == 0) return 0;
            int score = matches - 2 * contra;
            return (score > 0 && score * abstain_den >= static_cast<int>(inc) * abstain_num) ? 1 : 0;
        } else {
            for (int w = 0; w < n_words; ++w) {
                uint64_t cb = (cp[w] & z_neg[w]) | (cn[w] & z_pos[w]);
                contra += __builtin_popcountll(cb);
                if (contra > max_contra) return 0;
                uint64_t mb = (cp[w] & z_pos[w]) | (cn[w] & z_neg[w]);
                matches += __builtin_popcountll(mb);
            }
            if (matches == 0) return 0;
            int abstains = static_cast<int>(inc) - matches - contra;
            return (abstains * abstain_den <= static_cast<int>(inc) * abstain_num) ? 1 : 0;
        }
    }

    // =========================================================================
    // AVX2 32-Patches-at-a-Time Vectorized Kleene Clause Evaluator!
    // =========================================================================
    // `lut` is a transposed score table of layout [2 * D][stride32] where:
    //   row (f << 1)     [p] = +1 if z[p][f]==+1,  0 if 0,  -2 if -1
    //   row (f << 1) | 1 [p] = +1 if z[p][f]==-1,  0 if 0,  -2 if +1
    //   with stride32 = ((n_pos + 31) & ~31), 32-byte aligned, padding lanes = -128.
    //
    // Evaluates clause k across ALL `n_pos` spatial patches in ~20 AVX2 instructions!
    // Writes exact 0/1 firing result into `out_fire[0..n_pos-1]` (if non-null) and returns
    // total firing count. Also optionally returns `best_pos_out` (highest Kleene score patch
    // across all n_pos patches — directly enabling Near-Miss Discrete Clause Target-Prop!).
    inline int eval_clause_avx2_patches(int k,
                                        const int8_t* lut,
                                        int stride32,
                                        int n_pos,
                                        uint8_t* out_fire,
                                        int* first_fire_pos = nullptr,
                                        int* best_pos_out = nullptr,
                                        int* best_score_out = nullptr) const {
        const auto& lits = clause_lits[k];
        const int inc = static_cast<int>(lits.size());
        if (inc == 0) {
            if (out_fire) std::fill(out_fire, out_fire + n_pos, 1);
            if (first_fire_pos) *first_fire_pos = 0;
            if (best_pos_out) *best_pos_out = 0;
            if (best_score_out) *best_score_out = 0;
            return n_pos;
        }

        // Exact int8 threshold: fire iff score >= th  <=>  score > (th - 1)
        const int th_minus_1 = std::min(126, kleene_threshold(inc) - 1);
        const __m256i v_th = _mm256_set1_epi8(static_cast<char>(th_minus_1));
        const uint32_t* lit_ptr = lits.data();

        int total_fires = 0;
        int first_p = -1;
        int best_p = 0;
        int best_sc = -128;

        alignas(32) int8_t score_buf[32];

        for (int base = 0; base < n_pos; base += 32) {
            __m256i acc = _mm256_setzero_si256();
            for (int i = 0; i < inc; ++i) {
                const int8_t* row = lut + static_cast<size_t>(lit_ptr[i]) * stride32 + base;
                acc = _mm256_adds_epi8(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row)));
            }

            __m256i cmp = _mm256_cmpgt_epi8(acc, v_th);
            uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(cmp));
            int rem = n_pos - base;
            if (rem < 32) {
                mask &= (1U << rem) - 1U;
            }

            if (out_fire) {
                // Fast write of 0/1 fire flags
                if (mask == 0) {
                    std::fill(out_fire + base, out_fire + base + std::min(32, rem), 0);
                } else {
                    int lim = std::min(32, rem);
                    for (int b = 0; b < lim; ++b) {
                        out_fire[base + b] = static_cast<uint8_t>((mask >> b) & 1U);
                    }
                }
            }

            if (mask != 0) {
                if (first_p < 0) first_p = base + __builtin_ctz(mask);
                total_fires += __builtin_popcount(mask);
            }

            if (best_pos_out) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(score_buf), acc);
                int lim = std::min(32, rem);
                for (int b = 0; b < lim; ++b) {
                    if (score_buf[b] > best_sc) {
                        best_sc = score_buf[b];
                        best_p = base + b;
                    }
                }
            }
        }

        if (first_fire_pos) *first_fire_pos = first_p;
        if (best_pos_out) *best_pos_out = best_p;
        if (best_score_out) *best_score_out = best_sc;
        return total_fires;
    }

    inline void eval_all(const uint64_t* z_pos, const uint64_t* z_neg,
                         std::vector<uint8_t>& out_bits,
                         std::vector<int>& active_out) const {
        out_bits.resize(K);
        active_out.clear();
        for (int k = 0; k < K; ++k) {
            uint8_t f = eval_clause(k, z_pos, z_neg);
            out_bits[k] = f;
            if (f) active_out.push_back(k);
        }
    }

    inline void eval_all_sparse(const int8_t* z,
                                std::vector<uint8_t>& out_bits,
                                std::vector<int>& active_out) const {
        out_bits.resize(K);
        active_out.clear();
        for (int k = 0; k < K; ++k) {
            uint8_t f = eval_clause_sparse(k, z);
            out_bits[k] = f;
            if (f) active_out.push_back(k);
        }
    }

    // Graded Kleene Clipped-ReLU sparse evaluator for single vector z in {-1, 0, +1}^D.
    // Returns 0 if missed, else clamp(score - th + 1, 1, grade_cap) — pure integer FPTM superposition!
    inline uint8_t eval_clause_sparse_graded(int k, const int8_t* z, int grade_cap = 4) const {
        const auto& lits = clause_lits[k];
        const int inc = static_cast<int>(lits.size());
        if (inc == 0) return 1;

        int score = 0;
        for (int i = 0; i < inc; ++i) {
            uint32_t code = lits[i];
            int8_t zv = z[code >> 1];
            if (zv != 0) {
                bool is_neg = (code & 1U) != 0;
                bool match = is_neg ? (zv < 0) : (zv > 0);
                score += match ? 1 : -2;
            }
        }
        int th = kleene_threshold(inc);
        if (score < th) return 0;
        int g = score - th + 1;
        return static_cast<uint8_t>(g > grade_cap ? grade_cap : g);
    }

    // Pure-integer deterministic SplitMix64 Drop-Clause mask (zero floats, ~3 CPU cycles!)
    static inline bool drop_clause_skip(uint64_t seed, int k, uint32_t drop_num, uint32_t drop_den) {
        if (seed == 0 || drop_num == 0 || drop_den <= 1) return false;
        uint64_t z = seed ^ (static_cast<uint64_t>(k + 1) * 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        if ((drop_den & (drop_den - 1)) == 0) {
            return (static_cast<uint32_t>(z) & (drop_den - 1U)) < drop_num;
        }
        return (static_cast<uint32_t>(z) % drop_den) < drop_num;
    }

    inline void eval_all_sparse_graded(const int8_t* z,
                                       int grade_cap,
                                       std::vector<uint8_t>& out_act,
                                       std::vector<int>& active_out,
                                       uint64_t drop_seed = 0,
                                       uint32_t drop_num = 0,
                                       uint32_t drop_den = 0,
                                       std::vector<uint8_t>* dropped_out = nullptr) const {
        out_act.resize(K);
        active_out.clear();
        const bool do_drop = (drop_seed != 0 && drop_num > 0 && drop_den > 1);
        if (dropped_out) dropped_out->assign(K, 0);
        for (int k = 0; k < K; ++k) {
            if (do_drop && drop_clause_skip(drop_seed, k, drop_num, drop_den)) {
                out_act[k] = 0;
                if (dropped_out) (*dropped_out)[k] = 1;
                continue;
            }
            uint8_t g = eval_clause_sparse_graded(k, z, grade_cap);
            out_act[k] = g;
            if (g) active_out.push_back(k);
        }
    }

    // =========================================================================
    // v5 AVX2 Graded Kleene Clipped-ReLU + 8-Bin Spatial Pyramid Evaluator!
    // =========================================================================
    // Evaluates clause k across ALL `n_pos` patches in AVX2 and pools graded strengths
    //   graded[p] = clamp(score[p] - th + 1, 0, grade_cap)
    // directly into 8 pure-integer spatial bins:
    //   [0=TL, 1=TR, 2=BL, 3=BR, 4=TopThird, 5=MidThird, 6=BotThird, 7=Global]
    // with ZERO extra clause evaluations!
    inline int eval_clause_avx2_patches_quad(int k,
                                             const int8_t* lut,
                                             int stride32,
                                             int n_pos,
                                             const uint8_t* pos_quad_mask,
                                             int grade_cap,
                                             int quad_cap,
                                             int global_cap,
                                             uint8_t quad_out[8],
                                             uint8_t* out_fire = nullptr,
                                             int* first_fire_pos = nullptr,
                                             int* best_pos_out = nullptr) const {
        const auto& lits = clause_lits[k];
        const int inc = static_cast<int>(lits.size());
        if (inc == 0) {
            for (int q = 0; q < 8; ++q) quad_out[q] = 1;
            if (out_fire) std::fill(out_fire, out_fire + n_pos, 1);
            if (first_fire_pos) *first_fire_pos = 0;
            if (best_pos_out) *best_pos_out = 0;
            return n_pos;
        }

        const int th = kleene_threshold(inc);
        const int th_minus_1 = std::min(126, th - 1);
        const __m256i v_th = _mm256_set1_epi8(static_cast<char>(th_minus_1));
        const uint32_t* lit_ptr = lits.data();

        int qsum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int total_fires = 0;
        int first_p = -1;
        int best_p = 0;
        int best_sc = -128;

        alignas(32) int8_t score_buf[32];

        for (int base = 0; base < n_pos; base += 32) {
            __m256i acc = _mm256_setzero_si256();
            for (int i = 0; i < inc; ++i) {
                const int8_t* row = lut + static_cast<size_t>(lit_ptr[i]) * stride32 + base;
                acc = _mm256_adds_epi8(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row)));
            }

            __m256i cmp = _mm256_cmpgt_epi8(acc, v_th);
            uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(cmp));
            int rem = n_pos - base;
            int lim = rem < 32 ? rem : 32;
            if (rem < 32) {
                mask &= (1U << rem) - 1U;
            }

            if (out_fire) {
                if (mask == 0) {
                    std::fill(out_fire + base, out_fire + base + lim, 0);
                } else {
                    for (int b = 0; b < lim; ++b) {
                        out_fire[base + b] = static_cast<uint8_t>((mask >> b) & 1U);
                    }
                }
            }

            if (mask != 0 || best_pos_out != nullptr) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(score_buf), acc);
            }

            if (mask != 0) {
                if (first_p < 0) first_p = base + __builtin_ctz(mask);
                total_fires += __builtin_popcount(mask);
                uint32_t fm = mask;
                while (fm) {
                    int b = __builtin_ctz(fm);
                    fm &= fm - 1;
                    int p = base + b;
                    int sc = static_cast<int>(score_buf[b]);
                    int g = sc - th_minus_1; // >= 1
                    if (g > grade_cap) g = grade_cap;
                    uint8_t qm = pos_quad_mask[p];
                    if (qm & 1U)  qsum[0] += g;
                    if (qm & 2U)  qsum[1] += g;
                    if (qm & 4U)  qsum[2] += g;
                    if (qm & 8U)  qsum[3] += g;
                    if (qm & 16U) qsum[4] += g;
                    if (qm & 32U) qsum[5] += g;
                    if (qm & 64U) qsum[6] += g;
                    qsum[7] += g;
                }
            }

            if (best_pos_out) {
                for (int b = 0; b < lim; ++b) {
                    if (score_buf[b] > best_sc) {
                        best_sc = score_buf[b];
                        best_p = base + b;
                    }
                }
            }
        }

        if (total_fires > 0) {
            for (int q = 0; q < 7; ++q) {
                quad_out[q] = static_cast<uint8_t>(qsum[q] > quad_cap ? quad_cap : qsum[q]);
            }
            quad_out[7] = static_cast<uint8_t>(qsum[7] > global_cap ? global_cap : qsum[7]);
        } else {
            for (int q = 0; q < 8; ++q) quad_out[q] = 0;
        }
        if (first_fire_pos) *first_fire_pos = first_p;
        if (best_pos_out) *best_pos_out = best_p;
        return total_fires;
    }

    // Fast exact 64-bit Bernoulli(1 / spec_den) mask for power-of-2 spec_den (2, 4, 8, 16, 32, 64).
    static inline uint64_t bernoulli_word(uint32_t num, uint32_t den, FastRNG& rng) {
        if (num == 1 && (den & (den - 1)) == 0 && den >= 2 && den <= 64) {
            uint64_t m = ~0ULL;
            uint32_t d = den;
            while (d > 1) {
                m &= rng.next_u64();
                d >>= 1;
            }
            return m;
        }
        if (num == den - 1 && (den & (den - 1)) == 0 && den >= 2 && den <= 64) {
            return ~bernoulli_word(1, den, rng);
        }
        uint64_t m = 0ULL;
        for (int b = 0; b < 64; ++b) {
            if (rng.bernoulli(num, den)) m |= (1ULL << b);
        }
        return m;
    }

    // =========================================================================
    // v4 Blazing-Fast AVX2 SIMD Automaton Feedback (Artem Hnilov Deterministic Type Ia
    // + High-S Geometric-Skip Type Ib + 32-Byte SIMD Memorize & Type II!)
    // =========================================================================
    // Operates directly on contiguous int8_t z_vec[D] in {-1, 0, +1} — zero bit-packing!
    inline void feedback_type1_avx2(int k, uint8_t fired, const int8_t* z_vec, FastRNG& rng) {
        int8_t* st = states.data() + static_cast<size_t>(k) * D;
        const uint32_t skip_mask = (spec_den >= 2) ? (2U * spec_den - 1U) : 1U;

        if (!fired) {
            // High-S Geometric-Skip Type Ib: touches ONLY ~D/S automata (up to 80x faster!)
            for (int f = static_cast<int>(rng.next_u32() & skip_mask);
                 f < D;
                 f += 1 + static_cast<int>(rng.next_u32() & skip_mask)) {
                int8_t s = st[f];
                if (s != 0) {
                    set_state(k, f, static_cast<int8_t>(s > 0 ? s - 1 : s + 1));
                }
            }
            return;
        }

        // Fired == 1: Deterministic Type Ia memorize (Artem's rule!) + High-S sparse forget
        if (max_included > 0 && inc_count[k] >= max_included) {
            // At literal budget L: deepen only the ~32 active included literals in O(L)!
            const auto& lits = clause_lits[k];
            for (uint32_t code : lits) {
                int f = static_cast<int>(code >> 1);
                int8_t zv = z_vec[f];
                if (zv == 0) continue;
                int8_t s = st[f];
                if (s > 0 && zv > 0 && s < MAX_STATE) st[f] = static_cast<int8_t>(s + 1);
                else if (s < 0 && zv < 0 && s > MIN_STATE) st[f] = static_cast<int8_t>(s - 1);
            }
        } else {
            // Under budget: 32-byte AVX2 SIMD memorize scan (only falls back on rare ±15->±16 crossings!)
            const __m256i v_zero  = _mm256_setzero_si256();
            const __m256i v_min   = _mm256_set1_epi8(MIN_STATE);
            const __m256i v_max   = _mm256_set1_epi8(MAX_STATE);
            const __m256i v_pos15 = _mm256_set1_epi8(INC_THRESH - 1);
            const __m256i v_neg15 = _mm256_set1_epi8(-(INC_THRESH - 1));

            int f = 0;
            for (; f + 32 <= D; f += 32) {
                __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st + f));
                __m256i vz = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(z_vec + f));

                __m256i vz_pos = _mm256_cmpgt_epi8(vz, v_zero);
                __m256i vz_neg = _mm256_cmpgt_epi8(v_zero, vz);
                __m256i s_neg  = _mm256_cmpgt_epi8(v_zero, vs);
                __m256i s_pos  = _mm256_cmpgt_epi8(vs, v_zero);

                __m256i inc_pos = _mm256_andnot_si256(s_neg, vz_pos); // z==+1 && s>=0 (0xFF -> -1)
                __m256i inc_neg = _mm256_andnot_si256(s_pos, vz_neg); // z==-1 && s<=0 (0xFF -> -1)

                __m256i cr_pos = _mm256_and_si256(_mm256_cmpeq_epi8(vs, v_pos15), inc_pos);
                __m256i cr_neg = _mm256_and_si256(_mm256_cmpeq_epi8(vs, v_neg15), inc_neg);
                uint32_t cross_mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_or_si256(cr_pos, cr_neg)));

                if (cross_mask == 0) {
                    __m256i vn = _mm256_add_epi8(_mm256_sub_epi8(vs, inc_pos), inc_neg);
                    vn = _mm256_min_epi8(_mm256_max_epi8(vn, v_min), v_max);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(st + f), vn);
                } else {
                    for (int b = 0; b < 32; ++b) {
                        int idx = f + b;
                        int8_t s = st[idx];
                        int8_t zv = z_vec[idx];
                        if (zv == 0) continue;
                        if ((s >= 0 && zv > 0) || (s <= 0 && zv < 0)) {
                            bool would_enter = (s == INC_THRESH - 1 && zv > 0) || (s == -(INC_THRESH - 1) && zv < 0);
                            if (would_enter && max_included > 0 && inc_count[k] >= max_included) continue;
                            int ns = std::clamp(static_cast<int>(s) + zv, static_cast<int>(MIN_STATE), static_cast<int>(MAX_STATE));
                            set_state(k, idx, static_cast<int8_t>(ns));
                        }
                    }
                }
            }
            for (; f < D; ++f) {
                int8_t s = st[f];
                int8_t zv = z_vec[f];
                if (zv == 0) continue;
                if ((s >= 0 && zv > 0) || (s <= 0 && zv < 0)) {
                    bool would_enter = (s == INC_THRESH - 1 && zv > 0) || (s == -(INC_THRESH - 1) && zv < 0);
                    if (would_enter && max_included > 0 && inc_count[k] >= max_included) continue;
                    int ns = std::clamp(static_cast<int>(s) + zv, static_cast<int>(MIN_STATE), static_cast<int>(MAX_STATE));
                    set_state(k, f, static_cast<int8_t>(ns));
                }
            }
        }

        // High-S sparse forget on opposing/abstain features (keeps clauses general!)
        for (int f = static_cast<int>(rng.next_u32() & skip_mask);
             f < D;
             f += 1 + static_cast<int>(rng.next_u32() & skip_mask)) {
            int8_t s = st[f];
            if (s == 0) continue;
            int8_t zv = z_vec[f];
            if (zv == 0 || (s > 0 && zv < 0) || (s < 0 && zv > 0)) {
                set_state(k, f, static_cast<int8_t>(s > 0 ? s - 1 : s + 1));
            }
        }
    }

    // AVX2 32-byte SIMD Type II feedback (clause FIRED falsely -> push ignored states toward -z)
    inline void feedback_type2_avx2(int k, const int8_t* z_vec, FastRNG& rng) {
        const int budget2 = (max_included > 0) ? (max_included + 2) : 0;
        if (budget2 > 0 && inc_count[k] >= budget2) return;

        int8_t* st = states.data() + static_cast<size_t>(k) * D;
        const __m256i v_zero  = _mm256_setzero_si256();
        const __m256i v_pos15 = _mm256_set1_epi8(INC_THRESH - 1);
        const __m256i v_neg15 = _mm256_set1_epi8(-(INC_THRESH - 1));
        const __m256i v_pos16 = _mm256_set1_epi8(INC_THRESH);
        const __m256i v_neg16 = _mm256_set1_epi8(-INC_THRESH);

        int f = 0;
        for (; f + 32 <= D; f += 32) {
            __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st + f));
            __m256i vz = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(z_vec + f));
            __m256i vblk = _mm256_sub_epi8(v_zero, vz); // -z

            __m256i is_ign = _mm256_and_si256(_mm256_cmpgt_epi8(vs, v_neg16), _mm256_cmpgt_epi8(v_pos16, vs));
            __m256i blk_pos = _mm256_and_si256(is_ign, _mm256_cmpgt_epi8(vblk, v_zero));
            __m256i blk_neg = _mm256_and_si256(is_ign, _mm256_cmpgt_epi8(v_zero, vblk));

            __m256i inc_pos = _mm256_andnot_si256(_mm256_cmpgt_epi8(v_zero, vs), blk_pos); // blk==+1 && s>=0
            __m256i inc_neg = _mm256_andnot_si256(_mm256_cmpgt_epi8(vs, v_zero), blk_neg); // blk==-1 && s<=0

            __m256i cr_pos = _mm256_and_si256(_mm256_cmpeq_epi8(vs, v_pos15), inc_pos);
            __m256i cr_neg = _mm256_and_si256(_mm256_cmpeq_epi8(vs, v_neg15), inc_neg);
            uint32_t cross_mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_or_si256(cr_pos, cr_neg)));

            if (cross_mask == 0) {
                __m256i vn = _mm256_add_epi8(_mm256_sub_epi8(vs, inc_pos), inc_neg);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(st + f), vn);
            } else {
                for (int b = 0; b < 32; ++b) {
                    int idx = f + b;
                    int8_t s = st[idx];
                    if (state_to_arm(s) != ARM_IGN) continue;
                    int8_t zv = z_vec[idx];
                    if (zv == 0) continue;
                    int8_t blk = static_cast<int8_t>(-zv);
                    if ((s >= 0 && blk > 0) || (s <= 0 && blk < 0)) {
                        int ns = static_cast<int>(s) + blk;
                        if (state_to_arm(static_cast<int8_t>(ns)) != ARM_IGN && budget2 > 0 && inc_count[k] >= budget2) {
                            continue;
                        }
                        set_state(k, idx, static_cast<int8_t>(ns));
                    }
                }
            }
        }
        for (; f < D; ++f) {
            int8_t s = st[f];
            if (state_to_arm(s) != ARM_IGN) continue;
            int8_t zv = z_vec[f];
            if (zv == 0) continue;
            int8_t blk = static_cast<int8_t>(-zv);
            if ((s >= 0 && blk > 0) || (s <= 0 && blk < 0)) {
                int ns = static_cast<int>(s) + blk;
                if (state_to_arm(static_cast<int8_t>(ns)) != ARM_IGN && budget2 > 0 && inc_count[k] >= budget2) {
                    continue;
                }
                set_state(k, f, static_cast<int8_t>(ns));
            }
        }

        // Rare opposing-lean flip toward -z (keeps ignore basin flexible)
        const uint32_t skip_mask = (spec_den >= 2) ? (2U * spec_den - 1U) : 1U;
        for (int idx = static_cast<int>(rng.next_u32() & skip_mask);
             idx < D;
             idx += 1 + static_cast<int>(rng.next_u32() & skip_mask)) {
            int8_t s = st[idx];
            if (state_to_arm(s) != ARM_IGN) continue;
            int8_t zv = z_vec[idx];
            if (zv == 0) continue;
            int8_t blk = static_cast<int8_t>(-zv);
            if ((s > 0 && blk < 0) || (s < 0 && blk > 0)) {
                set_state(k, idx, static_cast<int8_t>(s + blk));
            }
        }
    }

    // Type I feedback (legacy bit-packed path, preserved for unit tests)
    void feedback_type1(int k, uint8_t fired,
                        const uint64_t* z_pos, const uint64_t* z_neg,
                        FastRNG& rng) {
        int8_t* st = states.data() + static_cast<size_t>(k) * D;
        const uint32_t forget_num = spec_den - spec_num;

        if (fired) {
            for (int w = 0; w < n_words; ++w) {
                uint64_t f_mask = bernoulli_word(forget_num, spec_den, rng);
                uint64_t s_mask = ~f_mask;
                uint64_t zp_w = z_pos[w];
                uint64_t zn_w = z_neg[w];
                int base = w << 6;
                int lim = std::min(64, D - base);

                for (int b = 0; b < lim; ++b) {
                    int f = base + b;
                    int8_t s = st[f];
                    uint64_t bit = 1ULL << b;
                    int8_t zv = (zp_w & bit) ? 1 : ((zn_w & bit) ? -1 : 0);

                    if (zv == 0) {
                        if (s != 0 && (f_mask & bit)) {
                            set_state(k, f, static_cast<int8_t>(s > 0 ? s - 1 : s + 1));
                        }
                        continue;
                    }

                    bool under_budget = (max_included <= 0) || (inc_count[k] < max_included);
                    if (s == 0) {
                        if (under_budget && (s_mask & bit)) {
                            set_state(k, f, zv);
                        }
                    } else if ((s > 0 && zv > 0) || (s < 0 && zv < 0)) {
                        uint8_t cur_arm = state_to_arm(s);
                        bool would_enter = (cur_arm == ARM_IGN) &&
                                           ((s == INC_THRESH - 1 && zv > 0) || (s == -(INC_THRESH - 1) && zv < 0));
                        if ((!would_enter || under_budget) && (s_mask & bit)) {
                            int ns = static_cast<int>(s) + zv;
                            ns = std::clamp(ns, static_cast<int>(MIN_STATE), static_cast<int>(MAX_STATE));
                            set_state(k, f, static_cast<int8_t>(ns));
                        }
                    } else {
                        if (f_mask & bit) {
                            set_state(k, f, static_cast<int8_t>(s + zv));
                        }
                    }
                }
            }
        } else {
            for (int w = 0; w < n_words; ++w) {
                uint64_t f_mask = bernoulli_word(forget_num, spec_den, rng);
                int base = w << 6;
                while (f_mask) {
                    int b = __builtin_ctzll(f_mask);
                    f_mask &= f_mask - 1;
                    int f = base + b;
                    if (f >= D) break;
                    int8_t s = st[f];
                    if (s != 0) {
                        set_state(k, f, static_cast<int8_t>(s > 0 ? s - 1 : s + 1));
                    }
                }
            }
        }
    }

    // Type II feedback (legacy bit-packed path, preserved for unit tests)
    void feedback_type2(int k, const uint64_t* z_pos, const uint64_t* z_neg, FastRNG& rng) {
        int8_t* st = states.data() + static_cast<size_t>(k) * D;
        const int budget2 = (max_included > 0) ? (max_included + 2) : 0;
        const uint32_t forget_num = spec_den - spec_num;

        for (int w = 0; w < n_words; ++w) {
            uint64_t f_mask = bernoulli_word(forget_num, spec_den, rng);
            uint64_t zp_w = z_pos[w];
            uint64_t zn_w = z_neg[w];
            uint64_t active_w = zp_w | zn_w;
            int base = w << 6;
            while (active_w) {
                int b = __builtin_ctzll(active_w);
                active_w &= active_w - 1;
                int f = base + b;
                if (f >= D) break;
                int8_t s = st[f];
                if (state_to_arm(s) != ARM_IGN) continue;

                uint64_t bit = 1ULL << b;
                int8_t zv = (zp_w & bit) ? 1 : -1;
                int8_t blk = static_cast<int8_t>(-zv);
                bool matches_lean = (s == 0) || (s > 0 && blk > 0) || (s < 0 && blk < 0);
                if (!matches_lean && !(f_mask & bit)) continue;

                int ns = static_cast<int>(s) + blk;
                uint8_t next_arm = state_to_arm(static_cast<int8_t>(ns));
                if (next_arm != ARM_IGN && budget2 > 0 && inc_count[k] >= budget2) {
                    continue;
                }
                set_state(k, f, static_cast<int8_t>(ns));
            }
        }
    }

    int avg_included_x10() const {
        long long tot = 0;
        for (int k = 0; k < K; ++k) tot += inc_count[k];
        return K > 0 ? static_cast<int>((tot * 10) / K) : 0;
    }

    void save_bin(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(states.data()), states.size() * sizeof(int8_t));
    }

    void load_bin(std::istream& is) {
        is.read(reinterpret_cast<char*>(states.data()), states.size() * sizeof(int8_t));
        // Rebuild exact bitmasks, inc_count, and sparse literal lists from states
        mask_pos.assign(static_cast<size_t>(K) * n_words, 0ULL);
        mask_neg.assign(static_cast<size_t>(K) * n_words, 0ULL);
        inc_count.assign(K, 0);
        clause_lits.assign(K, {});
        lit_pos.assign(static_cast<size_t>(K) * D, -1);
        for (int k = 0; k < K; ++k) {
            clause_lits[k].reserve(std::max(16, max_included + 4));
            const int8_t* st = states.data() + static_cast<size_t>(k) * D;
            uint64_t* cp = mask_pos.data() + static_cast<size_t>(k) * n_words;
            uint64_t* cn = mask_neg.data() + static_cast<size_t>(k) * n_words;
            int16_t* lp = lit_pos.data() + static_cast<size_t>(k) * D;
            for (int f = 0; f < D; ++f) {
                uint8_t arm = state_to_arm(st[f]);
                if (arm == ARM_IGN) continue;
                int w = f >> 6;
                uint64_t bit = 1ULL << (f & 63);
                ++inc_count[k];
                lp[f] = static_cast<int16_t>(clause_lits[k].size());
                if (arm == ARM_POS) {
                    cp[w] |= bit;
                    clause_lits[k].push_back(static_cast<uint32_t>(f) << 1);
                } else {
                    cn[w] |= bit;
                    clause_lits[k].push_back((static_cast<uint32_t>(f) << 1) | 1U);
                }
            }
        }
    }
};

// Builds the transposed Kleene AVX2 score lookup table from bit-packed patches!
// lut_out layout: [2 * D][stride32] where stride32 = ((n_pos + 31) & ~31).
//   row (f << 1)     [p] = +1 if z_pos[p,f], -2 if z_neg[p,f], else 0
//   row (f << 1) | 1 [p] = +1 if z_neg[p,f], -2 if z_pos[p,f], else 0
inline void build_kleene_avx2_lut_from_bits(const uint64_t* patch_pos,
                                            const uint64_t* patch_neg,
                                            int n_pos, int D, int n_words,
                                            std::vector<int8_t>& lut_out,
                                            int& stride32_out) {
    stride32_out = (n_pos + 31) & ~31;
    lut_out.assign(static_cast<size_t>(2 * D) * stride32_out, 0);

    for (int p = 0; p < n_pos; ++p) {
        const uint64_t* zp = patch_pos + static_cast<size_t>(p) * n_words;
        const uint64_t* zn = patch_neg + static_cast<size_t>(p) * n_words;
        for (int w = 0; w < n_words; ++w) {
            uint64_t pw = zp[w];
            int base = w << 6;
            while (pw) {
                int b = __builtin_ctzll(pw);
                pw &= pw - 1;
                int f = base + b;
                if (f < D) {
                    lut_out[static_cast<size_t>(f << 1) * stride32_out + p] = 1;
                    lut_out[static_cast<size_t>((f << 1) | 1) * stride32_out + p] = -2;
                }
            }
            uint64_t nw = zn[w];
            while (nw) {
                int b = __builtin_ctzll(nw);
                nw &= nw - 1;
                int f = base + b;
                if (f < D) {
                    lut_out[static_cast<size_t>(f << 1) * stride32_out + p] = -2;
                    lut_out[static_cast<size_t>((f << 1) | 1) * stride32_out + p] = 1;
                }
            }
        }
    }
}

} // namespace dttm
