#pragma once
#include <algorithm>
#include <cstdint>
#include <immintrin.h>
#include <istream>
#include <ostream>
#include <vector>
#include "utm_rng.hpp"

namespace utm {

// Unified 3-Way Ternary Y-Automaton Clause Bank (AVX2-Accelerated, Zero Legacy Bitmasks!).
//
// Each candidate feature f in clause k has a single signed int8_t state in [-64, +63]:
//   s >=  INC_THRESH (+16) -> ARM_POS (+1, include x)
//   s <= -INC_THRESH (-16) -> ARM_NEG (-1, include NOT x)
//   |s| < INC_THRESH       -> ARM_IGN (0,  ignore; s == 0 is deepest ignore)
//
// Key Upgrade: Per-clause Contiguous Feature Subspace `[sub_off[k], sub_off[k] + sub_len[k])`!
//   - Cuts training automaton RAM by 33-50% while staying 100% AVX2-contiguous.
//   - Enables internal multi-modal routing (Shape / Tone-Color / Joint) inside ONE single model!
struct TernaryClauseBank {
    static constexpr uint8_t ARM_IGN = 0;
    static constexpr uint8_t ARM_POS = 1;
    static constexpr uint8_t ARM_NEG = 2;

    static constexpr int8_t INC_THRESH = 16;
    static constexpr int8_t MIN_STATE  = -64;
    static constexpr int8_t MAX_STATE  =  63;

    int K = 0;
    int D = 0; // Full feature space dimension

    uint32_t spec_den = 128;
    int abstain_num = 1;
    int abstain_den = 2;
    int max_included = 40;

    // Variable-length contiguous per-clause automaton slices (packed flat for cache locality!)
    std::vector<int> sub_off;          // [K] starting feature index in full [0..D)
    std::vector<int> sub_len;          // [K] number of candidate features for clause k
    std::vector<size_t> state_base;    // [K] offset into flat `states` & `lit_pos`
    std::vector<int8_t> states;        // [sum_k sub_len[k]]
    std::vector<int16_t> lit_pos;      // [sum_k sub_len[k]] index inside clause_lits[k], or -1
    std::vector<uint16_t> inc_count;   // [K]
    std::vector<std::vector<uint32_t>> clause_lits; // [K] active literals: (global_f << 1) | is_neg

    static inline uint8_t state_to_arm(int8_t s) {
        if (s >= INC_THRESH) return ARM_POS;
        if (s <= -INC_THRESH) return ARM_NEG;
        return ARM_IGN;
    }

    // Initialize with uniform full space OR custom per-clause subspaces
    void init(int num_clauses, int num_features, FastRNG& rng,
              uint32_t s_den = 128, int max_inc = 40,
              int abs_num = 1, int abs_den = 2, int init_radius = 12,
              const std::vector<int>* custom_off = nullptr,
              const std::vector<int>* custom_len = nullptr) {
        K = num_clauses;
        D = num_features;
        spec_den = s_den;
        max_included = max_inc;
        abstain_num = abs_num;
        abstain_den = abs_den;

        sub_off.resize(K);
        sub_len.resize(K);
        state_base.resize(K);
        size_t tot_states = 0;
        for (int k = 0; k < K; ++k) {
            sub_off[k] = custom_off ? (*custom_off)[k] : 0;
            sub_len[k] = custom_len ? (*custom_len)[k] : D;
            state_base[k] = tot_states;
            tot_states += static_cast<size_t>(sub_len[k]);
        }

        states.resize(tot_states);
        lit_pos.assign(tot_states, -1);
        inc_count.assign(K, 0);
        clause_lits.assign(K, {});

        int rad = std::clamp(init_radius, 0, static_cast<int>(INC_THRESH) - 1);
        uint32_t span = static_cast<uint32_t>(2 * rad + 1);
        for (int k = 0; k < K; ++k) {
            clause_lits[k].reserve(std::max(16, max_inc + 4));
            int8_t* st = states.data() + state_base[k];
            int len = sub_len[k];
            for (int j = 0; j < len; ++j) {
                st[j] = static_cast<int8_t>(static_cast<int>(rng.bounded(span)) - rad);
            }
        }
    }

    inline void sync_arm_transition(int k, int local_j, uint8_t old_arm, uint8_t new_arm) {
        if (old_arm == new_arm) return;
        const int global_f = sub_off[k] + local_j;
        int16_t* lp = lit_pos.data() + state_base[k];
        auto& lits = clause_lits[k];

        if (old_arm != ARM_IGN) --inc_count[k];

        if (old_arm != ARM_IGN && new_arm == ARM_IGN) {
            int16_t idx = lp[local_j];
            if (idx >= 0) {
                uint32_t last_code = lits.back();
                lits[idx] = last_code;
                int last_local = static_cast<int>(last_code >> 1) - sub_off[k];
                lp[last_local] = idx;
                lits.pop_back();
                lp[local_j] = -1;
            }
        } else if (old_arm == ARM_IGN && new_arm != ARM_IGN) {
            uint32_t code = (static_cast<uint32_t>(global_f) << 1) | (new_arm == ARM_NEG ? 1U : 0U);
            lp[local_j] = static_cast<int16_t>(lits.size());
            lits.push_back(code);
            ++inc_count[k];
        } else {
            int16_t idx = lp[local_j];
            if (idx >= 0) {
                lits[idx] = (static_cast<uint32_t>(global_f) << 1) | (new_arm == ARM_NEG ? 1U : 0U);
            }
            ++inc_count[k];
        }
    }

    inline void set_state_local(int k, int local_j, int8_t new_s) {
        int8_t& ref = states[state_base[k] + local_j];
        uint8_t old_arm = state_to_arm(ref);
        uint8_t new_arm = state_to_arm(new_s);
        ref = new_s;
        if (old_arm != new_arm) sync_arm_transition(k, local_j, old_arm, new_arm);
    }

    // Re-seed a dead/unused clause cleanly inside its subspace
    void reset_clause(int k, FastRNG& rng, int init_radius = 12) {
        int8_t* st = states.data() + state_base[k];
        int16_t* lp = lit_pos.data() + state_base[k];
        int len = sub_len[k];
        uint32_t span = static_cast<uint32_t>(2 * init_radius + 1);
        for (int j = 0; j < len; ++j) {
            st[j] = static_cast<int8_t>(static_cast<int>(rng.bounded(span)) - init_radius);
            lp[j] = -1;
        }
        inc_count[k] = 0;
        clause_lits[k].clear();
    }

    inline int kleene_threshold(int inc) const {
        int th = (inc * abstain_num + abstain_den - 1) / abstain_den;
        return th < 1 ? 1 : th;
    }

    // Graded Kleene Clipped-ReLU sparse evaluator for single vector z in {-1, 0, +1}^D
    inline uint8_t eval_clause_vec_graded(int k, const int8_t* z, int grade_cap = 4) const {
        const auto& lits = clause_lits[k];
        const int inc = static_cast<int>(lits.size());
        if (inc == 0) return 1;
        int score = 0;
        for (int i = 0; i < inc; ++i) {
            uint32_t code = lits[i];
            int8_t zv = z[code >> 1];
            if (zv != 0) {
                bool is_neg = (code & 1U) != 0;
                score += ((is_neg ? (zv < 0) : (zv > 0)) ? 1 : -2);
            }
        }
        int th = kleene_threshold(inc);
        if (score < th) return 0;
        int g = score - th + 1;
        return static_cast<uint8_t>(g > grade_cap ? grade_cap : g);
    }

    // AVX2 32-Patches-at-a-Time Graded Kleene + 12-Bin Spatial Pyramid Evaluator!
    // Bins: [0..3=TL/TR/BL/BR, 4..6=Top/MidY/Bot, 7..9=Left/MidX/Right, 10=Center, 11=Global]
    inline int eval_clause_avx2_quad(int k,
                                     const int8_t* lut,
                                     int stride32,
                                     int n_pos,
                                     const uint16_t* pos_quad_mask,
                                     int grade_cap,
                                     int quad_cap,
                                     int global_cap,
                                     uint8_t quad_out[12],
                                     uint8_t* out_fire = nullptr,
                                     int* first_fire_pos = nullptr,
                                     int* best_pos_out = nullptr) const {
        const auto& lits = clause_lits[k];
        const int inc = static_cast<int>(lits.size());
        if (inc == 0) {
            for (int q = 0; q < 12; ++q) quad_out[q] = 1;
            if (out_fire) std::fill(out_fire, out_fire + n_pos, 1);
            if (first_fire_pos) *first_fire_pos = 0;
            if (best_pos_out) *best_pos_out = 0;
            return n_pos;
        }

        const int th = kleene_threshold(inc);
        const int th_minus_1 = std::min(126, th - 1);
        const __m256i v_th = _mm256_set1_epi8(static_cast<char>(th_minus_1));
        const uint32_t* lit_ptr = lits.data();

        int qsum[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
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
            const int rem = n_pos - base;
            const int lim = rem < 32 ? rem : 32;
            if (rem < 32) mask &= (1U << rem) - 1U;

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
                if (first_p < 0) first_p = base + ctz32(mask);
                total_fires += popcnt32(mask);
                uint32_t m = mask;
                while (m) {
                    int b = ctz32(m);
                    m &= m - 1U;
                    int p = base + b;
                    int g = static_cast<int>(score_buf[b]) - th + 1;
                    if (g > grade_cap) g = grade_cap;
                    uint16_t qm = pos_quad_mask[p];
                    if (qm & 1U)    qsum[0] += g;
                    if (qm & 2U)    qsum[1] += g;
                    if (qm & 4U)    qsum[2] += g;
                    if (qm & 8U)    qsum[3] += g;
                    if (qm & 16U)   qsum[4] += g;
                    if (qm & 32U)   qsum[5] += g;
                    if (qm & 64U)   qsum[6] += g;
                    if (qm & 128U)  qsum[7] += g;
                    if (qm & 256U)  qsum[8] += g;
                    if (qm & 512U)  qsum[9] += g;
                    if (qm & 1024U) qsum[10] += g;
                    qsum[11] += g;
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
            for (int q = 0; q < 11; ++q) {
                quad_out[q] = static_cast<uint8_t>(qsum[q] > quad_cap ? quad_cap : qsum[q]);
            }
            quad_out[11] = static_cast<uint8_t>(qsum[11] > global_cap ? global_cap : qsum[11]);
        } else {
            for (int q = 0; q < 12; ++q) quad_out[q] = 0;
        }
        if (first_fire_pos) *first_fire_pos = first_p;
        if (best_pos_out) *best_pos_out = best_p;
        return total_fires;
    }

    // AVX2 32-Byte SIMD Type I feedback over clause k's contiguous subspace [sub_off, sub_off + sub_len)
    inline void feedback_type1_avx2(int k, uint8_t fired, const int8_t* z_full, FastRNG& rng) {
        const int off = sub_off[k];
        const int len = sub_len[k];
        int8_t* st = states.data() + state_base[k];
        const int8_t* z_vec = z_full + off;
        const uint32_t skip_mask = (spec_den >= 2) ? (2U * spec_den - 1U) : 1U;

        if (!fired) {
            for (int j = static_cast<int>(rng.next_u32() & skip_mask);
                 j < len;
                 j += 1 + static_cast<int>(rng.next_u32() & skip_mask)) {
                int8_t s = st[j];
                if (s != 0) set_state_local(k, j, static_cast<int8_t>(s > 0 ? s - 1 : s + 1));
            }
            return;
        }

        if (max_included > 0 && inc_count[k] >= max_included) {
            for (uint32_t code : clause_lits[k]) {
                int gf = static_cast<int>(code >> 1);
                int j = gf - off;
                int8_t zv = z_full[gf];
                if (zv == 0) continue; // Kleene-0 no-op!
                int8_t s = st[j];
                if (s > 0 && zv > 0 && s < MAX_STATE) st[j] = static_cast<int8_t>(s + 1);
                else if (s < 0 && zv < 0 && s > MIN_STATE) st[j] = static_cast<int8_t>(s - 1);
            }
        } else {
            const __m256i v_zero  = _mm256_setzero_si256();
            const __m256i v_min   = _mm256_set1_epi8(MIN_STATE);
            const __m256i v_max   = _mm256_set1_epi8(MAX_STATE);
            const __m256i v_pos15 = _mm256_set1_epi8(INC_THRESH - 1);
            const __m256i v_neg15 = _mm256_set1_epi8(-(INC_THRESH - 1));

            int j = 0;
            for (; j + 32 <= len; j += 32) {
                __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st + j));
                __m256i vz = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(z_vec + j));

                __m256i vz_pos = _mm256_cmpgt_epi8(vz, v_zero);
                __m256i vz_neg = _mm256_cmpgt_epi8(v_zero, vz);
                __m256i s_neg  = _mm256_cmpgt_epi8(v_zero, vs);
                __m256i s_pos  = _mm256_cmpgt_epi8(vs, v_zero);

                __m256i inc_pos = _mm256_andnot_si256(s_neg, vz_pos);
                __m256i inc_neg = _mm256_andnot_si256(s_pos, vz_neg);

                __m256i cr_pos = _mm256_and_si256(_mm256_cmpeq_epi8(vs, v_pos15), inc_pos);
                __m256i cr_neg = _mm256_and_si256(_mm256_cmpeq_epi8(vs, v_neg15), inc_neg);
                uint32_t cross_mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_or_si256(cr_pos, cr_neg)));

                if (cross_mask == 0) {
                    __m256i vn = _mm256_add_epi8(_mm256_sub_epi8(vs, inc_pos), inc_neg);
                    vn = _mm256_min_epi8(_mm256_max_epi8(vn, v_min), v_max);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(st + j), vn);
                } else {
                    for (int b = 0; b < 32; ++b) {
                        int jj = j + b;
                        int8_t s = st[jj];
                        int8_t zv = z_vec[jj];
                        if (zv == 0) continue;
                        if ((s >= 0 && zv > 0) || (s <= 0 && zv < 0)) {
                            bool would_enter = (s == INC_THRESH - 1 && zv > 0) || (s == -(INC_THRESH - 1) && zv < 0);
                            if (would_enter && max_included > 0 && inc_count[k] >= max_included) continue;
                            int ns = std::clamp(static_cast<int>(s) + zv, static_cast<int>(MIN_STATE), static_cast<int>(MAX_STATE));
                            set_state_local(k, jj, static_cast<int8_t>(ns));
                        }
                    }
                }
            }
            for (; j < len; ++j) {
                int8_t s = st[j];
                int8_t zv = z_vec[j];
                if (zv == 0) continue;
                if ((s >= 0 && zv > 0) || (s <= 0 && zv < 0)) {
                    bool would_enter = (s == INC_THRESH - 1 && zv > 0) || (s == -(INC_THRESH - 1) && zv < 0);
                    if (would_enter && max_included > 0 && inc_count[k] >= max_included) continue;
                    int ns = std::clamp(static_cast<int>(s) + zv, static_cast<int>(MIN_STATE), static_cast<int>(MAX_STATE));
                    set_state_local(k, j, static_cast<int8_t>(ns));
                }
            }
        }

        // High-S sparse forget ONLY on opposing features (Kleene-0 is strict no-op!)
        for (int j = static_cast<int>(rng.next_u32() & skip_mask);
             j < len;
             j += 1 + static_cast<int>(rng.next_u32() & skip_mask)) {
            int8_t s = st[j];
            if (s == 0) continue;
            int8_t zv = z_vec[j];
            if (zv == 0) continue;
            if ((s > 0 && zv < 0) || (s < 0 && zv > 0)) {
                set_state_local(k, j, static_cast<int8_t>(s > 0 ? s - 1 : s + 1));
            }
        }
    }

    // AVX2 32-Byte SIMD Type II feedback over clause k's contiguous subspace
    inline void feedback_type2_avx2(int k, const int8_t* z_full, FastRNG& rng) {
        const int budget2 = (max_included > 0) ? (max_included + 2) : 0;
        if (budget2 > 0 && inc_count[k] >= budget2) return;

        const int off = sub_off[k];
        const int len = sub_len[k];
        int8_t* st = states.data() + state_base[k];
        const int8_t* z_vec = z_full + off;

        const __m256i v_zero  = _mm256_setzero_si256();
        const __m256i v_pos15 = _mm256_set1_epi8(INC_THRESH - 1);
        const __m256i v_neg15 = _mm256_set1_epi8(-(INC_THRESH - 1));
        const __m256i v_pos16 = _mm256_set1_epi8(INC_THRESH);
        const __m256i v_neg16 = _mm256_set1_epi8(-INC_THRESH);

        int j = 0;
        for (; j + 32 <= len; j += 32) {
            __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st + j));
            __m256i vz = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(z_vec + j));
            __m256i vblk = _mm256_sub_epi8(v_zero, vz);

            __m256i is_ign  = _mm256_and_si256(_mm256_cmpgt_epi8(vs, v_neg16), _mm256_cmpgt_epi8(v_pos16, vs));
            __m256i blk_pos = _mm256_and_si256(is_ign, _mm256_cmpgt_epi8(vblk, v_zero));
            __m256i blk_neg = _mm256_and_si256(is_ign, _mm256_cmpgt_epi8(v_zero, vblk));

            __m256i inc_pos = _mm256_andnot_si256(_mm256_cmpgt_epi8(v_zero, vs), blk_pos);
            __m256i inc_neg = _mm256_andnot_si256(_mm256_cmpgt_epi8(vs, v_zero), blk_neg);

            __m256i cr_pos = _mm256_and_si256(_mm256_cmpeq_epi8(vs, v_pos15), inc_pos);
            __m256i cr_neg = _mm256_and_si256(_mm256_cmpeq_epi8(vs, v_neg15), inc_neg);
            uint32_t cross_mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_or_si256(cr_pos, cr_neg)));

            if (cross_mask == 0) {
                __m256i vn = _mm256_add_epi8(_mm256_sub_epi8(vs, inc_pos), inc_neg);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(st + j), vn);
            } else {
                for (int b = 0; b < 32; ++b) {
                    int jj = j + b;
                    int8_t s = st[jj];
                    if (state_to_arm(s) != ARM_IGN) continue;
                    int8_t zv = z_vec[jj];
                    if (zv == 0) continue;
                    int8_t blk = static_cast<int8_t>(-zv);
                    if ((s >= 0 && blk > 0) || (s <= 0 && blk < 0)) {
                        int ns = static_cast<int>(s) + blk;
                        if (state_to_arm(static_cast<int8_t>(ns)) != ARM_IGN && budget2 > 0 && inc_count[k] >= budget2) continue;
                        set_state_local(k, jj, static_cast<int8_t>(ns));
                    }
                }
            }
        }
        for (; j < len; ++j) {
            int8_t s = st[j];
            if (state_to_arm(s) != ARM_IGN) continue;
            int8_t zv = z_vec[j];
            if (zv == 0) continue;
            int8_t blk = static_cast<int8_t>(-zv);
            if ((s >= 0 && blk > 0) || (s <= 0 && blk < 0)) {
                int ns = static_cast<int>(s) + blk;
                if (state_to_arm(static_cast<int8_t>(ns)) != ARM_IGN && budget2 > 0 && inc_count[k] >= budget2) continue;
                set_state_local(k, j, static_cast<int8_t>(ns));
            }
        }

        const uint32_t skip_mask = (spec_den >= 2) ? (2U * spec_den - 1U) : 1U;
        for (int jj = static_cast<int>(rng.next_u32() & skip_mask);
             jj < len;
             jj += 1 + static_cast<int>(rng.next_u32() & skip_mask)) {
            int8_t s = st[jj];
            if (state_to_arm(s) != ARM_IGN) continue;
            int8_t zv = z_vec[jj];
            if (zv == 0) continue;
            int8_t blk = static_cast<int8_t>(-zv);
            if ((s > 0 && blk < 0) || (s < 0 && blk > 0)) {
                set_state_local(k, jj, static_cast<int8_t>(s + blk));
            }
        }
    }

    size_t train_state_bytes() const { return states.size(); }

    size_t active_literal_count() const {
        size_t tot = 0;
        for (int k = 0; k < K; ++k) tot += clause_lits[k].size();
        return tot;
    }

    // Stripped inference bytes for literals: 2 bytes per active literal (uint16_t) + 1 byte len per clause
    size_t compact_literal_bytes() const {
        return active_literal_count() * 2ULL + static_cast<size_t>(K);
    }

    void save_bin(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(states.data()), states.size() * sizeof(int8_t));
    }

    void load_bin(std::istream& is) {
        is.read(reinterpret_cast<char*>(states.data()), states.size() * sizeof(int8_t));
        lit_pos.assign(states.size(), -1);
        inc_count.assign(K, 0);
        clause_lits.assign(K, {});
        for (int k = 0; k < K; ++k) {
            clause_lits[k].reserve(std::max(16, max_included + 4));
            const int8_t* st = states.data() + state_base[k];
            int16_t* lp = lit_pos.data() + state_base[k];
            int len = sub_len[k];
            int off = sub_off[k];
            for (int j = 0; j < len; ++j) {
                uint8_t arm = state_to_arm(st[j]);
                if (arm == ARM_IGN) continue;
                ++inc_count[k];
                lp[j] = static_cast<int16_t>(clause_lits[k].size());
                uint32_t code = (static_cast<uint32_t>(off + j) << 1) | (arm == ARM_NEG ? 1U : 0U);
                clause_lits[k].push_back(code);
            }
        }
    }
};

} // namespace utm
