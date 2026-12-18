#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <immintrin.h>
#include <istream>
#include <ostream>
#include <vector>
#include "utm_rng.hpp"

namespace utm {

// Unified 3-Way Ternary Y-Automaton Clause Bank (AVX2-Accelerated, Flat uint16_t Literals!).
//
// Each candidate feature f in clause k has a single signed int8_t state in [-64, +63]:
//   s >=  INC_THRESH (+16) -> ARM_POS (+1, include x)
//   s <= -INC_THRESH (-16) -> ARM_NEG (-1, include NOT x)
//   |s| < INC_THRESH       -> ARM_IGN (0,  ignore; s == 0 is deepest ignore)
//
// Performance design:
//   - Flat contiguous `flat_lits[K * lit_cap]` (uint16_t) -> zero per-clause heap pointer chasing!
//   - Contiguous per-clause feature subspace `[sub_off[k], sub_off[k] + sub_len[k])`.
//   - All-Blocks-In-Registers AVX2 evaluator (`eval_clause_avx2_plane<N_BLK>`) with 100% bit-exact
//     early-exit short-circuiting over zero-copy L1-resident channel planes!
struct TernaryClauseBank {
    static constexpr uint8_t ARM_IGN = 0;
    static constexpr uint8_t ARM_POS = 1;
    static constexpr uint8_t ARM_NEG = 2;

    static constexpr int8_t INC_THRESH = 16;
    static constexpr int8_t MIN_STATE  = -64;
    static constexpr int8_t MAX_STATE  =  63;

    int K = 0;
    int D = 0; // Full feature space dimension (must be < 32768 for uint16_t literal codes)

    uint32_t spec_den = 128;
    int abstain_num = 1;
    int abstain_den = 2;
    int max_included = 40;
    int lit_cap = 48;

    std::vector<int> sub_off;        // [K] starting feature index in full [0..D)
    std::vector<int> sub_len;        // [K] number of candidate features for clause k
    std::vector<size_t> state_base;  // [K] offset into flat `states` & `lit_pos`
    std::vector<int8_t> states;      // [sum_k sub_len[k]]
    std::vector<int16_t> lit_pos;    // [sum_k sub_len[k]] index inside clause k's slice, or -1
    std::vector<uint16_t> inc_count; // [K]
    std::vector<uint16_t> flat_lits; // [K * lit_cap] active literals: (global_f << 1) | is_neg

    static inline uint8_t state_to_arm(int8_t s) {
        if (s >= INC_THRESH) return ARM_POS;
        if (s <= -INC_THRESH) return ARM_NEG;
        return ARM_IGN;
    }

    inline const uint16_t* clause_lits_ptr(int k) const {
        return flat_lits.data() + static_cast<size_t>(k) * lit_cap;
    }
    inline uint16_t* clause_lits_ptr(int k) {
        return flat_lits.data() + static_cast<size_t>(k) * lit_cap;
    }

    void init(int num_clauses, int num_features, FastRNG& rng,
              uint32_t s_den = 128, int max_inc = 40,
              int abs_num = 1, int abs_den = 2, int init_radius = 12,
              const std::vector<int>* custom_off = nullptr,
              const std::vector<int>* custom_len = nullptr) {
        assert(num_features < 32768);
        K = num_clauses;
        D = num_features;
        spec_den = s_den;
        max_included = max_inc;
        abstain_num = abs_num;
        abstain_den = abs_den;
        int raw_cap = (max_inc > 0) ? (max_inc + 8) : std::max(16, D);
        lit_cap = (raw_cap + 7) & ~7;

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
        flat_lits.assign(static_cast<size_t>(K) * lit_cap, 0);

        int rad = std::clamp(init_radius, 0, static_cast<int>(INC_THRESH) - 1);
        uint32_t span = static_cast<uint32_t>(2 * rad + 1);
        for (int k = 0; k < K; ++k) {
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
        uint16_t* lits = clause_lits_ptr(k);
        uint16_t& cnt = inc_count[k];

        if (old_arm != ARM_IGN && new_arm == ARM_IGN) {
            int16_t idx = lp[local_j];
            if (idx >= 0) {
                --cnt;
                uint16_t last_code = lits[cnt];
                lits[idx] = last_code;
                int last_local = static_cast<int>(last_code >> 1) - sub_off[k];
                lp[last_local] = idx;
                lp[local_j] = -1;
            }
        } else if (old_arm == ARM_IGN && new_arm != ARM_IGN) {
            if (static_cast<int>(cnt) < lit_cap) {
                uint16_t code = static_cast<uint16_t>((static_cast<uint32_t>(global_f) << 1) | (new_arm == ARM_NEG ? 1U : 0U));
                lp[local_j] = static_cast<int16_t>(cnt);
                lits[cnt] = code;
                ++cnt;
            }
        } else {
            int16_t idx = lp[local_j];
            if (idx >= 0) {
                lits[idx] = static_cast<uint16_t>((static_cast<uint32_t>(global_f) << 1) | (new_arm == ARM_NEG ? 1U : 0U));
            }
        }
    }

    inline void set_state_local(int k, int local_j, int8_t new_s) {
        int8_t& ref = states[state_base[k] + local_j];
        uint8_t old_arm = state_to_arm(ref);
        uint8_t new_arm = state_to_arm(new_s);
        ref = new_s;
        if (old_arm != new_arm) sync_arm_transition(k, local_j, old_arm, new_arm);
    }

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
    }

    inline int kleene_threshold(int inc) const {
        int th = (inc * abstain_num + abstain_den - 1) / abstain_den;
        return th < 1 ? 1 : th;
    }

    // Graded Kleene Clipped-ReLU sparse evaluator for single vector z in {-1, 0, +1}^D
    inline uint8_t eval_clause_vec_graded(int k, const int8_t* z, int grade_cap = 4) const {
        const uint16_t* lits = clause_lits_ptr(k);
        const int inc = static_cast<int>(inc_count[k]);
        if (inc == 0) return 1;
        int score = 0;
        for (int i = 0; i < inc; ++i) {
            uint16_t code = lits[i];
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

    // Branchless pre-mapped LUT evaluator for FlatPyrHeadTM (eliminates 600k branch mispredicts/img!)
    inline uint8_t eval_clause_lut_graded(int k, const int8_t* lit_lut, int grade_cap = 16) const {
        const uint16_t* lits = clause_lits_ptr(k);
        const int inc = static_cast<int>(inc_count[k]);
        if (inc == 0) return 1;
        const int th = kleene_threshold(inc);
        int score = 0;
        int i = 0;
        for (; i + 4 <= inc; i += 4) {
            score += lit_lut[lits[i]] + lit_lut[lits[i + 1]] + lit_lut[lits[i + 2]] + lit_lut[lits[i + 3]];
        }
        for (; i < inc; ++i) score += lit_lut[lits[i]];
        if (score < th) return 0;
        int g = score - th + 1;
        return static_cast<uint8_t>(g > grade_cap ? grade_cap : g);
    }

#if defined(__AVX512BW__) && defined(__AVX512VL__)
    // AVX-512 64-Patches-at-a-Time All-Blocks-In-Registers Evaluator (2x wider than AVX2, 1-cycle 64-bit masks!)
    template <int N_BLK64>
    inline int eval_clause_avx512_plane_t(int k,
                                          const int8_t* const* lit_ptrs,
                                          const uint64_t* valid_masks64,
                                          const uint16_t* grid_quad_mask,
                                          int n_valid_total,
                                          int first_valid_g,
                                          int grade_cap,
                                          int quad_cap,
                                          int global_cap,
                                          uint8_t quad_out[12],
                                          uint32_t* fire_masks32_out = nullptr,
                                          int* first_fire_g = nullptr) const {
        const uint16_t* lits = clause_lits_ptr(k);
        const int inc = static_cast<int>(inc_count[k]);
        if (inc == 0) {
            for (int q = 0; q < 12; ++q) quad_out[q] = 1;
            if (fire_masks32_out) {
                for (int b = 0; b < N_BLK64; ++b) {
                    fire_masks32_out[2 * b]     = static_cast<uint32_t>(valid_masks64[b]);
                    fire_masks32_out[2 * b + 1] = static_cast<uint32_t>(valid_masks64[b] >> 32);
                }
            }
            if (first_fire_g) *first_fire_g = first_valid_g;
            return n_valid_total;
        }

        const int th = kleene_threshold(inc);
        const int th_minus_1 = std::min(126, th - 1);
        const __m512i v_th = _mm512_set1_epi8(static_cast<char>(th_minus_1));

        __m512i acc[N_BLK64];
        for (int b = 0; b < N_BLK64; ++b) acc[b] = _mm512_setzero_si512();

        auto step_range = [&](int i0, int i1) {
            for (int i = i0; i < i1; ++i) {
                const int8_t* row = lit_ptrs[lits[i]];
                for (int b = 0; b < N_BLK64; ++b) {
                    acc[b] = _mm512_adds_epi8(acc[b], _mm512_loadu_si512(row + b * 64));
                }
            }
        };

        int i = 0;
        if (inc > 18) {
            step_range(0, 12);
            i = 12;
            const __m512i v_cut12 = _mm512_set1_epi8(static_cast<char>(std::max(-127, th_minus_1 - (inc - 12))));
            uint64_t alive = 0;
            for (int b = 0; b < N_BLK64; ++b) {
                alive |= static_cast<uint64_t>(_mm512_cmpgt_epi8_mask(acc[b], v_cut12)) & valid_masks64[b];
            }
            if (alive == 0) {
                if (first_fire_g) *first_fire_g = -1;
                return 0;
            }
        }
        if (inc > 30) {
            step_range(i, 24);
            i = 24;
            const __m512i v_cut24 = _mm512_set1_epi8(static_cast<char>(std::max(-127, th_minus_1 - (inc - 24))));
            uint64_t alive = 0;
            for (int b = 0; b < N_BLK64; ++b) {
                alive |= static_cast<uint64_t>(_mm512_cmpgt_epi8_mask(acc[b], v_cut24)) & valid_masks64[b];
            }
            if (alive == 0) {
                if (first_fire_g) *first_fire_g = -1;
                return 0;
            }
        }
        step_range(i, inc);

        uint64_t fmask[N_BLK64];
        uint64_t any_fire = 0;
        for (int b = 0; b < N_BLK64; ++b) {
            fmask[b] = static_cast<uint64_t>(_mm512_cmpgt_epi8_mask(acc[b], v_th)) & valid_masks64[b];
            any_fire |= fmask[b];
        }
        if (any_fire == 0) {
            if (first_fire_g) *first_fire_g = -1;
            return 0;
        }

        int qsum[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        int total_fires = 0;
        int first_g = -1;
        alignas(64) int8_t score_buf[64];

        for (int b = 0; b < N_BLK64; ++b) {
            uint64_t m = fmask[b];
            if (fire_masks32_out) {
                fire_masks32_out[2 * b]     = static_cast<uint32_t>(m);
                fire_masks32_out[2 * b + 1] = static_cast<uint32_t>(m >> 32);
            }
            if (m == 0) continue;
            _mm512_store_si512(score_buf, acc[b]);
            const int base = b * 64;
            uint32_t lo = static_cast<uint32_t>(m);
            uint32_t hi = static_cast<uint32_t>(m >> 32);
            if (first_g < 0) first_g = base + (lo ? ctz32(lo) : (32 + ctz32(hi)));
            total_fires += popcnt32(lo) + popcnt32(hi);
            auto accum_u32 = [&](uint32_t mm, int off) {
                while (mm) {
                    int bit = ctz32(mm);
                    mm &= mm - 1U;
                    int idx64 = off + bit;
                    int g = base + idx64;
                    int gr = static_cast<int>(score_buf[idx64]) - th + 1;
                    if (gr > grade_cap) gr = grade_cap;
                    uint16_t qm = grid_quad_mask[g];
                    if (qm & 1U)    qsum[0] += gr;
                    if (qm & 2U)    qsum[1] += gr;
                    if (qm & 4U)    qsum[2] += gr;
                    if (qm & 8U)    qsum[3] += gr;
                    if (qm & 16U)   qsum[4] += gr;
                    if (qm & 32U)   qsum[5] += gr;
                    if (qm & 64U)   qsum[6] += gr;
                    if (qm & 128U)  qsum[7] += gr;
                    if (qm & 256U)  qsum[8] += gr;
                    if (qm & 512U)  qsum[9] += gr;
                    if (qm & 1024U) qsum[10] += gr;
                    qsum[11] += gr;
                }
            };
            if (lo) accum_u32(lo, 0);
            if (hi) accum_u32(hi, 32);
        }
        for (int q = 0; q < 11; ++q) {
            quad_out[q] = static_cast<uint8_t>(qsum[q] > quad_cap ? quad_cap : qsum[q]);
        }
        quad_out[11] = static_cast<uint8_t>(qsum[11] > global_cap ? global_cap : qsum[11]);
        if (first_fire_g) *first_fire_g = first_g;
        return total_fires;
    }
#endif

    // All-Blocks-In-Registers AVX2 Plane Evaluator (templated on N_BLK in 1..8 = up to 256 positions!):
    //   - Reads directly from L1-resident zero-copy channel planes via `lit_ptrs[lit]` (zero LUT copy!).
    //   - Holds ALL N_BLK accumulators in YMM registers simultaneously -> 1 literal load serves ALL patches!
    //   - 100% Bit-Exact Early-Exit Short-Circuit at i=12 & i=24 across all valid grid positions!
    template <int N_BLK>
    inline int eval_clause_avx2_plane_t(int k,
                                        const int8_t* const* lit_ptrs,
                                        const uint32_t* valid_masks,
                                        const uint16_t* grid_quad_mask,
                                        int n_valid_total,
                                        int first_valid_g,
                                        int grade_cap,
                                        int quad_cap,
                                        int global_cap,
                                        uint8_t quad_out[12],
                                        uint32_t* fire_masks_out = nullptr,
                                        int* first_fire_g = nullptr) const {
        const uint16_t* lits = clause_lits_ptr(k);
        const int inc = static_cast<int>(inc_count[k]);
        if (inc == 0) {
            for (int q = 0; q < 12; ++q) quad_out[q] = 1;
            if (fire_masks_out) {
                for (int b = 0; b < N_BLK; ++b) fire_masks_out[b] = valid_masks[b];
            }
            if (first_fire_g) *first_fire_g = first_valid_g;
            return n_valid_total;
        }

        const int th = kleene_threshold(inc);
        const int th_minus_1 = std::min(126, th - 1);
        const __m256i v_th = _mm256_set1_epi8(static_cast<char>(th_minus_1));

        __m256i acc[N_BLK];
        for (int b = 0; b < N_BLK; ++b) acc[b] = _mm256_setzero_si256();

        auto step_range = [&](int i0, int i1) {
            for (int i = i0; i < i1; ++i) {
                const int8_t* row = lit_ptrs[lits[i]];
                for (int b = 0; b < N_BLK; ++b) {
                    acc[b] = _mm256_adds_epi8(acc[b], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + b * 32)));
                }
            }
        };

        int i = 0;
        if (inc > 18) {
            step_range(0, 12);
            i = 12;
            const __m256i v_cut12 = _mm256_set1_epi8(static_cast<char>(std::max(-127, th_minus_1 - (inc - 12))));
            uint32_t alive = 0;
            for (int b = 0; b < N_BLK; ++b) {
                alive |= static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(acc[b], v_cut12))) & valid_masks[b];
            }
            if (alive == 0) {
                for (int q = 0; q < 12; ++q) quad_out[q] = 0;
                if (first_fire_g) *first_fire_g = -1;
                return 0;
            }
        }
        if (inc > 30) {
            step_range(i, 24);
            i = 24;
            const __m256i v_cut24 = _mm256_set1_epi8(static_cast<char>(std::max(-127, th_minus_1 - (inc - 24))));
            uint32_t alive = 0;
            for (int b = 0; b < N_BLK; ++b) {
                alive |= static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(acc[b], v_cut24))) & valid_masks[b];
            }
            if (alive == 0) {
                for (int q = 0; q < 12; ++q) quad_out[q] = 0;
                if (first_fire_g) *first_fire_g = -1;
                return 0;
            }
        }
        step_range(i, inc);

        uint32_t fmask[N_BLK];
        uint32_t any_fire = 0;
        for (int b = 0; b < N_BLK; ++b) {
            fmask[b] = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(acc[b], v_th))) & valid_masks[b];
            any_fire |= fmask[b];
        }
        if (any_fire == 0) {
            for (int q = 0; q < 12; ++q) quad_out[q] = 0;
            if (first_fire_g) *first_fire_g = -1;
            return 0;
        }

        int qsum[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        int total_fires = 0;
        int first_g = -1;
        alignas(32) int8_t score_buf[32];

        for (int b = 0; b < N_BLK; ++b) {
            uint32_t m = fmask[b];
            if (fire_masks_out) fire_masks_out[b] = m;
            if (m == 0) continue;
            _mm256_store_si256(reinterpret_cast<__m256i*>(score_buf), acc[b]);
            const int base = b * 32;
            if (first_g < 0) first_g = base + ctz32(m);
            total_fires += popcnt32(m);
            while (m) {
                int bit = ctz32(m);
                m &= m - 1U;
                int g = base + bit;
                int gr = static_cast<int>(score_buf[bit]) - th + 1;
                if (gr > grade_cap) gr = grade_cap;
                uint16_t qm = grid_quad_mask[g];
                if (qm & 1U)    qsum[0] += gr;
                if (qm & 2U)    qsum[1] += gr;
                if (qm & 4U)    qsum[2] += gr;
                if (qm & 8U)    qsum[3] += gr;
                if (qm & 16U)   qsum[4] += gr;
                if (qm & 32U)   qsum[5] += gr;
                if (qm & 64U)   qsum[6] += gr;
                if (qm & 128U)  qsum[7] += gr;
                if (qm & 256U)  qsum[8] += gr;
                if (qm & 512U)  qsum[9] += gr;
                if (qm & 1024U) qsum[10] += gr;
                qsum[11] += gr;
            }
        }
        for (int q = 0; q < 11; ++q) {
            quad_out[q] = static_cast<uint8_t>(qsum[q] > quad_cap ? quad_cap : qsum[q]);
        }
        quad_out[11] = static_cast<uint8_t>(qsum[11] > global_cap ? global_cap : qsum[11]);
        if (first_fire_g) *first_fire_g = first_g;
        return total_fires;
    }

    inline int eval_clause_avx2_plane(int k,
                                      int n_blk,
                                      const int8_t* const* lit_ptrs,
                                      const uint32_t* valid_masks,
                                      const uint16_t* grid_quad_mask,
                                      int n_valid_total,
                                      int first_valid_g,
                                      int grade_cap,
                                      int quad_cap,
                                      int global_cap,
                                      uint8_t quad_out[12],
                                      uint32_t* fire_masks_out = nullptr,
                                      int* first_fire_g = nullptr) const {
        switch (n_blk) {
            case 1: return eval_clause_avx2_plane_t<1>(k, lit_ptrs, valid_masks, grid_quad_mask, n_valid_total, first_valid_g, grade_cap, quad_cap, global_cap, quad_out, fire_masks_out, first_fire_g);
#if defined(__AVX512BW__) && defined(__AVX512VL__)
            case 2: {
                uint64_t vm64[1] = { static_cast<uint64_t>(valid_masks[0]) | (static_cast<uint64_t>(valid_masks[1]) << 32) };
                return eval_clause_avx512_plane_t<1>(k, lit_ptrs, vm64, grid_quad_mask, n_valid_total, first_valid_g, grade_cap, quad_cap, global_cap, quad_out, fire_masks_out, first_fire_g);
            }
            case 3:
            case 4: {
                uint64_t vm64[2] = {
                    static_cast<uint64_t>(valid_masks[0]) | (static_cast<uint64_t>(valid_masks[1]) << 32),
                    static_cast<uint64_t>(valid_masks[2]) | (static_cast<uint64_t>(n_blk > 3 ? valid_masks[3] : 0U) << 32)
                };
                return eval_clause_avx512_plane_t<2>(k, lit_ptrs, vm64, grid_quad_mask, n_valid_total, first_valid_g, grade_cap, quad_cap, global_cap, quad_out, fire_masks_out, first_fire_g);
            }
            case 5:
            case 6: {
                uint64_t vm64[3] = {
                    static_cast<uint64_t>(valid_masks[0]) | (static_cast<uint64_t>(valid_masks[1]) << 32),
                    static_cast<uint64_t>(valid_masks[2]) | (static_cast<uint64_t>(valid_masks[3]) << 32),
                    static_cast<uint64_t>(valid_masks[4]) | (static_cast<uint64_t>(n_blk > 5 ? valid_masks[5] : 0U) << 32)
                };
                return eval_clause_avx512_plane_t<3>(k, lit_ptrs, vm64, grid_quad_mask, n_valid_total, first_valid_g, grade_cap, quad_cap, global_cap, quad_out, fire_masks_out, first_fire_g);
            }
            default: {
                uint64_t vm64[4] = {
                    static_cast<uint64_t>(valid_masks[0]) | (static_cast<uint64_t>(valid_masks[1]) << 32),
                    static_cast<uint64_t>(valid_masks[2]) | (static_cast<uint64_t>(valid_masks[3]) << 32),
                    static_cast<uint64_t>(valid_masks[4]) | (static_cast<uint64_t>(valid_masks[5]) << 32),
                    static_cast<uint64_t>(valid_masks[6]) | (static_cast<uint64_t>(n_blk > 7 ? valid_masks[7] : 0U) << 32)
                };
                return eval_clause_avx512_plane_t<4>(k, lit_ptrs, vm64, grid_quad_mask, n_valid_total, first_valid_g, grade_cap, quad_cap, global_cap, quad_out, fire_masks_out, first_fire_g);
            }
#else
            case 2: return eval_clause_avx2_plane_t<2>(k, lit_ptrs, valid_masks, grid_quad_mask, n_valid_total, first_valid_g, grade_cap, quad_cap, global_cap, quad_out, fire_masks_out, first_fire_g);
            case 3: return eval_clause_avx2_plane_t<3>(k, lit_ptrs, valid_masks, grid_quad_mask, n_valid_total, first_valid_g, grade_cap, quad_cap, global_cap, quad_out, fire_masks_out, first_fire_g);
            case 4: return eval_clause_avx2_plane_t<4>(k, lit_ptrs, valid_masks, grid_quad_mask, n_valid_total, first_valid_g, grade_cap, quad_cap, global_cap, quad_out, fire_masks_out, first_fire_g);
            case 5: return eval_clause_avx2_plane_t<5>(k, lit_ptrs, valid_masks, grid_quad_mask, n_valid_total, first_valid_g, grade_cap, quad_cap, global_cap, quad_out, fire_masks_out, first_fire_g);
            case 6: return eval_clause_avx2_plane_t<6>(k, lit_ptrs, valid_masks, grid_quad_mask, n_valid_total, first_valid_g, grade_cap, quad_cap, global_cap, quad_out, fire_masks_out, first_fire_g);
            case 7: return eval_clause_avx2_plane_t<7>(k, lit_ptrs, valid_masks, grid_quad_mask, n_valid_total, first_valid_g, grade_cap, quad_cap, global_cap, quad_out, fire_masks_out, first_fire_g);
            default: return eval_clause_avx2_plane_t<8>(k, lit_ptrs, valid_masks, grid_quad_mask, n_valid_total, first_valid_g, grade_cap, quad_cap, global_cap, quad_out, fire_masks_out, first_fire_g);
#endif
        }
    }

    // AVX2 32-Byte SIMD Type I feedback over clause k's contiguous subspace [sub_off, sub_off + sub_len)
    inline void feedback_type1_avx2(int k, uint8_t fired, const int8_t* z_full, FastRNG& rng) {
        const int off = sub_off[k];
        const int len = sub_len[k];
        int8_t* st = states.data() + state_base[k];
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

        const int8_t* z_vec = z_full + off;
        if (max_included > 0 && inc_count[k] >= max_included) {
            const uint16_t* lits = clause_lits_ptr(k);
            const int inc = static_cast<int>(inc_count[k]);
            for (int i = 0; i < inc; ++i) {
                int gf = static_cast<int>(lits[i] >> 1);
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
        for (int k = 0; k < K; ++k) tot += inc_count[k];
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
        for (int k = 0; k < K; ++k) {
            const int8_t* st = states.data() + state_base[k];
            int16_t* lp = lit_pos.data() + state_base[k];
            uint16_t* lits = clause_lits_ptr(k);
            int len = sub_len[k];
            int off = sub_off[k];
            for (int j = 0; j < len; ++j) {
                uint8_t arm = state_to_arm(st[j]);
                if (arm == ARM_IGN) continue;
                if (static_cast<int>(inc_count[k]) >= lit_cap) break;
                lp[j] = static_cast<int16_t>(inc_count[k]);
                uint16_t code = static_cast<uint16_t>((static_cast<uint32_t>(off + j) << 1) | (arm == ARM_NEG ? 1U : 0U));
                lits[inc_count[k]++] = code;
            }
        }
    }
};

} // namespace utm
