#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <immintrin.h>
#include <istream>
#include <ostream>
#include <vector>
#include "ttm/rng.hpp"

namespace ttm {

struct ClauseBank {
    static constexpr uint8_t ARM_IGN = 0;
    static constexpr uint8_t ARM_POS = 1;
    static constexpr uint8_t ARM_NEG = 2;

    static constexpr int8_t INC_THRESH = 16;
    static constexpr int8_t MIN_STATE  = -64;
    static constexpr int8_t MAX_STATE  =  63;
    static constexpr uint8_t LIT_NONE  = 255;

    int K = 0;
    int D = 0;

    uint32_t spec_den = 128;
    int abstain_num = 1;
    int abstain_den = 2;
    int max_included = 40;
    int lit_cap = 48;

    std::vector<int> sub_off;
    std::vector<int> sub_len;
    std::vector<size_t> state_base;
    std::vector<int8_t> states;
    std::vector<uint8_t> lit_pos;
    std::vector<uint16_t> inc_count;
    std::vector<uint16_t> flat_lits;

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
        lit_cap = std::min(254, (raw_cap + 7) & ~7);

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
        lit_pos.assign(tot_states, LIT_NONE);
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
        uint8_t* lp = lit_pos.data() + state_base[k];
        uint16_t* lits = clause_lits_ptr(k);
        uint16_t& cnt = inc_count[k];

        if (old_arm != ARM_IGN && new_arm == ARM_IGN) {
            uint8_t idx = lp[local_j];
            if (idx != LIT_NONE) {
                --cnt;
                uint16_t last_code = lits[cnt];
                lits[idx] = last_code;
                int last_local = static_cast<int>(last_code >> 1) - sub_off[k];
                lp[last_local] = idx;
                lp[local_j] = LIT_NONE;
            }
        } else if (old_arm == ARM_IGN && new_arm != ARM_IGN) {
            if (static_cast<int>(cnt) < lit_cap) {
                uint16_t code = static_cast<uint16_t>((static_cast<uint32_t>(global_f) << 1) | (new_arm == ARM_NEG ? 1U : 0U));
                lp[local_j] = static_cast<uint8_t>(cnt);
                lits[cnt] = code;
                ++cnt;
            }
        } else {
            uint8_t idx = lp[local_j];
            if (idx != LIT_NONE) {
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
        uint8_t* lp = lit_pos.data() + state_base[k];
        int len = sub_len[k];
        uint32_t span = static_cast<uint32_t>(2 * init_radius + 1);
        for (int j = 0; j < len; ++j) {
            st[j] = static_cast<int8_t>(static_cast<int>(rng.bounded(span)) - init_radius);
            lp[j] = LIT_NONE;
        }
        inc_count[k] = 0;
    }

    inline int kleene_threshold(int inc) const {
        int th = (inc * abstain_num + abstain_den - 1) / abstain_den;
        return th < 1 ? 1 : th;
    }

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

    static inline void csa256(__m256i& sum, __m256i& carry, __m256i a, __m256i b, __m256i c) {
#if defined(__AVX512F__) && defined(__AVX512VL__)
        sum   = _mm256_ternarylogic_epi64(a, b, c, 0x96);
        carry = _mm256_ternarylogic_epi64(a, b, c, 0xE8);
#else
        __m256i t = _mm256_xor_si256(a, b);
        sum = _mm256_xor_si256(t, c);
        carry = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(t, c));
#endif
    }

#if defined(__AVX512F__)
    static inline void csa512(__m512i& sum, __m512i& carry, __m512i a, __m512i b, __m512i c) {
        sum   = _mm512_ternarylogic_epi64(a, b, c, 0x96);
        carry = _mm512_ternarylogic_epi64(a, b, c, 0xE8);
    }
#endif

    static inline int accum_quads_from_gmasks(const __m256i& g1, const __m256i& g2,
                                              const __m256i& g3, const __m256i& g4,
                                              const uint64_t quad_mask64[12][4],
                                              int quad_cap, int global_cap,
                                              uint8_t quad_out[12],
                                              uint32_t* fire_masks32_out,
                                              int* first_fire_g) {
        alignas(32) uint64_t m1[4], m2[4], m3[4], m4[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(m1), g1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(m2), g2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(m3), g3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(m4), g4);

        if (fire_masks32_out) {
            for (int w = 0; w < 4; ++w) {
                fire_masks32_out[2 * w]     = static_cast<uint32_t>(m1[w]);
                fire_masks32_out[2 * w + 1] = static_cast<uint32_t>(m1[w] >> 32);
            }
        }
        if (first_fire_g) {
            int fg = -1;
            for (int w = 0; w < 4; ++w) {
                if (m1[w]) { fg = (w << 6) + ctz64(m1[w]); break; }
            }
            *first_fire_g = fg;
        }

        const int total_fires = popcnt64(m1[0]) + popcnt64(m1[1]) + popcnt64(m1[2]) + popcnt64(m1[3]);
        const bool any_g2 = (m2[0] | m2[1] | m2[2] | m2[3]) != 0;
        const bool any_g3 = any_g2 && ((m3[0] | m3[1] | m3[2] | m3[3]) != 0);
        const bool any_g4 = any_g3 && ((m4[0] | m4[1] | m4[2] | m4[3]) != 0);

        for (int q = 0; q < 11; ++q) {
            const uint64_t* qm = quad_mask64[q];
            int s = popcnt64(m1[0] & qm[0]) + popcnt64(m1[1] & qm[1]) + popcnt64(m1[2] & qm[2]) + popcnt64(m1[3] & qm[3]);
            if (any_g2) s += popcnt64(m2[0] & qm[0]) + popcnt64(m2[1] & qm[1]) + popcnt64(m2[2] & qm[2]) + popcnt64(m2[3] & qm[3]);
            if (any_g3) s += popcnt64(m3[0] & qm[0]) + popcnt64(m3[1] & qm[1]) + popcnt64(m3[2] & qm[2]) + popcnt64(m3[3] & qm[3]);
            if (any_g4) s += popcnt64(m4[0] & qm[0]) + popcnt64(m4[1] & qm[1]) + popcnt64(m4[2] & qm[2]) + popcnt64(m4[3] & qm[3]);
            quad_out[q] = static_cast<uint8_t>(s > quad_cap ? quad_cap : s);
        }
        int sg = total_fires;
        if (any_g2) sg += popcnt64(m2[0]) + popcnt64(m2[1]) + popcnt64(m2[2]) + popcnt64(m2[3]);
        if (any_g3) sg += popcnt64(m3[0]) + popcnt64(m3[1]) + popcnt64(m3[2]) + popcnt64(m3[3]);
        if (any_g4) sg += popcnt64(m4[0]) + popcnt64(m4[1]) + popcnt64(m4[2]) + popcnt64(m4[3]);
        quad_out[11] = static_cast<uint8_t>(sg > global_cap ? global_cap : sg);
        return total_fires;
    }

    inline int finalize_csa256_clause(int inc, bool need_8bit,
                                      __m256i b0, __m256i b1, __m256i b2, __m256i b3,
                                      __m256i b4, __m256i b5, __m256i b6, __m256i b7,
                                      const uint64_t valid_masks64[4],
                                      const uint64_t quad_mask64[12][4],
                                      int grade_cap, int quad_cap, int global_cap,
                                      uint8_t quad_out[12],
                                      uint32_t* fire_masks32_out,
                                      int* first_fire_g) const {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i ones = _mm256_cmpeq_epi32(zero, zero);
        const int th = kleene_threshold(inc);
        const int Kadd = (need_8bit ? 256 : 128) - (th + 2 * inc);
        __m256i cy = zero;
        auto add_const_bit = [&](__m256i& b, int kbit) {
            if (kbit) {
                __m256i ncy = _mm256_or_si256(b, cy);
                b = _mm256_xor_si256(_mm256_xor_si256(b, ones), cy);
                cy = ncy;
            } else {
                __m256i ncy = _mm256_and_si256(b, cy);
                b = _mm256_xor_si256(b, cy);
                cy = ncy;
            }
        };
        add_const_bit(b0, (Kadd >> 0) & 1);
        add_const_bit(b1, (Kadd >> 1) & 1);
        add_const_bit(b2, (Kadd >> 2) & 1);
        add_const_bit(b3, (Kadd >> 3) & 1);
        add_const_bit(b4, (Kadd >> 4) & 1);
        add_const_bit(b5, (Kadd >> 5) & 1);
        add_const_bit(b6, (Kadd >> 6) & 1);
        if (need_8bit) add_const_bit(b7, (Kadd >> 7) & 1);

        const __m256i v_valid = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(valid_masks64));
        const __m256i v_fire = _mm256_and_si256(cy, v_valid);
        if (_mm256_testz_si256(v_fire, v_fire)) {
            for (int q = 0; q < 12; ++q) quad_out[q] = 0;
            if (first_fire_g) *first_fire_g = -1;
            return 0;
        }

        __m256i hi2 = _mm256_or_si256(_mm256_or_si256(_mm256_or_si256(b7, b6), _mm256_or_si256(b5, b4)),
                                      _mm256_or_si256(b3, b2));
        __m256i g1 = v_fire;
        __m256i g2 = (grade_cap >= 2) ? _mm256_and_si256(v_fire, _mm256_or_si256(hi2, _mm256_or_si256(b1, b0))) : zero;
        __m256i g3 = (grade_cap >= 3) ? _mm256_and_si256(v_fire, _mm256_or_si256(hi2, b1)) : zero;
        __m256i g4 = (grade_cap >= 4) ? _mm256_and_si256(v_fire, _mm256_or_si256(hi2, _mm256_and_si256(b1, b0))) : zero;
        return accum_quads_from_gmasks(g1, g2, g3, g4, quad_mask64, quad_cap, global_cap,
                                       quad_out, fire_masks32_out, first_fire_g);
    }

    inline int eval_clause_csa_exact(int k,
                                     const uint64_t* bit_pair,
                                     const uint64_t valid_masks64[4],
                                     const uint64_t quad_mask64[12][4],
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
                for (int w = 0; w < 4; ++w) {
                    fire_masks32_out[2 * w]     = static_cast<uint32_t>(valid_masks64[w]);
                    fire_masks32_out[2 * w + 1] = static_cast<uint32_t>(valid_masks64[w] >> 32);
                }
            }
            if (first_fire_g) *first_fire_g = first_valid_g;
            return n_valid_total;
        }

        const __m256i zero = _mm256_setzero_si256();
        __m256i b0 = zero, b1 = zero, b2 = zero, b3 = zero, b4 = zero, b5 = zero, b6 = zero, b7 = zero;
        const bool need_8bit = (inc > 42);

        int i = 0;
        if (!need_8bit) {
            for (; i + 4 <= inc; i += 4) {
                const __m256i* p0 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i]) * 8);
                const __m256i* p1 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i + 1]) * 8);
                const __m256i* p2 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i + 2]) * 8);
                const __m256i* p3 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i + 3]) * 8);

                __m256i c1a, c1b, c2a, c2b, c2c;
                csa256(b0, c1a, b0, _mm256_loadu_si256(p0), _mm256_loadu_si256(p1));
                csa256(b1, c2a, b1, _mm256_loadu_si256(p0 + 1), _mm256_loadu_si256(p1 + 1));
                csa256(b0, c1b, b0, _mm256_loadu_si256(p2), _mm256_loadu_si256(p3));
                csa256(b1, c2b, b1, _mm256_loadu_si256(p2 + 1), _mm256_loadu_si256(p3 + 1));
                csa256(b1, c2c, b1, c1a, c1b);

                __m256i c3a, c3b, c4;
                csa256(b2, c3a, b2, c2a, c2b);
                c3b = _mm256_and_si256(b2, c2c);
                b2  = _mm256_xor_si256(b2, c2c);

                csa256(b3, c4, b3, c3a, c3b);
                __m256i k4 = _mm256_and_si256(b4, c4); b4 = _mm256_xor_si256(b4, c4);
                __m256i k5 = _mm256_and_si256(b5, k4); b5 = _mm256_xor_si256(b5, k4);
                b6 = _mm256_xor_si256(b6, k5);
            }
            for (; i < inc; ++i) {
                const __m256i* p0 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i]) * 8);
                __m256i m = _mm256_loadu_si256(p0);
                __m256i n = _mm256_loadu_si256(p0 + 1);
                __m256i c1 = _mm256_and_si256(b0, m); b0 = _mm256_xor_si256(b0, m);
                __m256i c2; csa256(b1, c2, b1, n, c1);
                __m256i k2 = _mm256_and_si256(b2, c2); b2 = _mm256_xor_si256(b2, c2);
                __m256i k3 = _mm256_and_si256(b3, k2); b3 = _mm256_xor_si256(b3, k2);
                __m256i k4 = _mm256_and_si256(b4, k3); b4 = _mm256_xor_si256(b4, k3);
                __m256i k5 = _mm256_and_si256(b5, k4); b5 = _mm256_xor_si256(b5, k4);
                b6 = _mm256_xor_si256(b6, k5);
            }
        } else {
            for (; i + 4 <= inc; i += 4) {
                const __m256i* p0 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i]) * 8);
                const __m256i* p1 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i + 1]) * 8);
                const __m256i* p2 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i + 2]) * 8);
                const __m256i* p3 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i + 3]) * 8);

                __m256i c1a, c1b, c2a, c2b, c2c;
                csa256(b0, c1a, b0, _mm256_loadu_si256(p0), _mm256_loadu_si256(p1));
                csa256(b1, c2a, b1, _mm256_loadu_si256(p0 + 1), _mm256_loadu_si256(p1 + 1));
                csa256(b0, c1b, b0, _mm256_loadu_si256(p2), _mm256_loadu_si256(p3));
                csa256(b1, c2b, b1, _mm256_loadu_si256(p2 + 1), _mm256_loadu_si256(p3 + 1));
                csa256(b1, c2c, b1, c1a, c1b);

                __m256i c3a, c3b, c4;
                csa256(b2, c3a, b2, c2a, c2b);
                c3b = _mm256_and_si256(b2, c2c);
                b2  = _mm256_xor_si256(b2, c2c);

                csa256(b3, c4, b3, c3a, c3b);
                __m256i k4 = _mm256_and_si256(b4, c4); b4 = _mm256_xor_si256(b4, c4);
                __m256i k5 = _mm256_and_si256(b5, k4); b5 = _mm256_xor_si256(b5, k4);
                __m256i k6 = _mm256_and_si256(b6, k5); b6 = _mm256_xor_si256(b6, k5);
                b7 = _mm256_xor_si256(b7, k6);
            }
            for (; i < inc; ++i) {
                const __m256i* p0 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i]) * 8);
                __m256i m = _mm256_loadu_si256(p0);
                __m256i n = _mm256_loadu_si256(p0 + 1);
                __m256i c1 = _mm256_and_si256(b0, m); b0 = _mm256_xor_si256(b0, m);
                __m256i c2; csa256(b1, c2, b1, n, c1);
                __m256i k2 = _mm256_and_si256(b2, c2); b2 = _mm256_xor_si256(b2, c2);
                __m256i k3 = _mm256_and_si256(b3, k2); b3 = _mm256_xor_si256(b3, k2);
                __m256i k4 = _mm256_and_si256(b4, k3); b4 = _mm256_xor_si256(b4, k3);
                __m256i k5 = _mm256_and_si256(b5, k4); b5 = _mm256_xor_si256(b5, k4);
                __m256i k6 = _mm256_and_si256(b6, k5); b6 = _mm256_xor_si256(b6, k5);
                b7 = _mm256_xor_si256(b7, k6);
            }
        }
        return finalize_csa256_clause(inc, need_8bit, b0, b1, b2, b3, b4, b5, b6, b7,
                                      valid_masks64, quad_mask64, grade_cap, quad_cap, global_cap,
                                      quad_out, fire_masks32_out, first_fire_g);
    }

#if defined(__AVX512F__) && defined(__AVX512VL__)
    inline void eval_clause_csa_pair_avx512(int k0, int k1,
                                            const uint64_t* bit_pair,
                                            const uint64_t valid_masks64[4],
                                            const uint64_t quad_mask64[12][4],
                                            int grade_cap, int quad_cap, int global_cap,
                                            uint8_t quad_out0[12], uint8_t quad_out1[12],
                                            uint32_t* fmasks0, uint32_t* fmasks1,
                                            int* fg0, int* fg1,
                                            int& cnt0_out, int& cnt1_out) const {
        const uint16_t* lits0 = clause_lits_ptr(k0);
        const uint16_t* lits1 = clause_lits_ptr(k1);
        const int inc0 = static_cast<int>(inc_count[k0]);
        const int inc1 = static_cast<int>(inc_count[k1]);
        const int min_inc = (inc0 < inc1) ? inc0 : inc1;
        const bool need_8_0 = (inc0 > 42);
        const bool need_8_1 = (inc1 > 42);
        const bool need_8_min = (min_inc > 42);

        const __m512i z5 = _mm512_setzero_si512();
        __m512i B0 = z5, B1 = z5, B2 = z5, B3 = z5, B4 = z5, B5 = z5, B6 = z5, B7 = z5;

        auto pack2 = [](const __m256i* pa, const __m256i* pb) -> __m512i {
            return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(pa)), _mm256_loadu_si256(pb), 1);
        };

        int i = 0;
        if (!need_8_min) {
            for (; i + 4 <= min_inc; i += 4) {
                const __m256i* p0a = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits0[i]) * 8);
                const __m256i* p1a = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits0[i + 1]) * 8);
                const __m256i* p2a = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits0[i + 2]) * 8);
                const __m256i* p3a = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits0[i + 3]) * 8);
                const __m256i* p0b = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits1[i]) * 8);
                const __m256i* p1b = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits1[i + 1]) * 8);
                const __m256i* p2b = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits1[i + 2]) * 8);
                const __m256i* p3b = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits1[i + 3]) * 8);

                __m512i c1a, c1b, c2a, c2b, c2c;
                csa512(B0, c1a, B0, pack2(p0a, p0b), pack2(p1a, p1b));
                csa512(B1, c2a, B1, pack2(p0a + 1, p0b + 1), pack2(p1a + 1, p1b + 1));
                csa512(B0, c1b, B0, pack2(p2a, p2b), pack2(p3a, p3b));
                csa512(B1, c2b, B1, pack2(p2a + 1, p2b + 1), pack2(p3a + 1, p3b + 1));
                csa512(B1, c2c, B1, c1a, c1b);

                __m512i c3a, c3b, c4;
                csa512(B2, c3a, B2, c2a, c2b);
                c3b = _mm512_and_si512(B2, c2c);
                B2  = _mm512_xor_si512(B2, c2c);

                csa512(B3, c4, B3, c3a, c3b);
                __m512i k4 = _mm512_and_si512(B4, c4); B4 = _mm512_xor_si512(B4, c4);
                __m512i k5 = _mm512_and_si512(B5, k4); B5 = _mm512_xor_si512(B5, k4);
                B6 = _mm512_xor_si512(B6, k5);
            }
            for (; i < min_inc; ++i) {
                const __m256i* p0a = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits0[i]) * 8);
                const __m256i* p0b = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits1[i]) * 8);
                __m512i m = pack2(p0a, p0b);
                __m512i n = pack2(p0a + 1, p0b + 1);
                __m512i c1 = _mm512_and_si512(B0, m); B0 = _mm512_xor_si512(B0, m);
                __m512i c2; csa512(B1, c2, B1, n, c1);
                __m512i k2 = _mm512_and_si512(B2, c2); B2 = _mm512_xor_si512(B2, c2);
                __m512i k3 = _mm512_and_si512(B3, k2); B3 = _mm512_xor_si512(B3, k2);
                __m512i k4 = _mm512_and_si512(B4, k3); B4 = _mm512_xor_si512(B4, k3);
                __m512i k5 = _mm512_and_si512(B5, k4); B5 = _mm512_xor_si512(B5, k4);
                B6 = _mm512_xor_si512(B6, k5);
            }
        } else {
            for (; i + 4 <= min_inc; i += 4) {
                const __m256i* p0a = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits0[i]) * 8);
                const __m256i* p1a = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits0[i + 1]) * 8);
                const __m256i* p2a = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits0[i + 2]) * 8);
                const __m256i* p3a = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits0[i + 3]) * 8);
                const __m256i* p0b = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits1[i]) * 8);
                const __m256i* p1b = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits1[i + 1]) * 8);
                const __m256i* p2b = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits1[i + 2]) * 8);
                const __m256i* p3b = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits1[i + 3]) * 8);

                __m512i c1a, c1b, c2a, c2b, c2c;
                csa512(B0, c1a, B0, pack2(p0a, p0b), pack2(p1a, p1b));
                csa512(B1, c2a, B1, pack2(p0a + 1, p0b + 1), pack2(p1a + 1, p1b + 1));
                csa512(B0, c1b, B0, pack2(p2a, p2b), pack2(p3a, p3b));
                csa512(B1, c2b, B1, pack2(p2a + 1, p2b + 1), pack2(p3a + 1, p3b + 1));
                csa512(B1, c2c, B1, c1a, c1b);

                __m512i c3a, c3b, c4;
                csa512(B2, c3a, B2, c2a, c2b);
                c3b = _mm512_and_si512(B2, c2c);
                B2  = _mm512_xor_si512(B2, c2c);

                csa512(B3, c4, B3, c3a, c3b);
                __m512i k4 = _mm512_and_si512(B4, c4); B4 = _mm512_xor_si512(B4, c4);
                __m512i k5 = _mm512_and_si512(B5, k4); B5 = _mm512_xor_si512(B5, k4);
                __m512i k6 = _mm512_and_si512(B6, k5); B6 = _mm512_xor_si512(B6, k5);
                B7 = _mm512_xor_si512(B7, k6);
            }
            for (; i < min_inc; ++i) {
                const __m256i* p0a = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits0[i]) * 8);
                const __m256i* p0b = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits1[i]) * 8);
                __m512i m = pack2(p0a, p0b);
                __m512i n = pack2(p0a + 1, p0b + 1);
                __m512i c1 = _mm512_and_si512(B0, m); B0 = _mm512_xor_si512(B0, m);
                __m512i c2; csa512(B1, c2, B1, n, c1);
                __m512i k2 = _mm512_and_si512(B2, c2); B2 = _mm512_xor_si512(B2, c2);
                __m512i k3 = _mm512_and_si512(B3, k2); B3 = _mm512_xor_si512(B3, k2);
                __m512i k4 = _mm512_and_si512(B4, k3); B4 = _mm512_xor_si512(B4, k3);
                __m512i k5 = _mm512_and_si512(B5, k4); B5 = _mm512_xor_si512(B5, k4);
                __m512i k6 = _mm512_and_si512(B6, k5); B6 = _mm512_xor_si512(B6, k5);
                B7 = _mm512_xor_si512(B7, k6);
            }
        }

        auto finish_tail = [&](const uint16_t* lits, int start_i, int end_i, bool need_8,
                               __m256i& b0, __m256i& b1, __m256i& b2, __m256i& b3,
                               __m256i& b4, __m256i& b5, __m256i& b6, __m256i& b7) {
            for (int j = start_i; j < end_i; ++j) {
                const __m256i* p0 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[j]) * 8);
                __m256i m = _mm256_loadu_si256(p0);
                __m256i n = _mm256_loadu_si256(p0 + 1);
                __m256i c1 = _mm256_and_si256(b0, m); b0 = _mm256_xor_si256(b0, m);
                __m256i c2; csa256(b1, c2, b1, n, c1);
                __m256i k2 = _mm256_and_si256(b2, c2); b2 = _mm256_xor_si256(b2, c2);
                __m256i k3 = _mm256_and_si256(b3, k2); b3 = _mm256_xor_si256(b3, k2);
                __m256i k4 = _mm256_and_si256(b4, k3); b4 = _mm256_xor_si256(b4, k3);
                __m256i k5 = _mm256_and_si256(b5, k4); b5 = _mm256_xor_si256(b5, k4);
                if (!need_8) { b6 = _mm256_xor_si256(b6, k5); }
                else { __m256i k6 = _mm256_and_si256(b6, k5); b6 = _mm256_xor_si256(b6, k5); b7 = _mm256_xor_si256(b7, k6); }
            }
        };

        __m256i a0 = _mm512_castsi512_si256(B0), a1 = _mm512_castsi512_si256(B1);
        __m256i a2 = _mm512_castsi512_si256(B2), a3 = _mm512_castsi512_si256(B3);
        __m256i a4 = _mm512_castsi512_si256(B4), a5 = _mm512_castsi512_si256(B5);
        __m256i a6 = _mm512_castsi512_si256(B6), a7 = _mm512_castsi512_si256(B7);
        if (inc0 > min_inc) finish_tail(lits0, min_inc, inc0, need_8_0, a0, a1, a2, a3, a4, a5, a6, a7);
        cnt0_out = finalize_csa256_clause(inc0, need_8_0, a0, a1, a2, a3, a4, a5, a6, a7,
                                          valid_masks64, quad_mask64, grade_cap, quad_cap, global_cap,
                                          quad_out0, fmasks0, fg0);

        __m256i h0 = _mm512_extracti64x4_epi64(B0, 1), h1 = _mm512_extracti64x4_epi64(B1, 1);
        __m256i h2 = _mm512_extracti64x4_epi64(B2, 1), h3 = _mm512_extracti64x4_epi64(B3, 1);
        __m256i h4 = _mm512_extracti64x4_epi64(B4, 1), h5 = _mm512_extracti64x4_epi64(B5, 1);
        __m256i h6 = _mm512_extracti64x4_epi64(B6, 1), h7 = _mm512_extracti64x4_epi64(B7, 1);
        if (inc1 > min_inc) finish_tail(lits1, min_inc, inc1, need_8_1, h0, h1, h2, h3, h4, h5, h6, h7);
        cnt1_out = finalize_csa256_clause(inc1, need_8_1, h0, h1, h2, h3, h4, h5, h6, h7,
                                          valid_masks64, quad_mask64, grade_cap, quad_cap, global_cap,
                                          quad_out1, fmasks1, fg1);
    }
#endif

    inline void eval_clause_csa_trit_masks_custom(int k,
                                                  const uint64_t* bit_pair,
                                                  const uint64_t valid_masks64[4],
                                                  int thr_hi_s,
                                                  int thr_lo_s,
                                                  uint64_t pos_out[4],
                                                  uint64_t ge_lo_out[4]) const {
        const uint16_t* lits = clause_lits_ptr(k);
        const int inc = static_cast<int>(inc_count[k]);
        if (inc == 0) {
            for (int w = 0; w < 4; ++w) { pos_out[w] = valid_masks64[w]; ge_lo_out[w] = valid_masks64[w]; }
            return;
        }
        const __m256i zero = _mm256_setzero_si256();
        const __m256i ones = _mm256_cmpeq_epi32(zero, zero);
        __m256i b0 = zero, b1 = zero, b2 = zero, b3 = zero, b4 = zero, b5 = zero, b6 = zero, b7 = zero;
        const bool need_8bit = (inc > 42);
        int i = 0;
        for (; i + 4 <= inc; i += 4) {
            const __m256i* p0 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i]) * 8);
            const __m256i* p1 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i + 1]) * 8);
            const __m256i* p2 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i + 2]) * 8);
            const __m256i* p3 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i + 3]) * 8);
            __m256i c1a, c1b, c2a, c2b, c2c;
            csa256(b0, c1a, b0, _mm256_loadu_si256(p0), _mm256_loadu_si256(p1));
            csa256(b1, c2a, b1, _mm256_loadu_si256(p0 + 1), _mm256_loadu_si256(p1 + 1));
            csa256(b0, c1b, b0, _mm256_loadu_si256(p2), _mm256_loadu_si256(p3));
            csa256(b1, c2b, b1, _mm256_loadu_si256(p2 + 1), _mm256_loadu_si256(p3 + 1));
            csa256(b1, c2c, b1, c1a, c1b);
            __m256i c3a, c3b, c4;
            csa256(b2, c3a, b2, c2a, c2b);
            c3b = _mm256_and_si256(b2, c2c); b2 = _mm256_xor_si256(b2, c2c);
            csa256(b3, c4, b3, c3a, c3b);
            __m256i k4 = _mm256_and_si256(b4, c4); b4 = _mm256_xor_si256(b4, c4);
            __m256i k5 = _mm256_and_si256(b5, k4); b5 = _mm256_xor_si256(b5, k4);
            if (!need_8bit) { b6 = _mm256_xor_si256(b6, k5); }
            else { __m256i k6 = _mm256_and_si256(b6, k5); b6 = _mm256_xor_si256(b6, k5); b7 = _mm256_xor_si256(b7, k6); }
        }
        for (; i < inc; ++i) {
            const __m256i* p0 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i]) * 8);
            __m256i m = _mm256_loadu_si256(p0);
            __m256i n = _mm256_loadu_si256(p0 + 1);
            __m256i c1 = _mm256_and_si256(b0, m); b0 = _mm256_xor_si256(b0, m);
            __m256i c2; csa256(b1, c2, b1, n, c1);
            __m256i k2 = _mm256_and_si256(b2, c2); b2 = _mm256_xor_si256(b2, c2);
            __m256i k3 = _mm256_and_si256(b3, k2); b3 = _mm256_xor_si256(b3, k2);
            __m256i k4 = _mm256_and_si256(b4, k3); b4 = _mm256_xor_si256(b4, k3);
            __m256i k5 = _mm256_and_si256(b5, k4); b5 = _mm256_xor_si256(b5, k4);
            if (!need_8bit) { b6 = _mm256_xor_si256(b6, k5); }
            else { __m256i k6 = _mm256_and_si256(b6, k5); b6 = _mm256_xor_si256(b6, k5); b7 = _mm256_xor_si256(b7, k6); }
        }
        auto cmp_ge = [&](int thresh_s) -> __m256i {
            if (thresh_s <= 0) return ones;
            const int Kadd = (need_8bit ? 256 : 128) - thresh_s;
            if (Kadd <= 0) return zero;
            __m256i cy = zero;
            auto step = [&](__m256i b, int kbit) {
                cy = kbit ? _mm256_or_si256(b, cy) : _mm256_and_si256(b, cy);
            };
            step(b0, (Kadd >> 0) & 1); step(b1, (Kadd >> 1) & 1);
            step(b2, (Kadd >> 2) & 1); step(b3, (Kadd >> 3) & 1);
            step(b4, (Kadd >> 4) & 1); step(b5, (Kadd >> 5) & 1);
            step(b6, (Kadd >> 6) & 1);
            if (need_8bit) step(b7, (Kadd >> 7) & 1);
            return cy;
        };
        const __m256i v_valid = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(valid_masks64));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(pos_out),   _mm256_and_si256(cmp_ge(thr_hi_s), v_valid));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ge_lo_out), _mm256_and_si256(cmp_ge(thr_lo_s), v_valid));
    }

    inline void eval_clause_csa_shifted_scores_256(int k,
                                                   const uint64_t* bit_pair,
                                                   int16_t scores_out[256]) const {
        const uint16_t* lits = clause_lits_ptr(k);
        const int inc = static_cast<int>(inc_count[k]);
        if (inc == 0) {
            std::fill_n(scores_out, 256, int16_t{0});
            return;
        }
        const __m256i zero = _mm256_setzero_si256();
        __m256i b0 = zero, b1 = zero, b2 = zero, b3 = zero, b4 = zero, b5 = zero, b6 = zero, b7 = zero;
        const bool need_8bit = (inc > 42);
        for (int i = 0; i < inc; ++i) {
            const __m256i* p0 = reinterpret_cast<const __m256i*>(bit_pair + static_cast<size_t>(lits[i]) * 8);
            __m256i m = _mm256_loadu_si256(p0);
            __m256i n = _mm256_loadu_si256(p0 + 1);
            __m256i c1 = _mm256_and_si256(b0, m); b0 = _mm256_xor_si256(b0, m);
            __m256i c2; csa256(b1, c2, b1, n, c1);
            __m256i k2 = _mm256_and_si256(b2, c2); b2 = _mm256_xor_si256(b2, c2);
            __m256i k3 = _mm256_and_si256(b3, k2); b3 = _mm256_xor_si256(b3, k2);
            __m256i k4 = _mm256_and_si256(b4, k3); b4 = _mm256_xor_si256(b4, k3);
            __m256i k5 = _mm256_and_si256(b5, k4); b5 = _mm256_xor_si256(b5, k4);
            if (!need_8bit) {
                b6 = _mm256_xor_si256(b6, k5);
            } else {
                __m256i k6 = _mm256_and_si256(b6, k5); b6 = _mm256_xor_si256(b6, k5);
                b7 = _mm256_xor_si256(b7, k6);
            }
        }
        alignas(32) uint64_t pb[8][4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(pb[0]), b0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(pb[1]), b1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(pb[2]), b2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(pb[3]), b3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(pb[4]), b4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(pb[5]), b5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(pb[6]), b6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(pb[7]), b7);
        for (int w = 0; w < 4; ++w) {
            for (int bit = 0; bit < 64; ++bit) {
                int s = 0;
                for (int bp = 0; bp < (need_8bit ? 8 : 7); ++bp)
                    s |= static_cast<int>((pb[bp][w] >> bit) & 1ULL) << bp;
                scores_out[w * 64 + bit] = static_cast<int16_t>(s);
            }
        }
    }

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
                if (s != 0) {
                    int8_t ns = static_cast<int8_t>(s > 0 ? s - 1 : s + 1);
                    if (s == INC_THRESH || s == -INC_THRESH) set_state_local(k, j, ns);
                    else st[j] = ns;
                }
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
                if (zv == 0) continue;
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

    template <typename GetZFn>
    inline void feedback_type1_sparse_fn(int k, GetZFn&& get_z, FastRNG& rng) {
        const int off = sub_off[k];
        const int len = sub_len[k];
        int8_t* st = states.data() + state_base[k];
        const uint32_t skip_mask = (spec_den >= 2) ? (2U * spec_den - 1U) : 1U;
        const uint16_t* lits = clause_lits_ptr(k);
        const int inc = static_cast<int>(inc_count[k]);
        for (int i = 0; i < inc; ++i) {
            int gf = static_cast<int>(lits[i] >> 1);
            int j = gf - off;
            int8_t zv = get_z(gf);
            if (zv == 0) continue;
            int8_t s = st[j];
            if (s > 0 && zv > 0 && s < MAX_STATE) st[j] = static_cast<int8_t>(s + 1);
            else if (s < 0 && zv < 0 && s > MIN_STATE) st[j] = static_cast<int8_t>(s - 1);
        }
        for (int j = static_cast<int>(rng.next_u32() & skip_mask);
             j < len;
             j += 1 + static_cast<int>(rng.next_u32() & skip_mask)) {
            int8_t s = st[j];
            if (s == 0) continue;
            int8_t zv = get_z(off + j);
            if (zv == 0) continue;
            if ((s > 0 && zv < 0) || (s < 0 && zv > 0)) {
                int8_t ns = static_cast<int8_t>(s > 0 ? s - 1 : s + 1);
                if (s == INC_THRESH || s == -INC_THRESH) set_state_local(k, j, ns);
                else st[j] = ns;
            }
        }
    }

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

    size_t compact_literal_bytes() const {
        return active_literal_count() * 2ULL + static_cast<size_t>(K);
    }

    void save_bin(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(states.data()), states.size() * sizeof(int8_t));
    }

    void load_bin(std::istream& is) {
        is.read(reinterpret_cast<char*>(states.data()), states.size() * sizeof(int8_t));
        lit_pos.assign(states.size(), LIT_NONE);
        inc_count.assign(K, 0);
        for (int k = 0; k < K; ++k) {
            const int8_t* st = states.data() + state_base[k];
            uint8_t* lp = lit_pos.data() + state_base[k];
            uint16_t* lits = clause_lits_ptr(k);
            int len = sub_len[k];
            int off = sub_off[k];
            for (int j = 0; j < len; ++j) {
                uint8_t arm = state_to_arm(st[j]);
                if (arm == ARM_IGN) continue;
                if (static_cast<int>(inc_count[k]) >= lit_cap) break;
                lp[j] = static_cast<uint8_t>(inc_count[k]);
                uint16_t code = static_cast<uint16_t>((static_cast<uint32_t>(off + j) << 1) | (arm == ARM_NEG ? 1U : 0U));
                lits[inc_count[k]++] = code;
            }
        }
    }
};

}
