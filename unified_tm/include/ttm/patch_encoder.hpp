#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>
#include "ttm/clause_bank.hpp"
#include "ttm/rng.hpp"
#include "ttm/tensor.hpp"
#include "ttm/whitening.hpp"

namespace ttm {

struct WhitenedPatchEncoder {
    static constexpr int8_t INC_THRESH = 16;
    static constexpr int8_t MIN_STATE  = -64;
    static constexpr int8_t MAX_STATE  =  63;

    ZCAWhitener zca;
    int M = 128;
    bool twin_pol = true;
    bool dual_tau = false;
    int tau2_q8 = 185;
    int mis_pen = 1;
    int max_inc_l1 = 14;
    int S_l1 = 16;
    int n_dc_map = 16;
    int C_out = 272;
    int D_feat = 48;
    int W64_feat = 1;
    bool ac_only_mode = true;

    std::vector<int8_t> ta;
    std::vector<uint64_t> inc_pos;
    std::vector<uint64_t> inc_neg;
    std::vector<uint8_t> n_inc;
    std::vector<int16_t> thr_lo_p, thr_hi_p;
    std::vector<int16_t> thr_lo_n, thr_hi_n;

    uint64_t ac_mask[2] = {0ULL, 0ULL};
    uint64_t dc_mask[2] = {0ULL, 0ULL};

    inline void build_ac_dc_masks() {
        ac_mask[0] = ac_mask[1] = dc_mask[0] = dc_mask[1] = 0ULL;
        const int n_ac = dual_tau ? (2 * zca.D_ac) : zca.D_ac;
        for (int j = 0; j < n_ac; ++j) ac_mask[j >> 6] |= (1ULL << (j & 63));
        for (int j = n_ac; j < D_feat; ++j) dc_mask[j >> 6] |= (1ULL << (j & 63));
    }

    void encode_patches(const Image& img, std::vector<TernaryPatch128>& out_grid) const {
        if (!dual_tau) {
            zca.encode_image(img, out_grid);
            if (ac_only_mode) {
                for (auto& tp : out_grid) {
                    tp.pos[0] &= ac_mask[0]; tp.pos[1] &= ac_mask[1];
                    tp.neg[0] &= ac_mask[0]; tp.neg[1] &= ac_mask[1];
                }
            }
            return;
        }
        const int H = img.H, W = img.W, C = img.C;
        const int P = zca.P, half_p = P / 2, D_ac = zca.D_ac, D_pad = zca.D_pad;
        out_grid.resize(static_cast<size_t>(H) * W);
        if (D_ac == 48 && D_pad == 48 && P == 4 && C == 3 && H <= 32 && W <= 32) {
            const int pw = W + 4;
            uint8_t pad[3][36 * 36];
            for (int c = 0; c < 3; ++c) {
                const uint8_t* cb = img.px.data() + static_cast<size_t>(c) * H * W;
                for (int y = 0; y < H + 4; ++y) {
                    const uint8_t* sr = cb + static_cast<size_t>(ZCAWhitener::reflect_idx(y - 2, H)) * W;
                    uint8_t* dr = pad[c] + static_cast<size_t>(y) * pw;
                    for (int x = 0; x < W + 4; ++x) dr[x] = sr[ZCAWhitener::reflect_idx(x - 2, W)];
                }
            }
            const __m256i v_ones16  = _mm256_set1_epi16(1);
            const __m256i v_neg1024 = _mm256_set1_epi16(-1024);
            const __m256i v_pos1024 = _mm256_set1_epi16(1024);
            const int16_t* wp = zca.W_q10.data();
            const uint32_t veps = static_cast<uint32_t>(zca.var_eps);
            const int t1 = zca.tau_q8, t2 = tau2_q8;
            alignas(16) int32_t w4[4];
            auto load_4x4 = [&](int c, int cy, int cx) -> __m256i {
                const uint8_t* p = pad[c] + static_cast<size_t>(cy) * pw + cx;
                int32_t r0, r1, r2, r3;
                std::memcpy(&r0, p, 4);
                std::memcpy(&r1, p + pw, 4);
                std::memcpy(&r2, p + 2 * pw, 4);
                std::memcpy(&r3, p + 3 * pw, 4);
                return _mm256_cvtepu8_epi16(_mm_set_epi32(r3, r2, r1, r0));
            };
            auto hsum_epi32 = [](__m256i v) -> int {
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
                return _mm_cvtsi128_si32(s);
            };
            for (int cy = 0; cy < H; ++cy) {
                for (int cx = 0; cx < W; ++cx) {
                    __m256i p0 = load_4x4(0, cy, cx);
                    __m256i p1 = load_4x4(1, cy, cx);
                    __m256i p2 = load_4x4(2, cy, cx);
                    int sum_all = hsum_epi32(_mm256_madd_epi16(_mm256_add_epi16(_mm256_add_epi16(p0, p1), p2), v_ones16));
                    int mu = (sum_all + 24) / 48;
                    __m256i v_mu = _mm256_set1_epi16(static_cast<int16_t>(mu));
                    __m256i d0 = _mm256_sub_epi16(p0, v_mu);
                    __m256i d1 = _mm256_sub_epi16(p1, v_mu);
                    __m256i d2 = _mm256_sub_epi16(p2, v_mu);
                    uint32_t var_acc = static_cast<uint32_t>(hsum_epi32(
                        _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(d0, d0), _mm256_madd_epi16(d1, d1)),
                                         _mm256_madd_epi16(d2, d2))));
                    uint32_t std_i = isqrt32(var_acc / 48U + veps);
                    int inv_std_q16 = static_cast<int>(65536U / std::max<uint32_t>(1U, std_i));
                    __m256i v_inv = _mm256_set1_epi32(inv_std_q16);
                    auto scale_16 = [&](__m256i d16) -> __m256i {
                        __m256i lo = _mm256_srai_epi32(_mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(d16)), v_inv), 8);
                        __m256i hi = _mm256_srai_epi32(_mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(d16, 1)), v_inv), 8);
                        __m256i pk = _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 0xD8);
                        return _mm256_min_epi16(_mm256_max_epi16(pk, v_neg1024), v_pos1024);
                    };
                    __m256i vz0 = scale_16(d0);
                    __m256i vz1 = scale_16(d1);
                    __m256i vz2 = scale_16(d2);

                    TernaryPatch128 tp;
                    for (int j = 0; j < 48; j += 4) {
                        const int16_t* r0 = wp + static_cast<size_t>(j + 0) * 48;
                        const int16_t* r1 = wp + static_cast<size_t>(j + 1) * 48;
                        const int16_t* r2 = wp + static_cast<size_t>(j + 2) * 48;
                        const int16_t* r3 = wp + static_cast<size_t>(j + 3) * 48;
                        __m256i a0 = _mm256_add_epi32(_mm256_add_epi32(
                            _mm256_madd_epi16(vz0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0))),
                            _mm256_madd_epi16(vz1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + 16)))),
                            _mm256_madd_epi16(vz2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + 32))));
                        __m256i a1 = _mm256_add_epi32(_mm256_add_epi32(
                            _mm256_madd_epi16(vz0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1))),
                            _mm256_madd_epi16(vz1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + 16)))),
                            _mm256_madd_epi16(vz2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + 32))));
                        __m256i a2 = _mm256_add_epi32(_mm256_add_epi32(
                            _mm256_madd_epi16(vz0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2))),
                            _mm256_madd_epi16(vz1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2 + 16)))),
                            _mm256_madd_epi16(vz2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2 + 32))));
                        __m256i a3 = _mm256_add_epi32(_mm256_add_epi32(
                            _mm256_madd_epi16(vz0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3))),
                            _mm256_madd_epi16(vz1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3 + 16)))),
                            _mm256_madd_epi16(vz2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3 + 32))));
                        __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
                        __m128i s4 = _mm_srai_epi32(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)), 10);
                        _mm_store_si128(reinterpret_cast<__m128i*>(w4), s4);
                        for (int q = 0; q < 4; ++q) {
                            int w_q8 = w4[q];
                            int jj = j + q;
                            if (w_q8 > t1)       tp.pos[0] |= (1ULL << jj);
                            else if (w_q8 < -t1) tp.neg[0] |= (1ULL << jj);
                            int j2 = 48 + jj;
                            if (w_q8 > t2)       tp.pos[j2 >> 6] |= (1ULL << (j2 & 63));
                            else if (w_q8 < -t2) tp.neg[j2 >> 6] |= (1ULL << (j2 & 63));
                        }
                    }
                    out_grid[static_cast<size_t>(cy) * W + cx] = tp;
                }
            }
            return;
        }
        alignas(32) int16_t z_q8[128] = {};
        int raw[128];
        for (int cy = 0; cy < H; ++cy) {
            int ys[8];
            for (int dy = 0; dy < P; ++dy) ys[dy] = ZCAWhitener::reflect_idx(cy + dy - half_p, H);
            for (int cx = 0; cx < W; ++cx) {
                int xs[8];
                for (int dx = 0; dx < P; ++dx) xs[dx] = ZCAWhitener::reflect_idx(cx + dx - half_p, W);
                int sum_all = 0, idx = 0;
                for (int c = 0; c < C; ++c) {
                    const uint8_t* cb = img.px.data() + static_cast<size_t>(c) * H * W;
                    for (int dy = 0; dy < P; ++dy) {
                        const uint8_t* r = cb + static_cast<size_t>(ys[dy]) * W;
                        for (int dx = 0; dx < P; ++dx) { int v = r[xs[dx]]; raw[idx++] = v; sum_all += v; }
                    }
                }
                const int mu = (sum_all + D_ac / 2) / D_ac;
                uint32_t var_acc = 0;
                for (int i = 0; i < D_ac; ++i) { int d = raw[i] - mu; raw[i] = d; var_acc += static_cast<uint32_t>(d * d); }
                const uint32_t std_i = isqrt32(var_acc / static_cast<uint32_t>(D_ac) + static_cast<uint32_t>(zca.var_eps));
                const int inv_std_q16 = static_cast<int>(65536U / std::max<uint32_t>(1U, std_i));
                for (int i = 0; i < D_ac; ++i)
                    z_q8[i] = static_cast<int16_t>(std::clamp((raw[i] * inv_std_q16) >> 8, -1024, 1024));

                TernaryPatch128 tp;
                if (D_ac == 48 && D_pad == 48) {
                    const __m256i vz0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(z_q8));
                    const __m256i vz1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(z_q8 + 16));
                    const __m256i vz2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(z_q8 + 32));
                    const int16_t* wp = zca.W_q10.data();
                    alignas(16) int32_t w4[4];
                    for (int j = 0; j < 48; j += 4) {
                        const int16_t* r0 = wp + static_cast<size_t>(j + 0) * 48;
                        const int16_t* r1 = wp + static_cast<size_t>(j + 1) * 48;
                        const int16_t* r2 = wp + static_cast<size_t>(j + 2) * 48;
                        const int16_t* r3 = wp + static_cast<size_t>(j + 3) * 48;
                        __m256i a0 = _mm256_add_epi32(_mm256_add_epi32(
                            _mm256_madd_epi16(vz0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0))),
                            _mm256_madd_epi16(vz1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + 16)))),
                            _mm256_madd_epi16(vz2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + 32))));
                        __m256i a1 = _mm256_add_epi32(_mm256_add_epi32(
                            _mm256_madd_epi16(vz0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1))),
                            _mm256_madd_epi16(vz1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + 16)))),
                            _mm256_madd_epi16(vz2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + 32))));
                        __m256i a2 = _mm256_add_epi32(_mm256_add_epi32(
                            _mm256_madd_epi16(vz0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2))),
                            _mm256_madd_epi16(vz1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2 + 16)))),
                            _mm256_madd_epi16(vz2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2 + 32))));
                        __m256i a3 = _mm256_add_epi32(_mm256_add_epi32(
                            _mm256_madd_epi16(vz0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3))),
                            _mm256_madd_epi16(vz1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3 + 16)))),
                            _mm256_madd_epi16(vz2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3 + 32))));
                        __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
                        __m128i s4 = _mm_srai_epi32(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)), 10);
                        _mm_store_si128(reinterpret_cast<__m128i*>(w4), s4);
                        for (int q = 0; q < 4; ++q) {
                            int w_q8 = w4[q];
                            int jj = j + q;
                            if (w_q8 > zca.tau_q8)        tp.pos[0] |= (1ULL << jj);
                            else if (w_q8 < -zca.tau_q8)  tp.neg[0] |= (1ULL << jj);
                            int j2 = 48 + jj;
                            if (w_q8 > tau2_q8)           tp.pos[j2 >> 6] |= (1ULL << (j2 & 63));
                            else if (w_q8 < -tau2_q8)     tp.neg[j2 >> 6] |= (1ULL << (j2 & 63));
                        }
                    }
                } else {
                    for (int j = 0; j < D_ac; ++j) {
                        int w_q8 = dot_i16_avx2(z_q8, zca.W_q10.data() + static_cast<size_t>(j) * D_pad, D_pad) >> 10;
                        if (w_q8 > zca.tau_q8)        tp.pos[j >> 6] |= (1ULL << (j & 63));
                        else if (w_q8 < -zca.tau_q8)  tp.neg[j >> 6] |= (1ULL << (j & 63));
                        int j2 = D_ac + j;
                        if (w_q8 > tau2_q8)           tp.pos[j2 >> 6] |= (1ULL << (j2 & 63));
                        else if (w_q8 < -tau2_q8)     tp.neg[j2 >> 6] |= (1ULL << (j2 & 63));
                    }
                }
                out_grid[static_cast<size_t>(cy) * W + cx] = tp;
            }
        }
    }

    inline void sync_clause(int m) {
        const int D = D_feat;
        const int8_t* st = ta.data() + static_cast<size_t>(m) * D;
        uint64_t p0 = 0, p1 = 0, n0 = 0, n1 = 0;
        int cnt = 0;
        for (int j = 0; j < D; ++j) {
            if (st[j] >= INC_THRESH) { if (j < 64) p0 |= (1ULL << j); else p1 |= (1ULL << (j - 64)); ++cnt; }
            else if (st[j] <= -INC_THRESH) { if (j < 64) n0 |= (1ULL << j); else n1 |= (1ULL << (j - 64)); ++cnt; }
        }
        inc_pos[static_cast<size_t>(m) * 2 + 0] = p0; inc_pos[static_cast<size_t>(m) * 2 + 1] = p1;
        inc_neg[static_cast<size_t>(m) * 2 + 0] = n0; inc_neg[static_cast<size_t>(m) * 2 + 1] = n1;
        n_inc[m] = static_cast<uint8_t>(std::min(255, cnt));
    }

    inline int eval_pos(int m, const TernaryPatch128& tp) const {
        const uint64_t ip0 = inc_pos[static_cast<size_t>(m) * 2 + 0];
        const uint64_t in0 = inc_neg[static_cast<size_t>(m) * 2 + 0];
        int mat = popcnt64((ip0 & tp.pos[0]) | (in0 & tp.neg[0]));
        int mis = popcnt64((ip0 & tp.neg[0]) | (in0 & tp.pos[0]));
        if (W64_feat > 1) {
            const uint64_t ip1 = inc_pos[static_cast<size_t>(m) * 2 + 1];
            const uint64_t in1 = inc_neg[static_cast<size_t>(m) * 2 + 1];
            mat += popcnt64((ip1 & tp.pos[1]) | (in1 & tp.neg[1]));
            mis += popcnt64((ip1 & tp.neg[1]) | (in1 & tp.pos[1]));
        }
        return mat - mis_pen * mis;
    }

    inline int eval_neg_twin(int m, const TernaryPatch128& tp) const {
        if (ac_only_mode && mis_pen == 1) return -eval_pos(m, tp);
        const uint64_t ip0 = inc_pos[static_cast<size_t>(m) * 2 + 0];
        const uint64_t in0 = inc_neg[static_cast<size_t>(m) * 2 + 0];
        const uint64_t fp0 = (in0 & ac_mask[0]) | (ip0 & dc_mask[0]);
        const uint64_t fn0 = (ip0 & ac_mask[0]) | (in0 & dc_mask[0]);
        int mat = popcnt64((fp0 & tp.pos[0]) | (fn0 & tp.neg[0]));
        int mis = popcnt64((fp0 & tp.neg[0]) | (fn0 & tp.pos[0]));
        if (W64_feat > 1) {
            const uint64_t ip1 = inc_pos[static_cast<size_t>(m) * 2 + 1];
            const uint64_t in1 = inc_neg[static_cast<size_t>(m) * 2 + 1];
            const uint64_t fp1 = (in1 & ac_mask[1]) | (ip1 & dc_mask[1]);
            const uint64_t fn1 = (ip1 & ac_mask[1]) | (in1 & dc_mask[1]);
            mat += popcnt64((fp1 & tp.pos[1]) | (fn1 & tp.neg[1]));
            mis += popcnt64((fp1 & tp.neg[1]) | (fn1 & tp.pos[1]));
        }
        return mat - mis_pen * mis;
    }

    static inline int get_trit(const TernaryPatch128& tp, int j) {
        uint64_t bit = 1ULL << (j & 63);
        int w = j >> 6;
        if (tp.pos[w] & bit) return 1;
        if (tp.neg[w] & bit) return -1;
        return 0;
    }

    void type1_update(int m, const TernaryPatch128& tp, bool flip_ac, FastRNG& rng) {
        const int D = D_feat;
        const int n_ac = dual_tau ? (2 * zca.D_ac) : zca.D_ac;
        int8_t* st = ta.data() + static_cast<size_t>(m) * D;
        int cur_inc = static_cast<int>(n_inc[m]);
        for (int j = 0; j < D; ++j) {
            int x = get_trit(tp, j);
            if (flip_ac && j < n_ac) x = -x;
            int s = static_cast<int>(st[j]);
            if (x == 0) {
                if (s != 0 && rng.bounded(static_cast<uint32_t>(S_l1)) == 0)
                    st[j] = static_cast<int8_t>(s > 0 ? s - 1 : s + 1);
            } else if (x > 0) {
                if (s >= INC_THRESH) { if (s < MAX_STATE) st[j] = static_cast<int8_t>(s + 1); }
                else if (s <= -INC_THRESH) { st[j] = static_cast<int8_t>(std::min<int>(MAX_STATE, s + 2)); }
                else if (cur_inc < max_inc_l1 && rng.bounded(static_cast<uint32_t>(S_l1)) != 0) {
                    int ns = s + 1; st[j] = static_cast<int8_t>(ns); if (ns >= INC_THRESH) ++cur_inc;
                }
            } else {
                if (s <= -INC_THRESH) { if (s > MIN_STATE) st[j] = static_cast<int8_t>(s - 1); }
                else if (s >= INC_THRESH) { st[j] = static_cast<int8_t>(std::max<int>(MIN_STATE, s - 2)); }
                else if (cur_inc < max_inc_l1 && rng.bounded(static_cast<uint32_t>(S_l1)) != 0) {
                    int ns = s - 1; st[j] = static_cast<int8_t>(ns); if (ns <= -INC_THRESH) ++cur_inc;
                }
            }
        }
        sync_clause(m);
    }

    void fit_unsupervised(const std::vector<Image>& imgs, const std::vector<int>& train_indices,
                          int num_clauses, int patch_sz, bool use_twin, int tau_q8, double eps_zca,
                          int mis_p, int max_inc, int n_iters, int pos_pct, int neg_pct,
                          bool ac_only_clauses, FastRNG& rng,
                          bool use_dual_tau = false, int t2_q8 = 185, bool include_dc_out = true) {
        M = num_clauses;
        twin_pol = use_twin;
        mis_pen = mis_p;
        max_inc_l1 = max_inc;
        ac_only_mode = ac_only_clauses;
        zca.fit(imgs, train_indices, patch_sz, 160000, eps_zca, tau_q8, rng);
        dual_tau = use_dual_tau && (2 * zca.D_ac <= 128);
        tau2_q8 = t2_q8;
        if (dual_tau) {
            ac_only_mode = true;
            D_feat = 2 * zca.D_ac;
        } else if (ac_only_mode) {
            zca.D_dc = 0; zca.D_tot = zca.D_ac; zca.W64 = (zca.D_tot <= 64) ? 1 : 2;
            D_feat = zca.D_ac;
        } else {
            D_feat = zca.D_tot;
        }
        W64_feat = (D_feat <= 64) ? 1 : 2;
        build_ac_dc_masks();
        n_dc_map = include_dc_out ? ((imgs[train_indices[0]].C >= 3) ? 16 : 8) : 0;
        C_out = (twin_pol ? 2 * M : M) + n_dc_map;

        const int D = D_feat;
        ta.assign(static_cast<size_t>(M) * D, 0);
        inc_pos.assign(static_cast<size_t>(M) * 2, 0ULL);
        inc_neg.assign(static_cast<size_t>(M) * 2, 0ULL);
        n_inc.assign(M, 0);
        thr_lo_p.assign(M, 0); thr_hi_p.assign(M, 1);
        thr_lo_n.assign(M, 0); thr_hi_n.assign(M, 1);

        const int n_tr = static_cast<int>(train_indices.size());
        const int n_pool_imgs = std::min(n_tr, 2500);
        const int per_img = 64;
        std::vector<int> img_sel(n_pool_imgs);
        std::vector<uint64_t> iseed(n_pool_imgs);
        for (int i = 0; i < n_pool_imgs; ++i) {
            img_sel[i] = train_indices[rng.bounded(static_cast<uint32_t>(n_tr))];
            iseed[i] = rng.next_u64() | 1ULL;
        }
        std::vector<TernaryPatch128> pool(static_cast<size_t>(n_pool_imgs) * per_img);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n_pool_imgs; ++i) {
            FastRNG lrng(iseed[i]);
            std::vector<TernaryPatch128> grid;
            encode_patches(imgs[img_sel[i]], grid);
            const int gsz = static_cast<int>(grid.size());
            for (int k = 0; k < per_img; ++k) {
                pool[static_cast<size_t>(i) * per_img + k] = grid[lrng.bounded(static_cast<uint32_t>(gsz))];
            }
        }

        std::vector<int> cands;
        cands.reserve(M * 10);
        const int min_act = std::max(8, D / 4);
        for (size_t i = 0; i < pool.size() && static_cast<int>(cands.size()) < M * 10; ++i) {
            int ac = popcnt64(pool[i].pos[0] | pool[i].neg[0])
                   + (W64_feat > 1 ? popcnt64(pool[i].pos[1] | pool[i].neg[1]) : 0);
            if (ac >= min_act) cands.push_back(static_cast<int>(i));
        }
        while (static_cast<int>(cands.size()) < M) cands.push_back(static_cast<int>(rng.bounded(static_cast<uint32_t>(pool.size()))));

        std::vector<int> best_sim(cands.size(), -9999);
        int cur_pick = cands[rng.bounded(static_cast<uint32_t>(cands.size()))];
        for (int m = 0; m < M; ++m) {
            if (m > 0) {
                const TernaryPatch128& prev = pool[cur_pick];
                int best_ci = 0, min_max_sim = 999999;
                for (size_t ci = 0; ci < cands.size(); ++ci) {
                    const TernaryPatch128& cp = pool[cands[ci]];
                    int s_pos = popcnt64((prev.pos[0] & cp.pos[0]) | (prev.neg[0] & cp.neg[0]))
                              - popcnt64((prev.pos[0] & cp.neg[0]) | (prev.neg[0] & cp.pos[0]));
                    if (W64_feat > 1) {
                        s_pos += popcnt64((prev.pos[1] & cp.pos[1]) | (prev.neg[1] & cp.neg[1]))
                               - popcnt64((prev.pos[1] & cp.neg[1]) | (prev.neg[1] & cp.pos[1]));
                    }
                    int sim = twin_pol ? std::abs(s_pos) : s_pos;
                    if (sim > best_sim[ci]) best_sim[ci] = sim;
                    if (best_sim[ci] < min_max_sim) { min_max_sim = best_sim[ci]; best_ci = static_cast<int>(ci); }
                }
                cur_pick = cands[best_ci];
                best_sim[best_ci] = 999999;
            }
            const TernaryPatch128& sp = pool[cur_pick];
            int8_t* st = ta.data() + static_cast<size_t>(m) * D;
            std::vector<int> act_j;
            for (int j = 0; j < D; ++j) if (get_trit(sp, j) != 0) act_j.push_back(j);
            for (int i = static_cast<int>(act_j.size()) - 1; i > 0; --i)
                std::swap(act_j[i], act_j[rng.bounded(static_cast<uint32_t>(i + 1))]);
            int keep = std::min(static_cast<int>(act_j.size()), max_inc_l1);
            for (int i = 0; i < keep; ++i) st[act_j[i]] = static_cast<int8_t>(get_trit(sp, act_j[i]) * (INC_THRESH + 4));
            sync_clause(m);
        }

        std::vector<int> wins(M, 0);
        const int psz = static_cast<int>(pool.size());
        for (int it = 0; it < n_iters; ++it) {
            const TernaryPatch128& tp = pool[rng.bounded(static_cast<uint32_t>(psz))];
            const int tw = (it * 2) / std::max(1, M);
            int w1 = 0, w2 = 1; bool f1 = false, f2 = false;
            int s1 = -999999, s2 = -999999;
            for (int m = 0; m < M; ++m) {
                int sp = eval_pos(m, tp);
                int sn = twin_pol ? eval_neg_twin(m, tp) : -999999;
                bool fl = (sn > sp);
                int raw = fl ? sn : sp;
                int adj = raw - std::clamp((wins[m] - tw) / 8, -4, 8);
                if (adj > s1) { s2 = s1; w2 = w1; f2 = f1; s1 = adj; w1 = m; f1 = fl; }
                else if (adj > s2) { s2 = adj; w2 = m; f2 = fl; }
            }
            ++wins[w1]; type1_update(w1, tp, f1, rng);
            if (w2 != w1) { ++wins[w2]; type1_update(w2, tp, f2, rng); }
        }

        const int n_cal = std::min(n_tr, 1200);
        std::vector<int> cal_idx(n_cal);
        for (int i = 0; i < n_cal; ++i) cal_idx[i] = train_indices[rng.bounded(static_cast<uint32_t>(n_tr))];
        constexpr int H_OFF = 256, H_BINS = 513;
        std::vector<int64_t> hp(static_cast<size_t>(M) * H_BINS, 0), hn(static_cast<size_t>(M) * H_BINS, 0);

        const bool fast_sym = ac_only_mode && (mis_pen == 1);
        #pragma omp parallel
        {
            std::vector<int64_t> lhp(static_cast<size_t>(M) * H_BINS, 0), lhn(static_cast<size_t>(M) * H_BINS, 0);
            std::vector<TernaryPatch128> grid;
            #pragma omp for schedule(static)
            for (int ci = 0; ci < n_cal; ++ci) {
                const Image& im = imgs[cal_idx[ci]];
                encode_patches(im, grid);
                const int H2 = im.H / 2, W2 = im.W / 2;
                for (int by = 0; by < H2; ++by) {
                    int y0 = by * 2, y1 = y0 + 1;
                    for (int bx = 0; bx < W2; ++bx) {
                        int x0 = bx * 2, x1 = x0 + 1;
                        TernaryPatch128 p00 = grid[static_cast<size_t>(y0) * im.W + x0];
                        TernaryPatch128 p01 = grid[static_cast<size_t>(y0) * im.W + x1];
                        TernaryPatch128 p10 = grid[static_cast<size_t>(y1) * im.W + x0];
                        TernaryPatch128 p11 = grid[static_cast<size_t>(y1) * im.W + x1];
                        for (int m = 0; m < M; ++m) {
                            int s00 = eval_pos(m, p00), s01 = eval_pos(m, p01);
                            int s10 = eval_pos(m, p10), s11 = eval_pos(m, p11);
                            int mxp = std::max({s00, s01, s10, s11});
                            ++lhp[static_cast<size_t>(m) * H_BINS + std::clamp(mxp + H_OFF, 0, H_BINS - 1)];
                            if (twin_pol) {
                                int mxn = fast_sym ? -std::min({s00, s01, s10, s11})
                                                   : std::max({eval_neg_twin(m, p00), eval_neg_twin(m, p01), eval_neg_twin(m, p10), eval_neg_twin(m, p11)});
                                ++lhn[static_cast<size_t>(m) * H_BINS + std::clamp(mxn + H_OFF, 0, H_BINS - 1)];
                            }
                        }
                    }
                }
            }
            #pragma omp critical
            {
                for (size_t i = 0; i < hp.size(); ++i) { hp[i] += lhp[i]; hn[i] += lhn[i]; }
            }
        }
        auto calib_vec = [&](const std::vector<int64_t>& hist, std::vector<int16_t>& tlo, std::vector<int16_t>& thi) {
            for (int m = 0; m < M; ++m) {
                const int64_t* hr = hist.data() + static_cast<size_t>(m) * H_BINS;
                int64_t tot = 0;
                int min_b = H_BINS - 1, max_b = 0;
                for (int b = 0; b < H_BINS; ++b) {
                    tot += hr[b];
                    if (hr[b] > 0) { if (b < min_b) min_b = b; if (b > max_b) max_b = b; }
                }
                int64_t ql = (tot * neg_pct) / 100, qh = (tot * (100 - pos_pct)) / 100, acc = 0;
                int vlo = min_b - H_OFF, vhi = max_b - H_OFF;
                bool gl = false, gh = false;
                for (int b = min_b; b <= max_b; ++b) {
                    acc += hr[b];
                    if (!gl && acc >= ql) { vlo = b - H_OFF; gl = true; }
                    if (!gh && acc >= qh) { vhi = b - H_OFF; gh = true; break; }
                }
                if (vhi <= vlo) {
                    if (vlo > min_b - H_OFF) vlo = vhi - 1;
                    else vhi = std::min(max_b - H_OFF, vlo + 1);
                }
                tlo[m] = static_cast<int16_t>(vlo); thi[m] = static_cast<int16_t>(vhi);
            }
        };
        calib_vec(hp, thr_lo_p, thr_hi_p);
        if (twin_pol) calib_vec(hn, thr_lo_n, thr_hi_n);
        double al = 0; for (int m = 0; m < M; ++m) al += n_inc[m];
        std::cout << "  [PatchEncoder] patch=" << zca.P << " filters=" << M << (twin_pol ? "x2" : "")
                  << " channels=" << C_out << " avg_lits=" << std::fixed << std::setprecision(1) << (al / M) << "\n" << std::flush;
    }

    size_t compact_inference_bytes() const {
        return static_cast<size_t>(M) * W64_feat * 16 + static_cast<size_t>(M) * (twin_pol ? 8 : 4)
             + zca.W_q10.size() * sizeof(int16_t);
    }

    static inline __m256i popcnt_u64x4_pair(__m256i a, __m256i b, __m256i lut, __m256i mask0f, __m256i zero) {
        __m256i ca = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(a, mask0f)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(a, 4), mask0f)));
        __m256i cb = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask0f)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(b, 4), mask0f)));
        return _mm256_sad_epu8(_mm256_add_epi8(ca, cb), zero);
    }

    void encode_to_16x16(const Image& img, std::vector<TernaryPatch128>& pbuf, TernaryMap& out16) const {
        encode_patches(img, pbuf);
        const int H = img.H, W = img.W, H2 = H / 2, W2 = W / 2;
        out16.resize(H2, W2, C_out);

        const int iw = W + 1;
        int ii_stack[3][33 * 33];
        std::vector<int> ii_heap[3];
        int* ii_ptr[3] = {nullptr, nullptr, nullptr};
        if (n_dc_map > 0) {
            const bool use_stack = (H <= 32 && W <= 32);
            for (int c = 0; c < std::min(3, img.C); ++c) {
                if (use_stack) {
                    ii_ptr[c] = ii_stack[c];
                    std::fill_n(ii_ptr[c], iw, 0);
                } else {
                    ii_heap[c].assign(static_cast<size_t>(H + 1) * iw, 0);
                    ii_ptr[c] = ii_heap[c].data();
                }
                const uint8_t* src = img.px.data() + static_cast<size_t>(c) * H * W;
                for (int y = 0; y < H; ++y) {
                    int racc = 0;
                    ii_ptr[c][(y + 1) * iw] = 0;
                    for (int x = 0; x < W; ++x) {
                        racc += src[y * W + x];
                        ii_ptr[c][(y + 1) * iw + (x + 1)] = ii_ptr[c][y * iw + (x + 1)] + racc;
                    }
                }
            }
        }
        auto box_mean = [&](int c, int y0, int x0, int y1, int x1) -> int {
            y0 = std::max(0, y0); x0 = std::max(0, x0); y1 = std::min(H - 1, y1); x1 = std::min(W - 1, x1);
            const int* ii = ii_ptr[c];
            int s = ii[(y1 + 1) * iw + (x1 + 1)] - ii[y0 * iw + (x1 + 1)]
                  - ii[(y1 + 1) * iw + x0]       + ii[y0 * iw + x0];
            return s / std::max(1, (y1 - y0 + 1) * (x1 - x0 + 1));
        };
        auto dual_trit = [](int v, int thr, int band) -> int8_t {
            return (v > thr + band) ? int8_t{1} : ((v < thr - band) ? int8_t{-1} : int8_t{0});
        };

        const int n_rect = twin_pol ? (2 * M) : M;
        const bool fast_sym = ac_only_mode && (mis_pen == 1);
        const bool use_avx2_4p = fast_sym && (W64_feat == 2);
        const __m256i pop_lut = _mm256_setr_epi8(
            0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
            0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m256i vzero = _mm256_setzero_si256();
        alignas(32) int64_t sc4[4];

        for (int by = 0; by < H2; ++by) {
            int y0 = by * 2, y1 = y0 + 1;
            for (int bx = 0; bx < W2; ++bx) {
                int x0 = bx * 2, x1 = x0 + 1;
                const TernaryPatch128& p00 = pbuf[static_cast<size_t>(y0) * W + x0];
                const TernaryPatch128& p01 = pbuf[static_cast<size_t>(y0) * W + x1];
                const TernaryPatch128& p10 = pbuf[static_cast<size_t>(y1) * W + x0];
                const TernaryPatch128& p11 = pbuf[static_cast<size_t>(y1) * W + x1];
                int8_t* dst = out16.pixel_ptr(by, bx);
                if (use_avx2_4p) {
                    const __m256i vp0 = _mm256_set_epi64x(static_cast<long long>(p11.pos[0]), static_cast<long long>(p10.pos[0]),
                                                          static_cast<long long>(p01.pos[0]), static_cast<long long>(p00.pos[0]));
                    const __m256i vn0 = _mm256_set_epi64x(static_cast<long long>(p11.neg[0]), static_cast<long long>(p10.neg[0]),
                                                          static_cast<long long>(p01.neg[0]), static_cast<long long>(p00.neg[0]));
                    const __m256i vp1 = _mm256_set_epi64x(static_cast<long long>(p11.pos[1]), static_cast<long long>(p10.pos[1]),
                                                          static_cast<long long>(p01.pos[1]), static_cast<long long>(p00.pos[1]));
                    const __m256i vn1 = _mm256_set_epi64x(static_cast<long long>(p11.neg[1]), static_cast<long long>(p10.neg[1]),
                                                          static_cast<long long>(p01.neg[1]), static_cast<long long>(p00.neg[1]));
                    const uint64_t* ip_base = inc_pos.data();
                    const uint64_t* in_base = inc_neg.data();
                    for (int m = 0; m < M; ++m) {
                        const __m256i ip0 = _mm256_set1_epi64x(static_cast<long long>(ip_base[static_cast<size_t>(m) * 2]));
                        const __m256i in0 = _mm256_set1_epi64x(static_cast<long long>(in_base[static_cast<size_t>(m) * 2]));
                        const __m256i ip1 = _mm256_set1_epi64x(static_cast<long long>(ip_base[static_cast<size_t>(m) * 2 + 1]));
                        const __m256i in1 = _mm256_set1_epi64x(static_cast<long long>(in_base[static_cast<size_t>(m) * 2 + 1]));
                        __m256i mat0 = _mm256_or_si256(_mm256_and_si256(ip0, vp0), _mm256_and_si256(in0, vn0));
                        __m256i mat1 = _mm256_or_si256(_mm256_and_si256(ip1, vp1), _mm256_and_si256(in1, vn1));
                        __m256i mis0 = _mm256_or_si256(_mm256_and_si256(ip0, vn0), _mm256_and_si256(in0, vp0));
                        __m256i mis1 = _mm256_or_si256(_mm256_and_si256(ip1, vn1), _mm256_and_si256(in1, vp1));
                        __m256i diff = _mm256_sub_epi64(
                            popcnt_u64x4_pair(mat0, mat1, pop_lut, mask0f, vzero),
                            popcnt_u64x4_pair(mis0, mis1, pop_lut, mask0f, vzero));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(sc4), diff);
                        int s0 = static_cast<int>(sc4[0]), s1 = static_cast<int>(sc4[1]);
                        int s2 = static_cast<int>(sc4[2]), s3 = static_cast<int>(sc4[3]);
                        int mxp = std::max(std::max(s0, s1), std::max(s2, s3));
                        int8_t tp = (mxp >= thr_hi_p[m]) ? int8_t{1} : ((mxp < thr_lo_p[m]) ? int8_t{-1} : int8_t{0});
                        if (twin_pol) {
                            int mxn = -std::min(std::min(s0, s1), std::min(s2, s3));
                            dst[2 * m]     = tp;
                            dst[2 * m + 1] = (mxn >= thr_hi_n[m]) ? int8_t{1} : ((mxn < thr_lo_n[m]) ? int8_t{-1} : int8_t{0});
                        } else {
                            dst[m] = tp;
                        }
                    }
                } else {
                    for (int m = 0; m < M; ++m) {
                        int s00 = eval_pos(m, p00), s01 = eval_pos(m, p01);
                        int s10 = eval_pos(m, p10), s11 = eval_pos(m, p11);
                        int mxp = std::max({s00, s01, s10, s11});
                        int8_t tp = (mxp >= thr_hi_p[m]) ? int8_t{1} : ((mxp < thr_lo_p[m]) ? int8_t{-1} : int8_t{0});
                        if (twin_pol) {
                            int mxn = fast_sym ? -std::min({s00, s01, s10, s11})
                                               : std::max({eval_neg_twin(m, p00), eval_neg_twin(m, p01), eval_neg_twin(m, p10), eval_neg_twin(m, p11)});
                            dst[2 * m]     = tp;
                            dst[2 * m + 1] = (mxn >= thr_hi_n[m]) ? int8_t{1} : ((mxn < thr_lo_n[m]) ? int8_t{-1} : int8_t{0});
                        } else {
                            dst[m] = tp;
                        }
                    }
                }
                if (n_dc_map > 0 && img.C >= 3) {
                    int cy = y0, cx = x0, ch = n_rect;
                    int r3 = box_mean(0, cy - 1, cx - 1, cy + 2, cx + 2);
                    int g3 = box_mean(1, cy - 1, cx - 1, cy + 2, cx + 2);
                    int b3 = box_mean(2, cy - 1, cx - 1, cy + 2, cx + 2);
                    int r7 = box_mean(0, cy - 3, cx - 3, cy + 4, cx + 4);
                    int g7 = box_mean(1, cy - 3, cx - 3, cy + 4, cx + 4);
                    int b7 = box_mean(2, cy - 3, cx - 3, cy + 4, cx + 4);
                    int L3 = (r3 + 2 * g3 + b3) >> 2, L7 = (r7 + 2 * g7 + b7) >> 2;
                    int RG3 = r3 - g3, RG7 = r7 - g7, BY3 = ((r3 + g3) >> 1) - b3, BY7 = ((r7 + g7) >> 1) - b7;
                    int sat3 = std::max({r3, g3, b3}) - std::min({r3, g3, b3});
                    dst[ch++] = dual_trit(L3, 85, 18); dst[ch++] = dual_trit(L3, 155, 18);
                    dst[ch++] = dual_trit(RG3, -18, 10); dst[ch++] = dual_trit(RG3, +18, 10);
                    dst[ch++] = dual_trit(BY3, -22, 12); dst[ch++] = dual_trit(BY3, +22, 12);
                    dst[ch++] = dual_trit(sat3, 32, 10); dst[ch++] = dual_trit(sat3, 84, 12);
                    dst[ch++] = dual_trit(L7, 118, 20); dst[ch++] = dual_trit(RG7, 0, 12);
                    dst[ch++] = dual_trit(BY7, 0, 14); dst[ch++] = dual_trit(L3 - L7, +14, 6);
                    dst[ch++] = dual_trit(L3 - L7, -14, 6); dst[ch++] = dual_trit(RG3 - RG7, 0, 8);
                    dst[ch++] = dual_trit(BY3 - BY7, 0, 10); dst[ch++] = dual_trit(std::abs(L3 - L7), 18, 6);
                } else if (n_dc_map >= 8 && img.C == 1) {
                    int cy = y0, cx = x0, ch = n_rect;
                    int l3 = box_mean(0, cy - 1, cx - 1, cy + 2, cx + 2);
                    int l7 = box_mean(0, cy - 3, cx - 3, cy + 4, cx + 4);
                    dst[ch++] = dual_trit(l3, 40, 14);  dst[ch++] = dual_trit(l3, 105, 18);
                    dst[ch++] = dual_trit(l3, 175, 18); dst[ch++] = dual_trit(l7, 55, 16);
                    dst[ch++] = dual_trit(l7, 130, 18); dst[ch++] = dual_trit(l3 - l7, +14, 6);
                    dst[ch++] = dual_trit(l3 - l7, -14, 6); dst[ch++] = dual_trit(std::abs(l3 - l7), 18, 6);
                }
            }
        }
    }

    void save_bin(std::ostream& os) const {
        zca.save_bin(os);
        int hdr[12] = {
            M, twin_pol ? 1 : 0, dual_tau ? 1 : 0, tau2_q8,
            mis_pen, max_inc_l1, S_l1, n_dc_map,
            C_out, D_feat, W64_feat, ac_only_mode ? 1 : 0
        };
        os.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        os.write(reinterpret_cast<const char*>(ta.data()), ta.size() * sizeof(int8_t));
        os.write(reinterpret_cast<const char*>(inc_pos.data()), inc_pos.size() * sizeof(uint64_t));
        os.write(reinterpret_cast<const char*>(inc_neg.data()), inc_neg.size() * sizeof(uint64_t));
        os.write(reinterpret_cast<const char*>(n_inc.data()), n_inc.size() * sizeof(uint8_t));
        os.write(reinterpret_cast<const char*>(thr_lo_p.data()), thr_lo_p.size() * sizeof(int16_t));
        os.write(reinterpret_cast<const char*>(thr_hi_p.data()), thr_hi_p.size() * sizeof(int16_t));
        os.write(reinterpret_cast<const char*>(thr_lo_n.data()), thr_lo_n.size() * sizeof(int16_t));
        os.write(reinterpret_cast<const char*>(thr_hi_n.data()), thr_hi_n.size() * sizeof(int16_t));
    }

    void load_bin(std::istream& is) {
        zca.load_bin(is);
        int hdr[12] = {};
        is.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        M = hdr[0]; twin_pol = (hdr[1] != 0); dual_tau = (hdr[2] != 0); tau2_q8 = hdr[3];
        mis_pen = hdr[4]; max_inc_l1 = hdr[5]; S_l1 = hdr[6]; n_dc_map = hdr[7];
        C_out = hdr[8]; D_feat = hdr[9]; W64_feat = hdr[10]; ac_only_mode = (hdr[11] != 0);
        ta.resize(static_cast<size_t>(M) * D_feat);
        inc_pos.resize(static_cast<size_t>(M) * 2);
        inc_neg.resize(static_cast<size_t>(M) * 2);
        n_inc.resize(M);
        thr_lo_p.resize(M); thr_hi_p.resize(M);
        thr_lo_n.resize(M); thr_hi_n.resize(M);
        is.read(reinterpret_cast<char*>(ta.data()), ta.size() * sizeof(int8_t));
        is.read(reinterpret_cast<char*>(inc_pos.data()), inc_pos.size() * sizeof(uint64_t));
        is.read(reinterpret_cast<char*>(inc_neg.data()), inc_neg.size() * sizeof(uint64_t));
        is.read(reinterpret_cast<char*>(n_inc.data()), n_inc.size() * sizeof(uint8_t));
        is.read(reinterpret_cast<char*>(thr_lo_p.data()), thr_lo_p.size() * sizeof(int16_t));
        is.read(reinterpret_cast<char*>(thr_hi_p.data()), thr_hi_p.size() * sizeof(int16_t));
        is.read(reinterpret_cast<char*>(thr_lo_n.data()), thr_lo_n.size() * sizeof(int16_t));
        is.read(reinterpret_cast<char*>(thr_hi_n.data()), thr_hi_n.size() * sizeof(int16_t));
        build_ac_dc_masks();
    }
};

struct ProbeResult {
    double pct_neg = 0, pct_unk = 0, pct_pos = 0;
    double min_ch_pos = 0, max_ch_pos = 0;
    double probe_val_acc = 0;
};

template <typename EncodeFn>
ProbeResult run_probe(const std::string& tag,
                      const std::vector<Image>& tr_imgs, const std::vector<int>& train_indices,
                      const std::vector<Image>& val_imgs, int num_classes,
                      int C_map, EncodeFn&& encode_16x16_fn, int probe_epochs = 12) {
    constexpr int N_BINS = 21;
    const int n_tr = static_cast<int>(train_indices.size());
    const int n_va = static_cast<int>(val_imgs.size());
    const int F = C_map * N_BINS;

    std::vector<uint8_t> X_tr(static_cast<size_t>(n_tr) * F, 0);
    std::vector<uint8_t> X_va(static_cast<size_t>(n_va) * F, 0);
    std::vector<int64_t> ch_pos(C_map, 0), ch_unk(C_map, 0), ch_neg(C_map, 0);

    auto extract_21 = [&](const TernaryMap& m, uint8_t* dst, bool count_stats,
                          std::vector<int64_t>& lp, std::vector<int64_t>& lu, std::vector<int64_t>& ln) {
        const int H = m.H, W = m.W, C = m.C;
        for (int y = 0; y < H; ++y) {
            int gy4 = std::min(3, (y * 4) / H), gy2 = std::min(1, (y * 2) / H);
            for (int x = 0; x < W; ++x) {
                int gx4 = std::min(3, (x * 4) / W), gx2 = std::min(1, (x * 2) / W);
                int b4 = gy4 * 4 + gx4, b2 = 16 + gy2 * 2 + gx2;
                const int8_t* px = m.pixel_ptr(y, x);
                for (int c = 0; c < C; ++c) {
                    int8_t v = px[c];
                    if (count_stats) {
                        if (v > 0) ++lp[c]; else if (v < 0) ++ln[c]; else ++lu[c];
                    }
                    if (v > 0) {
                        uint8_t* row = dst + static_cast<size_t>(c) * N_BINS;
                        if (row[b4] < 16) ++row[b4];
                        if (row[b2] < 16) ++row[b2];
                        if (row[20] < 16) ++row[20];
                    }
                }
            }
        }
    };

    #pragma omp parallel
    {
        TernaryMap tm;
        std::vector<int64_t> lp(C_map, 0), lu(C_map, 0), ln(C_map, 0);
        #pragma omp for schedule(static)
        for (int i = 0; i < n_tr; ++i) {
            encode_16x16_fn(tr_imgs[train_indices[i]], tm);
            extract_21(tm, X_tr.data() + static_cast<size_t>(i) * F, i < 1000, lp, lu, ln);
        }
        #pragma omp for schedule(static)
        for (int i = 0; i < n_va; ++i) {
            encode_16x16_fn(val_imgs[i], tm);
            extract_21(tm, X_va.data() + static_cast<size_t>(i) * F, false, lp, lu, ln);
        }
        #pragma omp critical
        {
            for (int c = 0; c < C_map; ++c) { ch_pos[c] += lp[c]; ch_unk[c] += lu[c]; ch_neg[c] += ln[c]; }
        }
    }

    int64_t tot_p = 0, tot_u = 0, tot_n = 0;
    double mn_p = 100.0, mx_p = 0.0;
    for (int c = 0; c < C_map; ++c) {
        int64_t ct = std::max<int64_t>(1, ch_pos[c] + ch_unk[c] + ch_neg[c]);
        double pp = 100.0 * ch_pos[c] / ct;
        if (pp < mn_p) mn_p = pp;
        if (pp > mx_p) mx_p = pp;
        tot_p += ch_pos[c]; tot_u += ch_unk[c]; tot_n += ch_neg[c];
    }
    int64_t tot_all = std::max<int64_t>(1, tot_p + tot_u + tot_n);

    const int C_PAD = (num_classes + 15) & ~15;
    std::vector<int16_t> W(static_cast<size_t>(F) * C_PAD, 0);
    std::vector<int32_t> W_acc(W.size(), 0);
    std::vector<int32_t> bias(num_classes, 0);
    std::vector<int64_t> bias_acc(num_classes, 0);
    int swa_n = 0;
    const int T_p = std::max(2000, F * 2);
    const uint32_t p_den = static_cast<uint32_t>(2 * T_p);

    std::vector<int> ord(n_tr);
    for (int i = 0; i < n_tr; ++i) ord[i] = i;
    FastRNG rng(42);
    std::vector<int> sc(num_classes);
    for (int ep = 1; ep <= probe_epochs; ++ep) {
        for (int i = n_tr - 1; i > 0; --i) std::swap(ord[i], ord[rng.bounded(static_cast<uint32_t>(i + 1))]);
        for (int ii = 0; ii < n_tr; ++ii) {
            int i = ord[ii];
            int tl = tr_imgs[train_indices[i]].label;
            const uint8_t* x = X_tr.data() + static_cast<size_t>(i) * F;
            for (int y = 0; y < num_classes; ++y) sc[y] = bias[y];
            for (int f = 0; f < F; ++f) {
                int a = x[f];
                if (a == 0) continue;
                const int16_t* wr = W.data() + static_cast<size_t>(f) * C_PAD;
                for (int y = 0; y < num_classes; ++y) sc[y] += a * wr[y];
            }
            int hw = (tl + 1) % num_classes, hs = -2000000000;
            for (int y = 0; y < num_classes; ++y) if (y != tl && sc[y] > hs) { hs = sc[y]; hw = y; }
            int ny = (rng.bounded(4U) != 0) ? hw : static_cast<int>(rng.bounded(static_cast<uint32_t>(num_classes - 1)));
            if (ny == tl) ny = (tl + 1) % num_classes;

            uint32_t pp = static_cast<uint32_t>(T_p - std::clamp(sc[tl], -T_p, T_p));
            uint32_t pn = static_cast<uint32_t>(T_p + std::clamp(sc[ny], -T_p, T_p));
            if (pp > 0) {
                uint32_t th = (pp >= p_den) ? 0xFFFFFFFFU : static_cast<uint32_t>((static_cast<uint64_t>(pp) << 32) / p_den);
                if (pp >= p_den || rng.next_u32() < th) bias[tl] += 1;
                for (int f = 0; f < F; ++f) if (x[f] && (pp >= p_den || rng.next_u32() < th)) {
                    int16_t& w = W[static_cast<size_t>(f) * C_PAD + tl];
                    if (w < 256) ++w;
                }
            }
            if (pn > 0) {
                uint32_t th = (pn >= p_den) ? 0xFFFFFFFFU : static_cast<uint32_t>((static_cast<uint64_t>(pn) << 32) / p_den);
                if (pn >= p_den || rng.next_u32() < th) bias[ny] -= 1;
                for (int f = 0; f < F; ++f) if (x[f] && (pn >= p_den || rng.next_u32() < th)) {
                    int16_t& w = W[static_cast<size_t>(f) * C_PAD + ny];
                    if (w > -256) --w;
                }
            }
        }
        if (ep >= probe_epochs / 2) {
            for (size_t k = 0; k < W.size(); ++k) W_acc[k] += W[k];
            for (int y = 0; y < num_classes; ++y) bias_acc[y] += bias[y];
            ++swa_n;
        }
    }

    int ok = 0;
    #pragma omp parallel for reduction(+:ok) schedule(static)
    for (int i = 0; i < n_va; ++i) {
        const uint8_t* x = X_va.data() + static_cast<size_t>(i) * F;
        int best_y = 0, best_s = -2000000000;
        for (int y = 0; y < num_classes; ++y) {
            int64_t s = bias_acc[y] / std::max(1, swa_n);
            for (int f = 0; f < F; ++f) if (x[f]) s += static_cast<int64_t>(x[f]) * (W_acc[static_cast<size_t>(f) * C_PAD + y] / std::max(1, swa_n));
            if (s > best_s) { best_s = static_cast<int>(s); best_y = y; }
        }
        if (best_y == val_imgs[i].label) ++ok;
    }

    ProbeResult res;
    res.pct_neg = 100.0 * tot_n / tot_all;
    res.pct_unk = 100.0 * tot_u / tot_all;
    res.pct_pos = 100.0 * tot_p / tot_all;
    res.min_ch_pos = mn_p;
    res.max_ch_pos = mx_p;
    res.probe_val_acc = 100.0 * ok / std::max(1, n_va);
    std::cout << "  [Probe " << tag << "] channels=" << C_map
              << " | trits=" << std::fixed << std::setprecision(1)
              << res.pct_neg << "%/" << res.pct_unk << "%/" << res.pct_pos
              << "% | linear_val=" << std::setprecision(2) << res.probe_val_acc << "%\n" << std::flush;
    return res;
}

}
