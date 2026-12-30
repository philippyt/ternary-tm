#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <istream>
#include <ostream>
#include <vector>
#include "ttm/clause_bank.hpp"
#include "ttm/rng.hpp"
#include "ttm/tensor.hpp"

namespace ttm {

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

static inline void transpose_8x8_u8(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3,
                                    const uint8_t* p4, const uint8_t* p5, const uint8_t* p6, const uint8_t* p7,
                                    uint64_t out_rows[8]) {
    __m128i t0 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0)),
                                   _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1)));
    __m128i t1 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p2)),
                                   _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p3)));
    __m128i t2 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p4)),
                                   _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p5)));
    __m128i t3 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p6)),
                                   _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p7)));
    __m128i s0 = _mm_unpacklo_epi16(t0, t1), s1 = _mm_unpackhi_epi16(t0, t1);
    __m128i s2 = _mm_unpacklo_epi16(t2, t3), s3 = _mm_unpackhi_epi16(t2, t3);
    __m128i u0 = _mm_unpacklo_epi32(s0, s2), u1 = _mm_unpackhi_epi32(s0, s2);
    __m128i u2 = _mm_unpacklo_epi32(s1, s3), u3 = _mm_unpackhi_epi32(s1, s3);
    out_rows[0] = static_cast<uint64_t>(_mm_cvtsi128_si64(u0));
    out_rows[1] = static_cast<uint64_t>(_mm_extract_epi64(u0, 1));
    out_rows[2] = static_cast<uint64_t>(_mm_cvtsi128_si64(u1));
    out_rows[3] = static_cast<uint64_t>(_mm_extract_epi64(u1, 1));
    out_rows[4] = static_cast<uint64_t>(_mm_cvtsi128_si64(u2));
    out_rows[5] = static_cast<uint64_t>(_mm_extract_epi64(u2, 1));
    out_rows[6] = static_cast<uint64_t>(_mm_cvtsi128_si64(u3));
    out_rows[7] = static_cast<uint64_t>(_mm_extract_epi64(u3, 1));
}

struct ChannelPlane {
    int H = 0, W = 0, C = 0;
    int sH = 0, sW = 0, G = 0;
    int stride_mode = 1;
    int pad_before = 0;
    int plane_stride = 0;
    std::vector<int8_t> data;

    inline void build_stride1(const TernaryMap& m) {
        H = m.H; W = m.W; C = m.C;
        sH = H; sW = W; G = H * W;
        stride_mode = 1;
        pad_before = 2 * W;
        const int pad_after = 2 * W + 64;
        plane_stride = ((pad_before + G + pad_after + 63) & ~63) | 64;
        const size_t total = static_cast<size_t>(2 * C) * plane_stride;
        if (data.size() != total) data.assign(total, 0);

        int8_t* base = data.data();
        const int n_ch = C;
        const int ps = plane_stride;
        const int pb = pad_before;
        const int8_t* mdata = m.data.data();
        const __m128i vzero = _mm_setzero_si128();
        const __m128i vone  = _mm_set1_epi8(1);
        const __m128i vneg2 = _mm_set1_epi8(-2);

        int p = 0;
        for (; p + 8 <= G; p += 8) {
            const uint8_t* r0 = reinterpret_cast<const uint8_t*>(mdata + static_cast<size_t>(p + 0) * n_ch);
            const uint8_t* r1 = r0 + n_ch;
            const uint8_t* r2 = r1 + n_ch;
            const uint8_t* r3 = r2 + n_ch;
            const uint8_t* r4 = r3 + n_ch;
            const uint8_t* r5 = r4 + n_ch;
            const uint8_t* r6 = r5 + n_ch;
            const uint8_t* r7 = r6 + n_ch;
            int c = 0;
            for (; c + 8 <= n_ch; c += 8) {
                uint64_t tr[8];
                transpose_8x8_u8(r0 + c, r1 + c, r2 + c, r3 + c, r4 + c, r5 + c, r6 + c, r7 + c, tr);
                for (int dc = 0; dc < 8; ++dc) {
                    __m128i v = _mm_cvtsi64_si128(static_cast<long long>(tr[dc]));
                    __m128i gt = _mm_cmpgt_epi8(v, vzero);
                    __m128i lt = _mm_cmpgt_epi8(vzero, v);
                    __m128i rp = _mm_or_si128(_mm_and_si128(gt, vone), _mm_and_si128(lt, vneg2));
                    __m128i rn = _mm_or_si128(_mm_and_si128(lt, vone), _mm_and_si128(gt, vneg2));
                    int8_t* dp = base + static_cast<size_t>((c + dc) << 1) * ps + pb + p;
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(dp), rp);
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(dp + ps), rn);
                }
            }
            for (; c < n_ch; ++c) {
                int8_t* dp = base + static_cast<size_t>(c << 1) * ps + pb + p;
                int8_t* dn = dp + ps;
                for (int dp_i = 0; dp_i < 8; ++dp_i) {
                    int8_t v = mdata[static_cast<size_t>(p + dp_i) * n_ch + c];
                    dp[dp_i] = (v > 0) ? int8_t{1} : ((v < 0) ? int8_t{-2} : int8_t{0});
                    dn[dp_i] = (v < 0) ? int8_t{1} : ((v > 0) ? int8_t{-2} : int8_t{0});
                }
            }
        }
        for (; p < G; ++p) {
            const int8_t* row = mdata + static_cast<size_t>(p) * n_ch;
            for (int c = 0; c < n_ch; ++c) {
                int8_t v = row[c];
                int8_t* dp = base + static_cast<size_t>(c << 1) * ps + pb + p;
                dp[0]  = (v > 0) ? int8_t{1} : ((v < 0) ? int8_t{-2} : int8_t{0});
                dp[ps] = (v < 0) ? int8_t{1} : ((v > 0) ? int8_t{-2} : int8_t{0});
            }
        }
    }

    inline void build_stride2(const TernaryMap& m) {
        H = m.H; W = m.W; C = m.C;
        sH = (H + 1) / 2;
        sW = (W + 1) / 2;
        G = sH * sW;
        stride_mode = 2;
        pad_before = 2 * sW;
        const int pad_after = 2 * sW + 64;
        plane_stride = ((pad_before + G + pad_after + 63) & ~63) | 64;
        const size_t par_sz = static_cast<size_t>(2 * C) * plane_stride;
        const size_t total = 4 * par_sz;
        if (data.size() != total) data.assign(total, 0);

        const int n_ch = C;
        const int ps = plane_stride;
        const int pb = pad_before;
        const int8_t* mdata = m.data.data();
        for (int py = 0; py < 2; ++py) {
            for (int px = 0; px < 2; ++px) {
                int8_t* pbase = data.data() + static_cast<size_t>((py << 1) | px) * par_sz + pb;
                for (int c = 0; c < n_ch; ++c) {
                    int8_t* dp = pbase + static_cast<size_t>(c << 1) * ps;
                    int8_t* dn = dp + ps;
                    for (int ry = 0; ry < sH; ++ry) {
                        int y = (ry << 1) | py;
                        if (y >= H) break;
                        const int8_t* row = mdata + (static_cast<size_t>(y) * W) * n_ch + c;
                        int8_t* drp = dp + ry * sW;
                        int8_t* drn = dn + ry * sW;
                        for (int rx = 0; rx < sW; ++rx) {
                            int x = (rx << 1) | px;
                            if (x >= W) break;
                            int8_t v = row[static_cast<size_t>(x) * n_ch];
                            drp[rx] = (v > 0) ? int8_t{1} : ((v < 0) ? int8_t{-2} : int8_t{0});
                            drn[rx] = (v < 0) ? int8_t{1} : ((v > 0) ? int8_t{-2} : int8_t{0});
                        }
                    }
                }
            }
        }
    }
};

struct BitChannelPlane {
    int H = 0, W = 0, C = 0;
    int sH = 0, sW = 0, n_par = 1;
    std::vector<uint64_t> bits;

    static inline void transpose_8x8_u8(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3,
                                        const uint8_t* p4, const uint8_t* p5, const uint8_t* p6, const uint8_t* p7,
                                        uint64_t out_rows[8]) {
        __m128i t0 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0)),
                                       _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1)));
        __m128i t1 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p2)),
                                       _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p3)));
        __m128i t2 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p4)),
                                       _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p5)));
        __m128i t3 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p6)),
                                       _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p7)));
        __m128i s0 = _mm_unpacklo_epi16(t0, t1), s1 = _mm_unpackhi_epi16(t0, t1);
        __m128i s2 = _mm_unpacklo_epi16(t2, t3), s3 = _mm_unpackhi_epi16(t2, t3);
        __m128i u0 = _mm_unpacklo_epi32(s0, s2), u1 = _mm_unpackhi_epi32(s0, s2);
        __m128i u2 = _mm_unpacklo_epi32(s1, s3), u3 = _mm_unpackhi_epi32(s1, s3);
        out_rows[0] = static_cast<uint64_t>(_mm_cvtsi128_si64(u0));
        out_rows[1] = static_cast<uint64_t>(_mm_extract_epi64(u0, 1));
        out_rows[2] = static_cast<uint64_t>(_mm_cvtsi128_si64(u1));
        out_rows[3] = static_cast<uint64_t>(_mm_extract_epi64(u1, 1));
        out_rows[4] = static_cast<uint64_t>(_mm_cvtsi128_si64(u2));
        out_rows[5] = static_cast<uint64_t>(_mm_extract_epi64(u2, 1));
        out_rows[6] = static_cast<uint64_t>(_mm_cvtsi128_si64(u3));
        out_rows[7] = static_cast<uint64_t>(_mm_extract_epi64(u3, 1));
    }

    inline void build_stride1(const TernaryMap& m) {
        H = m.H; W = m.W; C = m.C;
        sH = H; sW = W; n_par = 1;
        const int G = H * W;
        assert(G <= 256);
        bits.assign(static_cast<size_t>(C) * 8, 0ULL);
        uint64_t* bptr = bits.data();
        const int8_t* mdata = m.data.data();
        const __m128i zero128 = _mm_setzero_si128();
        static const uint8_t zbuf[1024] = {};

        for (int g0 = 0; g0 < G; g0 += 8) {
            const int w = g0 >> 6, bshift = g0 & 63;
            const uint8_t* ptrs[8];
            for (int i = 0; i < 8; ++i) {
                int g = g0 + i;
                ptrs[i] = (g < G) ? reinterpret_cast<const uint8_t*>(mdata + static_cast<size_t>(g) * C) : zbuf;
            }
            int c0 = 0;
            for (; c0 + 8 <= C; c0 += 8) {
                uint64_t rows[8];
                transpose_8x8_u8(ptrs[0] + c0, ptrs[1] + c0, ptrs[2] + c0, ptrs[3] + c0,
                                 ptrs[4] + c0, ptrs[5] + c0, ptrs[6] + c0, ptrs[7] + c0, rows);
                for (int ci = 0; ci < 8; ++ci) {
                    __m128i v = _mm_cvtsi64_si128(static_cast<long long>(rows[ci]));
                    uint64_t neg8 = static_cast<uint64_t>(_mm_movemask_epi8(v)) & 0xFFULL;
                    uint64_t pos8 = static_cast<uint64_t>(_mm_movemask_epi8(_mm_cmpgt_epi8(v, zero128))) & 0xFFULL;
                    bptr[static_cast<size_t>(c0 + ci) * 8 + w]     |= (neg8 << bshift);
                    bptr[static_cast<size_t>(c0 + ci) * 8 + 4 + w] |= (pos8 << bshift);
                }
            }
            for (; c0 < C; ++c0) {
                for (int i = 0; i < 8 && g0 + i < G; ++i) {
                    int8_t v = static_cast<int8_t>(ptrs[i][c0]);
                    if (v < 0)      bptr[static_cast<size_t>(c0) * 8 + w]     |= (1ULL << (bshift + i));
                    else if (v > 0) bptr[static_cast<size_t>(c0) * 8 + 4 + w] |= (1ULL << (bshift + i));
                }
            }
        }
    }

    inline void build_stride2(const TernaryMap& m) {
        H = m.H; W = m.W; C = m.C;
        sH = (H + 1) / 2; sW = (W + 1) / 2; n_par = 4;
        const int G = sH * sW;
        assert(G <= 256);
        bits.assign(static_cast<size_t>(4 * C) * 8, 0ULL);
        uint64_t* bptr = bits.data();
        const int8_t* mdata = m.data.data();
        const __m128i zero128 = _mm_setzero_si128();
        static const uint8_t zbuf[1024] = {};

        for (int py = 0; py < 2; ++py) {
            for (int px = 0; px < 2; ++px) {
                const int par = (py << 1) | px;
                uint64_t* pbase = bptr + static_cast<size_t>(par * C) * 8;
                for (int g0 = 0; g0 < G; g0 += 8) {
                    const int w = g0 >> 6, bshift = g0 & 63;
                    const uint8_t* ptrs[8];
                    for (int i = 0; i < 8; ++i) {
                        int g = g0 + i;
                        if (g < G) {
                            int ry = g / sW, rx = g % sW;
                            int y = (ry << 1) | py, x = (rx << 1) | px;
                            ptrs[i] = (y < H && x < W)
                                    ? reinterpret_cast<const uint8_t*>(mdata + (static_cast<size_t>(y) * W + x) * C)
                                    : zbuf;
                        } else {
                            ptrs[i] = zbuf;
                        }
                    }
                    int c0 = 0;
                    for (; c0 + 8 <= C; c0 += 8) {
                        uint64_t rows[8];
                        transpose_8x8_u8(ptrs[0] + c0, ptrs[1] + c0, ptrs[2] + c0, ptrs[3] + c0,
                                         ptrs[4] + c0, ptrs[5] + c0, ptrs[6] + c0, ptrs[7] + c0, rows);
                        for (int ci = 0; ci < 8; ++ci) {
                            __m128i v = _mm_cvtsi64_si128(static_cast<long long>(rows[ci]));
                            uint64_t neg8 = static_cast<uint64_t>(_mm_movemask_epi8(v)) & 0xFFULL;
                            uint64_t pos8 = static_cast<uint64_t>(_mm_movemask_epi8(_mm_cmpgt_epi8(v, zero128))) & 0xFFULL;
                            pbase[static_cast<size_t>(c0 + ci) * 8 + w]     |= (neg8 << bshift);
                            pbase[static_cast<size_t>(c0 + ci) * 8 + 4 + w] |= (pos8 << bshift);
                        }
                    }
                    for (; c0 < C; ++c0) {
                        for (int i = 0; i < 8 && g0 + i < G; ++i) {
                            int8_t v = static_cast<int8_t>(ptrs[i][c0]);
                            if (v < 0)      pbase[static_cast<size_t>(c0) * 8 + w]     |= (1ULL << (bshift + i));
                            else if (v > 0) pbase[static_cast<size_t>(c0) * 8 + 4 + w] |= (1ULL << (bshift + i));
                        }
                    }
                }
            }
        }
    }

    static inline __m256i shift256_vec(__m256i v, int delta) {
        if (delta == 0) return v;
        if (delta > 0) {
            const int ws = delta >> 6, bs = delta & 63;
            __m256i r;
            if (ws == 0)      r = v;
            else if (ws == 1) r = _mm256_and_si256(_mm256_permute4x64_epi64(v, 0x39), _mm256_set_epi64x(0, -1, -1, -1));
            else if (ws == 2) r = _mm256_and_si256(_mm256_permute4x64_epi64(v, 0x4E), _mm256_set_epi64x(0, 0, -1, -1));
            else if (ws == 3) r = _mm256_and_si256(_mm256_permute4x64_epi64(v, 0x93), _mm256_set_epi64x(0, 0, 0, -1));
            else              return _mm256_setzero_si256();
            if (bs != 0) {
                __m256i lo = _mm256_srli_epi64(r, bs);
                __m256i hi = _mm256_and_si256(_mm256_permute4x64_epi64(_mm256_slli_epi64(r, 64 - bs), 0x39),
                                              _mm256_set_epi64x(0, -1, -1, -1));
                r = _mm256_or_si256(lo, hi);
            }
            return r;
        } else {
            const int ad = -delta, ws = ad >> 6, bs = ad & 63;
            __m256i r;
            if (ws == 0)      r = v;
            else if (ws == 1) r = _mm256_and_si256(_mm256_permute4x64_epi64(v, 0x93), _mm256_set_epi64x(-1, -1, -1, 0));
            else if (ws == 2) r = _mm256_and_si256(_mm256_permute4x64_epi64(v, 0x4E), _mm256_set_epi64x(-1, -1, 0, 0));
            else if (ws == 3) r = _mm256_and_si256(_mm256_permute4x64_epi64(v, 0x39), _mm256_set_epi64x(-1, 0, 0, 0));
            else              return _mm256_setzero_si256();
            if (bs != 0) {
                __m256i hi = _mm256_slli_epi64(r, bs);
                __m256i lo = _mm256_and_si256(_mm256_permute4x64_epi64(_mm256_srli_epi64(r, 64 - bs), 0x93),
                                              _mm256_set_epi64x(-1, -1, -1, 0));
                r = _mm256_or_si256(hi, lo);
            }
            return r;
        }
    }
};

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
                std::copy(src + C_half, src + 2 * C_half, dst + H_dim + 6 + pix_idx * C_half);
            }
            ++pix_idx;
        }
    }
    int8_t loc[6];
    compute_loc_tags(oy, ox, oH, oW, loc);
    for (int t = 0; t < 6; ++t) dst[H_dim + t] = loc[t];
}

struct ConvHead {
    static constexpr int Q_BINS = 12;

    int num_classes = 10;
    int C_PAD = 16;
    int K = 0;
    int H_in = 0, W_in = 0, C_in = 0;
    int K_patch = 3, stride = 1, dilation = 1;
    int D_total = 0;
    int sy = 0, sx = 0, oH = 0, oW = 0, n_pos = 0;
    int sH = 0, sW = 0, G_grid = 0, n_blk = 1;
    int first_valid_g = 0;

    int T_margin = 3000;
    int W_max = 128;
    int grade_cap = 4;
    int quad_cap = 6;
    int global_cap = 8;
    uint32_t drop_num = 1;
    uint32_t drop_den = 4;
    int neg_hard_pct = 75;

    ClauseBank bank;
    std::vector<int16_t> W;
    std::vector<int16_t> W_swa;
    std::vector<int32_t> bias;
    std::vector<int32_t> bias_swa;
    std::vector<int32_t> W_acc;
    std::vector<int64_t> bias_acc;
    int swa_count = 0;
    bool swa_equal_mode = false;
    int cur_w_max = 128;

    std::vector<int> owner_class;
    std::vector<int8_t> owner_pol;
    std::vector<std::vector<int>> class_clauses;

    uint32_t valid_masks[8] = {};
    uint64_t valid_masks64[4] = {};
    uint64_t quad_mask64[12][4] = {};
    std::vector<uint16_t> grid_quad_mask;
    std::vector<int16_t> grid_oy, grid_ox;
    int loc_stride = 0;
    std::vector<int8_t> loc_plane;
    std::vector<int32_t> lit_off;
    uint64_t loc_bit_mis[12][4] = {};
    std::vector<int32_t> feat_bit_base;
    std::vector<int16_t> feat_bit_delta;
    std::vector<int8_t>  feat_dy, feat_dx;
    std::vector<int16_t> feat_ch;

    void init(int n_cls, int num_clauses, int h_in, int w_in, int c_in,
              int k_patch, int strd, FastRNG& rng,
              int t_margin = 3000, int w_max = 128,
              uint32_t s_den = 128, int max_inc = 40,
              int abs_num = 1, int abs_den = 2,
              int gr_cap = 4, int q_cap = 6, int g_cap = 8,
              uint32_t d_num = 1, uint32_t d_den = 4, int nh_pct = 75,
              bool use_subspace_routing = true, int dil = 1) {
        assert(strd == 1 || strd == 2);
        num_classes = n_cls;
        C_PAD = (n_cls + 15) & ~15;
        K = num_clauses;
        H_in = h_in; W_in = w_in; C_in = c_in;
        K_patch = k_patch; stride = strd; dilation = std::max(1, dil);
        const int C_half = c_in / 2;
        const int H_dim = k_patch * k_patch * C_half;
        D_total = 2 * H_dim + 6;
        T_margin = t_margin; W_max = w_max; cur_w_max = w_max;
        grade_cap = std::max(1, gr_cap);
        quad_cap = std::max(1, q_cap);
        global_cap = std::max(1, g_cap);
        drop_num = d_num; drop_den = d_den;
        neg_hard_pct = nh_pct;

        std::vector<int> sub_off(K, 0), sub_len(K, D_total);
        if (use_subspace_routing && C_half > 0) {
            for (int k = 0; k < K; ++k) {
                int bucket = (k / std::max(1, num_classes)) % 10;
                if (bucket < 3)      { sub_off[k] = 0;     sub_len[k] = H_dim + 6; }
                else if (bucket < 6) { sub_off[k] = H_dim; sub_len[k] = H_dim + 6; }
                else                 { sub_off[k] = 0;     sub_len[k] = D_total; }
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
        assert(H_in >= eff_span && W_in >= eff_span);
        sy = half; sx = half;
        const int ey = H_in - half;
        const int ex = W_in - half;
        oH = (ey - sy + stride - 1) / stride;
        oW = (ex - sx + stride - 1) / stride;
        n_pos = oH * oW;

        sH = (stride == 1) ? H_in : ((H_in + 1) / 2);
        sW = (stride == 1) ? W_in : ((W_in + 1) / 2);
        G_grid = oH * sW;
        n_blk = (G_grid + 31) / 32;
        assert(n_blk >= 1 && n_blk <= 8);

        for (int b = 0; b < 8; ++b) valid_masks[b] = 0;
        for (int q = 0; q < 12; ++q) for (int w = 0; w < 4; ++w) quad_mask64[q][w] = 0ULL;
        for (int t = 0; t < 12; ++t) for (int w = 0; w < 4; ++w) loc_bit_mis[t][w] = 0ULL;
        grid_quad_mask.assign(G_grid, 0);
        grid_oy.assign(G_grid, 0);
        grid_ox.assign(G_grid, 0);
        loc_stride = ((G_grid + 63) & ~63) | 64;
        loc_plane.assign(static_cast<size_t>(12) * loc_stride, 0);
        first_valid_g = -1;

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

                int g = (stride == 1) ? (oy * sW + (sx + ox)) : (oy * sW + ox);
                if (first_valid_g < 0) first_valid_g = g;
                valid_masks[g >> 5] |= (1U << (g & 31));
                grid_quad_mask[g] = qm;
                for (int q = 0; q < 11; ++q) {
                    if (qm & (1U << q)) quad_mask64[q][g >> 6] |= (1ULL << (g & 63));
                }
                quad_mask64[11][g >> 6] |= (1ULL << (g & 63));
                grid_oy[g] = static_cast<int16_t>(oy);
                grid_ox[g] = static_cast<int16_t>(ox);

                int8_t loc[6];
                compute_loc_tags(oy, ox, oH, oW, loc);
                for (int t = 0; t < 6; ++t) {
                    if (loc[t] > 0) {
                        loc_plane[static_cast<size_t>(t << 1) * loc_stride + g] = 1;
                        loc_plane[static_cast<size_t>((t << 1) | 1) * loc_stride + g] = -2;
                        loc_bit_mis[(t << 1) | 1][g >> 6] |= (1ULL << (g & 63));
                    } else if (loc[t] < 0) {
                        loc_plane[static_cast<size_t>(t << 1) * loc_stride + g] = -2;
                        loc_plane[static_cast<size_t>((t << 1) | 1) * loc_stride + g] = 1;
                        loc_bit_mis[t << 1][g >> 6] |= (1ULL << (g & 63));
                    }
                }
            }
        }
        for (int w = 0; w < 4; ++w) {
            valid_masks64[w] = static_cast<uint64_t>(valid_masks[2 * w])
                             | (static_cast<uint64_t>(valid_masks[2 * w + 1]) << 32);
        }

        const int G_plane = sH * sW;
        const int pad_before = (stride == 1) ? (2 * W_in) : (2 * sW);
        const int pad_after  = (stride == 1) ? (2 * W_in + 64) : (2 * sW + 64);
        const int ps = ((pad_before + G_plane + pad_after + 63) & ~63) | 64;
        const int par_sz = 2 * C_in * ps;
        const int half_k = K_patch / 2;

        lit_off.assign(static_cast<size_t>(2 * D_total), 0);
        feat_bit_base.assign(D_total, -1);
        feat_bit_delta.assign(D_total, 0);
        feat_dy.assign(D_total, 0);
        feat_dx.assign(D_total, 0);
        feat_ch.assign(D_total, -1);
        for (int f = 0; f < D_total; ++f) {
            if (f >= H_dim && f < H_dim + 6) {
                int t = f - H_dim;
                lit_off[f << 1]       = -(static_cast<int32_t>((t << 1) * loc_stride) + 1);
                lit_off[(f << 1) | 1] = -(static_cast<int32_t>(((t << 1) | 1) * loc_stride) + 1);
                feat_bit_base[f]   = -(t + 1);
                feat_bit_delta[f]  = 0;
                feat_ch[f]         = static_cast<int16_t>(-(t + 1));
            } else {
                int half_idx = (f < H_dim) ? 0 : 1;
                int local = (half_idx == 0) ? f : (f - H_dim - 6);
                int pix_idx = local / C_half;
                int c_in_half = local % C_half;
                int ch_global = half_idx * C_half + c_in_half;
                int dy = (pix_idx / K_patch) - half_k;
                int dx = (pix_idx % K_patch) - half_k;

                int32_t delta = 0;
                int par_off = 0;
                int par_idx = 0;
                int bdelta = 0;
                if (stride == 1) {
                    bdelta = (sy + dy * dilation) * sW + (dx * dilation);
                    delta = pad_before + bdelta;
                } else {
                    int oy_base = sy + dy * dilation;
                    int ox_base = sx + dx * dilation;
                    int py = oy_base & 1, ry = oy_base >> 1;
                    int px = ox_base & 1, rx = ox_base >> 1;
                    par_idx = (py << 1) | px;
                    par_off = par_idx * par_sz;
                    bdelta = ry * sW + rx;
                    delta = pad_before + bdelta;
                }
                lit_off[f << 1]       = par_off + (ch_global << 1) * ps + delta;
                lit_off[(f << 1) | 1] = par_off + ((ch_global << 1) | 1) * ps + delta;
                feat_bit_base[f]  = par_idx * C_in + ch_global;
                feat_bit_delta[f] = static_cast<int16_t>(bdelta);
                feat_dy[f] = static_cast<int8_t>(dy * dilation);
                feat_dx[f] = static_cast<int8_t>(dx * dilation);
                feat_ch[f] = static_cast<int16_t>(ch_global);
            }
        }
    }

    void accumulate_swa() {
        if (swa_equal_mode) {
            for (size_t i = 0; i < W.size(); ++i) W_acc[i] += static_cast<int32_t>(W[i]);
            for (int y = 0; y < num_classes; ++y) bias_acc[y] += static_cast<int64_t>(bias[y]);
        } else if (swa_count == 0) {
            for (size_t i = 0; i < W.size(); ++i) W_acc[i] = static_cast<int32_t>(W[i]) << 4;
            for (int y = 0; y < num_classes; ++y) bias_acc[y] = static_cast<int64_t>(bias[y]) << 4;
        } else {
            for (size_t i = 0; i < W.size(); ++i) {
                W_acc[i] += (((static_cast<int32_t>(W[i]) << 4) - W_acc[i]) >> 3);
            }
            for (int y = 0; y < num_classes; ++y) {
                bias_acc[y] += (((static_cast<int64_t>(bias[y]) << 4) - bias_acc[y]) >> 3);
            }
        }
        ++swa_count;
    }

    void prepare_swa_weights() {
        if (swa_count <= 0) return;
        W_swa.resize(W.size());
        bias_swa.resize(num_classes);
        int mx = 0;
        if (swa_equal_mode) {
            const int cnt = swa_count;
            for (size_t i = 0; i < W.size(); ++i) {
                int16_t v = static_cast<int16_t>(W_acc[i] / cnt);
                W_swa[i] = v;
                int av = v < 0 ? -v : v;
                if (av > mx) mx = av;
            }
            for (int y = 0; y < num_classes; ++y) bias_swa[y] = static_cast<int32_t>(bias_acc[y] / cnt);
        } else {
            for (size_t i = 0; i < W.size(); ++i) {
                int16_t v = static_cast<int16_t>((W_acc[i] + 8) >> 4);
                W_swa[i] = v;
                int av = v < 0 ? -v : v;
                if (av > mx) mx = av;
            }
            for (int y = 0; y < num_classes; ++y) bias_swa[y] = static_cast<int32_t>((bias_acc[y] + 8) >> 4);
        }
        if (mx > cur_w_max) cur_w_max = mx;
    }

    void reset_swa(bool equal_weight = false) {
        std::fill(W_acc.begin(), W_acc.end(), 0);
        std::fill(bias_acc.begin(), bias_acc.end(), 0);
        W_swa.clear();
        bias_swa.clear();
        swa_count = 0;
        swa_equal_mode = equal_weight;
    }

    struct ForwardCache {
        const TernaryMap* in_map_ptr = nullptr;
        const int8_t* cached_plane_base = nullptr;
        std::vector<const int8_t*> lit_ptrs;
        std::vector<uint64_t> bit_pair;
        std::vector<uint8_t> clause_fired;
        std::vector<uint8_t> clause_dropped;
        std::vector<uint8_t> clause_quad;
        std::vector<int16_t> best_g;
        std::vector<int> active_clauses;
        std::vector<int> class_scores;
        std::vector<int16_t> tmp_cls16;
    };

    inline int score_from_active(ForwardCache& cache, bool use_swa) const {
        const bool swa_on = use_swa && (swa_count > 0);
        const bool use_swa_snap = swa_on && (W_swa.size() == W.size());
        cache.class_scores.assign(C_PAD, 0);
        for (int y = 0; y < num_classes; ++y) {
            cache.class_scores[y] = use_swa_snap ? bias_swa[y]
                                  : (swa_on ? (swa_equal_mode ? static_cast<int>(bias_acc[y] / swa_count) : static_cast<int>((bias_acc[y] + 8) >> 4))
                                            : bias[y]);
        }

        if (!swa_on || use_swa_snap) {
            const int16_t* w_base = use_swa_snap ? W_swa.data() : W.data();
            int* sc_ptr = cache.class_scores.data();
            if (C_PAD == 16) {
                __m256i sc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc_ptr));
                __m256i sc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc_ptr + 8));
                for (int k : cache.active_clauses) {
                    const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
                    const int16_t* wb = w_base + static_cast<size_t>(k) * Q_BINS * 16;
                    for (int q = 0; q < Q_BINS; ++q) {
                        int a = qv[q];
                        if (a == 0) continue;
                        const int16_t* wr = wb + static_cast<size_t>(q) * 16;
                        __m256i va = _mm256_set1_epi32(a);
                        sc0 = _mm256_add_epi32(sc0, _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr))), va));
                        sc1 = _mm256_add_epi32(sc1, _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + 8))), va));
                    }
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(sc_ptr), sc0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(sc_ptr + 8), sc1);
            } else if (cur_w_max <= 256) {
                if (static_cast<int>(cache.tmp_cls16.size()) < C_PAD) cache.tmp_cls16.resize(C_PAD);
                int16_t* tmp = cache.tmp_cls16.data();
                for (int k : cache.active_clauses) {
                    const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
                    const int16_t* wb = w_base + static_cast<size_t>(k) * Q_BINS * C_PAD;
                    int q_list[Q_BINS];
                    int nq = 0;
                    for (int q = 0; q < Q_BINS; ++q) if (qv[q]) q_list[nq++] = q;
                    if (nq == 0) continue;
                    int q0 = q_list[0];
                    const __m256i va0 = _mm256_set1_epi16(static_cast<int16_t>(qv[q0]));
                    const int16_t* wr0 = wb + static_cast<size_t>(q0) * C_PAD;
                    for (int y = 0; y < C_PAD; y += 16) {
                        __m256i acc = _mm256_mullo_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr0 + y)), va0);
                        for (int qi = 1; qi < nq; ++qi) {
                            int q = q_list[qi];
                            __m256i va = _mm256_set1_epi16(static_cast<int16_t>(qv[q]));
                            const int16_t* wr = wb + static_cast<size_t>(q) * C_PAD;
                            acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + y)), va));
                        }
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp + y), acc);
                    }
                    for (int y = 0; y < C_PAD; y += 16) {
                        __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp + y));
                        __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp + y + 8));
                        __m256i s0 = _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc_ptr + y)), _mm256_cvtepi16_epi32(lo));
                        __m256i s1 = _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc_ptr + y + 8)), _mm256_cvtepi16_epi32(hi));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(sc_ptr + y), s0);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(sc_ptr + y + 8), s1);
                    }
                }
            } else {
                for (int k : cache.active_clauses) {
                    const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
                    const int16_t* wb = w_base + static_cast<size_t>(k) * Q_BINS * C_PAD;
                    for (int q = 0; q < Q_BINS; ++q) {
                        int a = qv[q];
                        if (a == 0) continue;
                        const int16_t* wr = wb + static_cast<size_t>(q) * C_PAD;
                        const __m256i va = _mm256_set1_epi32(a);
                        for (int y = 0; y < C_PAD; y += 16) {
                            __m128i wlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + y));
                            __m128i whi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + y + 8));
                            __m256i s0 = _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc_ptr + y)), _mm256_mullo_epi32(_mm256_cvtepi16_epi32(wlo), va));
                            __m256i s1 = _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc_ptr + y + 8)), _mm256_mullo_epi32(_mm256_cvtepi16_epi32(whi), va));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(sc_ptr + y), s0);
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(sc_ptr + y + 8), s1);
                        }
                    }
                }
            }
        } else {
            for (int k : cache.active_clauses) {
                const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
                const int32_t* wb = W_acc.data() + static_cast<size_t>(k) * Q_BINS * C_PAD;
                for (int q = 0; q < Q_BINS; ++q) {
                    int a = qv[q];
                    if (a == 0) continue;
                    const int32_t* wr = wb + static_cast<size_t>(q) * C_PAD;
                    for (int y = 0; y < num_classes; ++y) {
                        int wv = swa_equal_mode ? (wr[y] / swa_count) : static_cast<int>((wr[y] + 8) >> 4);
                        cache.class_scores[y] += a * wv;
                    }
                }
            }
        }

        int best_y = 0;
        for (int y = 1; y < num_classes; ++y) {
            if (cache.class_scores[y] > cache.class_scores[best_y]) best_y = y;
        }
        return best_y;
    }

    void build_bit_pair_to(const BitChannelPlane& bplane, std::vector<uint64_t>& dst_buf) const {
        const size_t need_words = static_cast<size_t>(2 * D_total) * 8;
        if (dst_buf.size() < need_words) dst_buf.resize(need_words);
        uint64_t* bp_out = dst_buf.data();
        const uint64_t* bp_in = bplane.bits.data();
        const __m256i ones = _mm256_cmpeq_epi32(_mm256_setzero_si256(), _mm256_setzero_si256());

        for (int f = 0; f < D_total; ++f) {
            int32_t bi = feat_bit_base[f];
            uint64_t* lp = bp_out + static_cast<size_t>(f << 1) * 8;
            uint64_t* ln = lp + 8;
            if (bi < 0) {
                int t = -bi - 1;
                __m256i v_pos_mis = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(loc_bit_mis[t << 1]));
                __m256i v_neg_mis = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(loc_bit_mis[(t << 1) | 1]));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(lp),     v_neg_mis);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(lp + 4), _mm256_xor_si256(v_pos_mis, ones));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ln),     v_pos_mis);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ln + 4), _mm256_xor_si256(v_neg_mis, ones));
            } else {
                const uint64_t* s_neg = bp_in + static_cast<size_t>(bi) * 8;
                int delta = feat_bit_delta[f];
                __m256i vn = BitChannelPlane::shift256_vec(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_neg)), delta);
                __m256i vp = BitChannelPlane::shift256_vec(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_neg + 4)), delta);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(lp),     vp);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(lp + 4), _mm256_xor_si256(vn, ones));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ln),     vn);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ln + 4), _mm256_xor_si256(vp, ones));
            }
        }
    }

    void build_bit_pair(const BitChannelPlane& bplane, ForwardCache& cache) const {
        build_bit_pair_to(bplane, cache.bit_pair);
    }

    int forward_csa(const TernaryMap& in_map, const BitChannelPlane& bplane, ForwardCache& cache,
                    uint64_t sample_seed = 0, bool use_swa = false,
                    std::vector<uint64_t>* ext_bp = nullptr) const {
        const bool is_train = (sample_seed != 0);
        cache.in_map_ptr = &in_map;
        std::vector<uint64_t>& bp_vec = ext_bp ? *ext_bp : cache.bit_pair;
        build_bit_pair_to(bplane, bp_vec);
        const uint64_t* bp_out = bp_vec.data();

        cache.clause_fired.assign(K, 0);
        cache.clause_dropped.assign(K, 0);
        if (cache.clause_quad.size() != static_cast<size_t>(K) * Q_BINS) {
            cache.clause_quad.resize(static_cast<size_t>(K) * Q_BINS);
        }
        if (static_cast<int>(cache.best_g.size()) != K) cache.best_g.resize(K);
        cache.active_clauses.clear();

        const bool do_drop = is_train && (drop_num > 0 && drop_den > 1);
        FastRNG local_rng(sample_seed ? sample_seed : 1ULL);

        auto record_fire = [&](int k, int cnt, int fg, const uint32_t fmasks[8]) {
            if (cnt <= 0) return;
            cache.clause_fired[k] = 1;
            cache.active_clauses.push_back(k);
            if (is_train && cnt > 1) {
                int pick = static_cast<int>(local_rng.bounded(static_cast<uint32_t>(cnt)));
                int chosen = fg;
                for (int b = 0; b < n_blk; ++b) {
                    uint32_t m = fmasks[b];
                    int pc = popcnt32(m);
                    if (pick < pc) {
                        while (pick-- > 0) m &= m - 1U;
                        chosen = b * 32 + ctz32(m);
                        break;
                    }
                    pick -= pc;
                }
                cache.best_g[k] = static_cast<int16_t>(chosen);
            } else {
                cache.best_g[k] = static_cast<int16_t>(fg >= 0 ? fg : first_valid_g);
            }
        };

#if defined(__AVX512F__) && defined(__AVX512VL__)
        uint32_t fmasks0[8], fmasks1[8];
        int pending_k = -1;
        auto flush_one = [&](int k) {
            uint8_t* qout = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
            int fg = -1;
            int cnt = bank.eval_clause_csa_exact(k, bp_out, valid_masks64, quad_mask64, n_pos, first_valid_g,
                                                 grade_cap, quad_cap, global_cap, qout,
                                                 is_train ? fmasks0 : nullptr, &fg);
            record_fire(k, cnt, fg, fmasks0);
        };
        for (int k = 0; k < K; ++k) {
            if (do_drop && drop_clause_skip(sample_seed, k, drop_num, drop_den)) {
                cache.clause_dropped[k] = 1;
                continue;
            }
            if (bank.inc_count[k] == 0) {
                if (pending_k >= 0) { flush_one(pending_k); pending_k = -1; }
                flush_one(k);
                continue;
            }
            if (pending_k < 0) {
                pending_k = k;
            } else {
                uint8_t* q0 = cache.clause_quad.data() + static_cast<size_t>(pending_k) * Q_BINS;
                uint8_t* q1 = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
                int fg0 = -1, fg1 = -1, cnt0 = 0, cnt1 = 0;
                bank.eval_clause_csa_pair_avx512(pending_k, k, bp_out, valid_masks64, quad_mask64,
                                                 grade_cap, quad_cap, global_cap, q0, q1,
                                                 is_train ? fmasks0 : nullptr, is_train ? fmasks1 : nullptr,
                                                 &fg0, &fg1, cnt0, cnt1);
                record_fire(pending_k, cnt0, fg0, fmasks0);
                record_fire(k, cnt1, fg1, fmasks1);
                pending_k = -1;
            }
        }
        if (pending_k >= 0) flush_one(pending_k);
#else
        uint32_t fmasks[8];
        for (int k = 0; k < K; ++k) {
            if (do_drop && drop_clause_skip(sample_seed, k, drop_num, drop_den)) {
                cache.clause_dropped[k] = 1;
                continue;
            }
            uint8_t* qout = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
            int fg = -1;
            int cnt = bank.eval_clause_csa_exact(k, bp_out, valid_masks64, quad_mask64, n_pos, first_valid_g,
                                                 grade_cap, quad_cap, global_cap, qout,
                                                 is_train ? fmasks : nullptr, &fg);
            record_fire(k, cnt, fg, fmasks);
        }
#endif
        return score_from_active(cache, use_swa);
    }

    int forward(const TernaryMap& in_map, const ChannelPlane& plane, ForwardCache& cache,
                uint64_t sample_seed = 0, bool use_swa = false) const {
        const bool is_train = (sample_seed != 0);
        cache.in_map_ptr = &in_map;

        const int8_t* pbase = plane.data.data();
        if (cache.cached_plane_base != pbase || static_cast<int>(cache.lit_ptrs.size()) != 2 * D_total) {
            cache.cached_plane_base = pbase;
            cache.lit_ptrs.resize(static_cast<size_t>(2 * D_total));
            const int8_t* lbase = loc_plane.data();
            for (int lit = 0; lit < 2 * D_total; ++lit) {
                int32_t off = lit_off[lit];
                cache.lit_ptrs[lit] = (off >= 0) ? (pbase + off) : (lbase + (-off - 1));
            }
        }

        cache.clause_fired.assign(K, 0);
        cache.clause_dropped.assign(K, 0);
        if (cache.clause_quad.size() != static_cast<size_t>(K) * Q_BINS) {
            cache.clause_quad.resize(static_cast<size_t>(K) * Q_BINS);
        }
        if (static_cast<int>(cache.best_g.size()) != K) cache.best_g.resize(K);
        cache.active_clauses.clear();

        const bool do_drop = is_train && (drop_num > 0 && drop_den > 1);
        FastRNG local_rng(sample_seed ? sample_seed : 1ULL);
        const int8_t* const* lptrs = cache.lit_ptrs.data();
        const uint16_t* qm_ptr = grid_quad_mask.data();
        uint32_t fmasks[8];

        for (int k = 0; k < K; ++k) {
            if (do_drop && drop_clause_skip(sample_seed, k, drop_num, drop_den)) {
                cache.clause_dropped[k] = 1;
                continue;
            }
            uint8_t* qout = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
            int fg = -1;
            int cnt = bank.eval_clause_avx2_plane(k, n_blk, lptrs, valid_masks, qm_ptr, n_pos, first_valid_g,
                                                  grade_cap, quad_cap, global_cap, qout,
                                                  is_train ? fmasks : nullptr, &fg);
            if (cnt > 0) {
                cache.clause_fired[k] = 1;
                cache.active_clauses.push_back(k);
                if (is_train && cnt > 1) {
                    int pick = static_cast<int>(local_rng.bounded(static_cast<uint32_t>(cnt)));
                    int chosen = fg;
                    for (int b = 0; b < n_blk; ++b) {
                        uint32_t m = fmasks[b];
                        int pc = popcnt32(m);
                        if (pick < pc) {
                            while (pick-- > 0) m &= m - 1U;
                            chosen = b * 32 + ctz32(m);
                            break;
                        }
                        pick -= pc;
                    }
                    cache.best_g[k] = static_cast<int16_t>(chosen);
                } else {
                    cache.best_g[k] = static_cast<int16_t>(fg >= 0 ? fg : first_valid_g);
                }
            }
        }
        return score_from_active(cache, use_swa);
    }

    void update_tm_weights_shard(int y, bool is_pos, const ForwardCache& cache,
                                 uint32_t prob_num, uint32_t prob_den,
                                 int w_max_lim, FastRNG& rng, int shard_id = 0, int n_shards = 1) {
        if (prob_num == 0) return;
        if (w_max_lim > cur_w_max) cur_w_max = w_max_lim;
        const bool always_fire = (prob_num >= prob_den);
        const uint32_t p_thresh = always_fire ? 0xFFFFFFFFU
                                : static_cast<uint32_t>((static_cast<uint64_t>(prob_num) << 32) / prob_den);
        if (shard_id == 0 && (always_fire || rng.next_u32() < p_thresh)) {
            bias[y] = std::clamp(bias[y] + (is_pos ? 1 : -1), -T_margin * 4, T_margin * 4);
        }
        const int k0 = (n_shards <= 1) ? 0 : (K * shard_id) / n_shards;
        const int k1 = (n_shards <= 1) ? K : (K * (shard_id + 1)) / n_shards;
        const int delta = is_pos ? 1 : -1;
        for (int k : cache.active_clauses) {
            if (k < k0 || k >= k1) continue;
            if (!always_fire && rng.next_u32() >= p_thresh) continue;
            const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
            int16_t* wb = W.data() + static_cast<size_t>(k) * Q_BINS * C_PAD;
            for (int q = 0; q < Q_BINS; ++q) {
                if (qv[q] == 0) continue;
                int16_t& w = wb[static_cast<size_t>(q) * C_PAD + y];
                w = static_cast<int16_t>(std::clamp(static_cast<int>(w) + delta, -w_max_lim, w_max_lim));
            }
        }
    }

    void update_tm_weights(int y, bool is_pos, const ForwardCache& cache,
                           uint32_t prob_num, uint32_t prob_den,
                           int w_max_lim, FastRNG& rng) {
        update_tm_weights_shard(y, is_pos, cache, prob_num, prob_den, w_max_lim, rng, 0, 1);
    }

    void decay_weights(int div) {
        if (div <= 1) return;
        for (int16_t& w : W) {
            if (w > 0) w = static_cast<int16_t>(w - std::max(1, w / div));
            else if (w < 0) w = static_cast<int16_t>(w + std::max(1, (-w) / div));
        }
    }

    void backward_batch_shard(const int* true_labels, const ForwardCache* const* caches, int B, FastRNG& rng,
                              const int* const* comb_scores_arr = nullptr, int T_comb = 0, int comb_pct = 0,
                              std::vector<int8_t>* tmp_p_buf = nullptr,
                              int shard_id = 0, int n_shards = 1, const int* forced_neg_arr = nullptr) {
        const int T = T_margin;
        const int denom = 2 * T;
        const bool use_comb = (comb_scores_arr != nullptr && T_comb > 0 && comb_pct > 0);
        std::vector<int8_t> local_tmp;
        std::vector<int8_t>& tmp_p = tmp_p_buf ? *tmp_p_buf : local_tmp;
        const int k0 = (n_shards <= 1) ? 0 : (K * shard_id) / n_shards;
        const int k1 = (n_shards <= 1) ? K : (K * (shard_id + 1)) / n_shards;
        const int budget2 = (bank.max_included > 0) ? (bank.max_included + 2) : 0;

        struct ClassEvent { int b; bool is_pos; bool always_fire; uint32_t p_thresh; };
        std::vector<std::vector<ClassEvent>> cls_events(num_classes);

        auto register_class = [&](int b, int y, bool is_pos) {
            const ForwardCache& cache = *caches[b];
            uint32_t prob_num = 0, prob_den = static_cast<uint32_t>(denom);
            if (!use_comb) {
                int s = std::clamp(cache.class_scores[y], -T, T);
                prob_num = static_cast<uint32_t>(is_pos ? (T - s) : (T + s));
            } else {
                int sh = std::clamp(cache.class_scores[y], -T, T);
                int sc = std::clamp(comb_scores_arr[b][y], -T_comb, T_comb);
                int64_t ph = (static_cast<int64_t>(is_pos ? (T - sh) : (T + sh)) * 1024LL) / (2LL * T);
                int64_t pc = (static_cast<int64_t>(is_pos ? (T_comb - sc) : (T_comb + sc)) * 1024LL) / (2LL * T_comb);
                int64_t pe = (pc * comb_pct + ph * (100 - comb_pct) + 50) / 100;
                prob_num = static_cast<uint32_t>(std::clamp<int64_t>(pe, 0, 1024));
                prob_den = 1024U;
            }
            if (prob_num == 0) return;

            if (shard_id == 0 && rng.bernoulli(prob_num, prob_den)) {
                bias[y] = std::clamp(bias[y] + (is_pos ? 1 : -1), -T * 2, T * 2);
            }

            const bool always_fire = (prob_num >= prob_den);
            const uint32_t p_thresh = always_fire ? 0xFFFFFFFFU
                                    : static_cast<uint32_t>((static_cast<uint64_t>(prob_num) << 32) / prob_den);
            auto it_begin = (k0 == 0) ? cache.active_clauses.begin()
                                      : std::lower_bound(cache.active_clauses.begin(), cache.active_clauses.end(), k0);
            for (auto it = it_begin; it != cache.active_clauses.end(); ++it) {
                int k = *it;
                if (k >= k1) break;
                if (always_fire || rng.next_u32() < p_thresh) {
                    const uint8_t* qv = cache.clause_quad.data() + static_cast<size_t>(k) * Q_BINS;
                    int16_t* wb = W.data() + static_cast<size_t>(k) * Q_BINS * C_PAD;
                    for (int q = 0; q < Q_BINS; ++q) {
                        int a = qv[q];
                        if (a == 0) continue;
                        int step = (a >= 3) ? 2 : 1;
                        int16_t& w = wb[static_cast<size_t>(q) * C_PAD + y];
                        w = static_cast<int16_t>(std::clamp(static_cast<int>(w) + (is_pos ? step : -step), -W_max, W_max));
                    }
                }
            }
            cls_events[y].push_back({b, is_pos, always_fire, p_thresh});
        };

        for (int b = 0; b < B; ++b) {
            const int tl = true_labels[b];
            register_class(b, tl, true);

            const int* rank_scores = use_comb ? comb_scores_arr[b] : caches[b]->class_scores.data();
            int hardest_wrong = (tl + 1) % num_classes;
            int second_wrong  = (tl + 2) % num_classes;
            int hardest_s = -2000000000, second_s = -2000000000;
            for (int y = 0; y < num_classes; ++y) {
                if (y == tl) continue;
                int sc = rank_scores[y];
                if (sc > hardest_s) {
                    second_s = hardest_s; second_wrong = hardest_wrong;
                    hardest_s = sc; hardest_wrong = y;
                } else if (sc > second_s) {
                    second_s = sc; second_wrong = y;
                }
            }
            int neg_y = (forced_neg_arr && forced_neg_arr[b] >= 0) ? forced_neg_arr[b] : hardest_wrong;
            if ((!forced_neg_arr || forced_neg_arr[b] < 0) && static_cast<int>(rng.bounded(100)) >= neg_hard_pct) {
                int r = static_cast<int>(rng.bounded(static_cast<uint32_t>(num_classes - 1)));
                neg_y = (r >= tl) ? (r + 1) : r;
            }
            register_class(b, neg_y, false);
            if (num_classes >= 50 && second_wrong != neg_y) {
                register_class(b, second_wrong, false);
            }
        }

        const int8_t* fdy = feat_dy.data();
        const int8_t* fdx = feat_dx.data();
        const int16_t* fch = feat_ch.data();

        for (int k = k0; k < k1; ++k) {
            const auto& evs = cls_events[owner_class[k]];
            if (evs.empty()) continue;
            const int8_t pol = owner_pol[k];
            for (const auto& ev : evs) {
                const ForwardCache& cache = *caches[ev.b];
                if (cache.clause_dropped[k]) continue;
                if (!ev.always_fire && rng.next_u32() >= ev.p_thresh) continue;
                uint8_t fired = cache.clause_fired[k];
                bool do_t1 = (ev.is_pos && pol > 0) || (!ev.is_pos && pol < 0);
                if (do_t1 && !fired) {
                    bank.feedback_type1_avx2(k, 0, nullptr, rng);
                } else if (fired) {
                    if (!do_t1 && budget2 > 0 && bank.inc_count[k] >= budget2) continue;
                    int g = cache.best_g[k];
                    int oy = grid_oy[g], ox = grid_ox[g];
                    const TernaryMap& imap = *cache.in_map_ptr;
                    if (do_t1 && bank.max_included > 0 && bank.inc_count[k] >= bank.max_included) {
                        int cy = sy + oy * stride, cx = sx + ox * stride;
                        int8_t loc[6];
                        compute_loc_tags(oy, ox, oH, oW, loc);
                        const int mH = imap.H, mW = imap.W;
                        const int C_half = C_in / 2;
                        const int H_dim = K_patch * K_patch * C_half;
                        if (K_patch <= 5 && C_half > 0) {
                            const int half_k = K_patch / 2;
                            const int8_t* pix_ptrs[25];
                            int pi = 0;
                            for (int dy = -half_k; dy <= half_k; ++dy) {
                                int py = cy + dy * dilation;
                                for (int dx = -half_k; dx <= half_k; ++dx) {
                                    int px = cx + dx * dilation;
                                    pix_ptrs[pi++] = (py >= 0 && py < mH && px >= 0 && px < mW)
                                                   ? imap.pixel_ptr(py, px) : nullptr;
                                }
                            }
                            auto get_z = [&](int gf) -> int8_t {
                                if (gf < H_dim) {
                                    int pix = gf / C_half;
                                    const int8_t* pp = pix_ptrs[pix];
                                    return pp ? pp[gf - pix * C_half] : int8_t{0};
                                }
                                if (gf < H_dim + 6) return loc[gf - H_dim];
                                int loc_f = gf - H_dim - 6;
                                int pix = loc_f / C_half;
                                const int8_t* pp = pix_ptrs[pix];
                                return pp ? pp[C_half + (loc_f - pix * C_half)] : int8_t{0};
                            };
                            bank.feedback_type1_sparse_fn(k, get_z, rng);
                        } else {
                            const int8_t* mdata = imap.data.data();
                            const int mC = imap.C;
                            auto get_z = [&](int gf) -> int8_t {
                                int16_t c = fch[gf];
                                if (c < 0) return loc[-c - 1];
                                int py = cy + fdy[gf], px = cx + fdx[gf];
                                return (py >= 0 && py < mH && px >= 0 && px < mW)
                                     ? mdata[(static_cast<size_t>(py) * mW + px) * mC + c] : int8_t{0};
                            };
                            bank.feedback_type1_sparse_fn(k, get_z, rng);
                        }
                        continue;
                    }
                    if (static_cast<int>(tmp_p.size()) != D_total) tmp_p.resize(D_total);
                    extract_halfmajor_patch_i8(imap, K_patch, dilation,
                                               sy + oy * stride, sx + ox * stride,
                                               oy, ox, oH, oW, tmp_p.data());
                    if (do_t1) bank.feedback_type1_avx2(k, 1, tmp_p.data(), rng);
                    else bank.feedback_type2_avx2(k, tmp_p.data(), rng);
                }
            }
        }
    }

    size_t compact_inference_bytes() const {
        return bank.compact_literal_bytes() + static_cast<size_t>(K) * Q_BINS * num_classes;
    }

    void save_bin(std::ostream& os) const {
        bank.save_bin(os);
        os.write(reinterpret_cast<const char*>(W.data()), W.size() * sizeof(int16_t));
        os.write(reinterpret_cast<const char*>(bias.data()), bias.size() * sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(W_acc.data()), W_acc.size() * sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(bias_acc.data()), bias_acc.size() * sizeof(int64_t));
        int swa_tag = (swa_equal_mode && swa_count > 0) ? -swa_count : swa_count;
        os.write(reinterpret_cast<const char*>(&swa_tag), sizeof(int));
    }

    void load_bin(std::istream& is) {
        bank.load_bin(is);
        is.read(reinterpret_cast<char*>(W.data()), W.size() * sizeof(int16_t));
        is.read(reinterpret_cast<char*>(bias.data()), bias.size() * sizeof(int32_t));
        is.read(reinterpret_cast<char*>(W_acc.data()), W_acc.size() * sizeof(int32_t));
        is.read(reinterpret_cast<char*>(bias_acc.data()), bias_acc.size() * sizeof(int64_t));
        int swa_tag = 0;
        is.read(reinterpret_cast<char*>(&swa_tag), sizeof(int));
        swa_equal_mode = (swa_tag < 0);
        swa_count = swa_equal_mode ? -swa_tag : swa_tag;
        int mx = W_max;
        for (int16_t v : W) { int av = v < 0 ? -v : v; if (av > mx) mx = av; }
        cur_w_max = mx;
        W_swa.clear();
        bias_swa.clear();
    }
};

struct PyramidHead {
    int num_classes = 10;
    int C_PAD = 16;
    int K = 0;
    int H_grid = 0, W_grid = 0;
    int D = 0;
    int T_margin = 3000;
    int W_max = 128;
    int grade_cap = 16;
    uint32_t drop_num = 1;
    uint32_t drop_den = 4;
    int neg_hard_pct = 75;

    ClauseBank bank;
    std::vector<int16_t> W;
    std::vector<int16_t> W_swa;
    std::vector<int32_t> bias;
    std::vector<int32_t> bias_swa;
    std::vector<int32_t> W_acc;
    std::vector<int64_t> bias_acc;
    int swa_count = 0;
    bool swa_equal_mode = false;

    std::vector<int> owner_class;
    std::vector<int8_t> owner_pol;
    std::vector<std::vector<int>> class_clauses;

    void init(int n_cls, int num_clauses, int h_grid, int w_grid, int c_in, FastRNG& rng,
              int t_margin = 3000, int w_max = 128,
              uint32_t s_den = 128, int max_inc = 140,
              int abs_num = 1, int abs_den = 4, int gr_cap = 16,
              uint32_t d_num = 1, uint32_t d_den = 4, int nh_pct = 75,
              bool use_subspace_routing = true) {
        num_classes = n_cls;
        C_PAD = (n_cls + 15) & ~15;
        K = num_clauses;
        H_grid = h_grid; W_grid = w_grid;
        const int slots = h_grid * w_grid + 21;
        const int H_dim = slots * (c_in / 2);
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
        if (swa_equal_mode) {
            for (size_t i = 0; i < W.size(); ++i) W_acc[i] += static_cast<int32_t>(W[i]);
            for (int y = 0; y < num_classes; ++y) bias_acc[y] += static_cast<int64_t>(bias[y]);
        } else if (swa_count == 0) {
            for (size_t i = 0; i < W.size(); ++i) W_acc[i] = static_cast<int32_t>(W[i]) << 4;
            for (int y = 0; y < num_classes; ++y) bias_acc[y] = static_cast<int64_t>(bias[y]) << 4;
        } else {
            for (size_t i = 0; i < W.size(); ++i) {
                W_acc[i] += (((static_cast<int32_t>(W[i]) << 4) - W_acc[i]) >> 3);
            }
            for (int y = 0; y < num_classes; ++y) {
                bias_acc[y] += (((static_cast<int64_t>(bias[y]) << 4) - bias_acc[y]) >> 3);
            }
        }
        ++swa_count;
    }

    void prepare_swa_weights() {
        if (swa_count <= 0) return;
        W_swa.resize(W.size());
        bias_swa.resize(num_classes);
        if (swa_equal_mode) {
            const int cnt = swa_count;
            for (size_t i = 0; i < W.size(); ++i) W_swa[i] = static_cast<int16_t>(W_acc[i] / cnt);
            for (int y = 0; y < num_classes; ++y) bias_swa[y] = static_cast<int32_t>(bias_acc[y] / cnt);
        } else {
            for (size_t i = 0; i < W.size(); ++i) W_swa[i] = static_cast<int16_t>((W_acc[i] + 8) >> 4);
            for (int y = 0; y < num_classes; ++y) bias_swa[y] = static_cast<int32_t>((bias_acc[y] + 8) >> 4);
        }
    }

    void reset_swa(bool equal_weight = false) {
        std::fill(W_acc.begin(), W_acc.end(), 0);
        std::fill(bias_acc.begin(), bias_acc.end(), 0);
        W_swa.clear();
        bias_swa.clear();
        swa_count = 0;
        swa_equal_mode = equal_weight;
    }

    struct ForwardCache {
        std::vector<int8_t> pyr_vec;
        std::vector<int8_t> lit_lut;
        std::vector<uint8_t> act;
        std::vector<uint8_t> dropped;
        std::vector<int> active_clauses;
        std::vector<int> class_scores;
    };

    static void build_pyramid_halfmajor(const TernaryMap& m, std::vector<int8_t>& out) {
        const int C = m.C, Ch = C / 2;
        const int g_slots = m.H * m.W;
        const int tot_slots = g_slots + 21;
        const int H_dim = tot_slots * Ch;
        out.assign(2 * H_dim, 0);

        for (int y = 0; y < m.H; ++y) {
            for (int x = 0; x < m.W; ++x) {
                int slot = y * m.W + x;
                const int8_t* p = m.pixel_ptr(y, x);
                std::copy(p, p + Ch, out.data() + slot * Ch);
                std::copy(p + Ch, p + 2 * Ch, out.data() + H_dim + slot * Ch);
            }
        }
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
        emit_grid(4, 4, g_slots + 0);
        emit_grid(2, 2, g_slots + 16);
        emit_grid(1, 1, g_slots + 20);
    }

    int forward(const TernaryMap& in_map, ForwardCache& cache, uint64_t sample_seed = 0, bool use_swa = false) const {
        build_pyramid_halfmajor(in_map, cache.pyr_vec);
        const int n_feat = static_cast<int>(cache.pyr_vec.size());
        if (static_cast<int>(cache.lit_lut.size()) != 2 * n_feat) cache.lit_lut.resize(static_cast<size_t>(2 * n_feat));
        int8_t* lut = cache.lit_lut.data();
        const int8_t* pv = cache.pyr_vec.data();
        for (int f = 0; f < n_feat; ++f) {
            int8_t v = pv[f];
            lut[f << 1]       = (v > 0) ? int8_t{1} : ((v < 0) ? int8_t{-2} : int8_t{0});
            lut[(f << 1) | 1] = (v < 0) ? int8_t{1} : ((v > 0) ? int8_t{-2} : int8_t{0});
        }
        cache.act.assign(K, 0);
        cache.dropped.assign(K, 0);
        cache.active_clauses.clear();
        const bool do_drop = (sample_seed != 0 && drop_num > 0 && drop_den > 1);
        for (int k = 0; k < K; ++k) {
            if (do_drop && drop_clause_skip(sample_seed, k, drop_num, drop_den)) {
                cache.dropped[k] = 1;
                continue;
            }
            uint8_t g = bank.eval_clause_lut_graded(k, lut, grade_cap);
            cache.act[k] = g;
            if (g) cache.active_clauses.push_back(k);
        }

        const bool swa_on = use_swa && (swa_count > 0);
        const bool use_swa_snap = swa_on && (W_swa.size() == W.size());
        cache.class_scores.assign(C_PAD, 0);
        for (int y = 0; y < num_classes; ++y) {
            cache.class_scores[y] = use_swa_snap ? bias_swa[y]
                                  : (swa_on ? (swa_equal_mode ? static_cast<int>(bias_acc[y] / swa_count) : static_cast<int>((bias_acc[y] + 8) >> 4))
                                            : bias[y]);
        }
        if (!swa_on || use_swa_snap) {
            const int16_t* w_base = use_swa_snap ? W_swa.data() : W.data();
            int* sc_ptr = cache.class_scores.data();
            for (int k : cache.active_clauses) {
                int a = cache.act[k];
                const int16_t* wr = w_base + static_cast<size_t>(k) * C_PAD;
                const __m256i va = _mm256_set1_epi32(a);
                for (int y = 0; y < C_PAD; y += 16) {
                    __m128i wlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + y));
                    __m128i whi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + y + 8));
                    __m256i s0 = _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc_ptr + y)),
                                                  _mm256_mullo_epi32(_mm256_cvtepi16_epi32(wlo), va));
                    __m256i s1 = _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc_ptr + y + 8)),
                                                  _mm256_mullo_epi32(_mm256_cvtepi16_epi32(whi), va));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sc_ptr + y), s0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sc_ptr + y + 8), s1);
                }
            }
        } else {
            for (int k : cache.active_clauses) {
                int a = cache.act[k];
                const int32_t* wr = W_acc.data() + static_cast<size_t>(k) * C_PAD;
                for (int y = 0; y < num_classes; ++y) {
                    int wv = swa_equal_mode ? (wr[y] / swa_count) : static_cast<int>((wr[y] + 8) >> 4);
                    cache.class_scores[y] += a * wv;
                }
            }
        }
        int best_y = 0;
        for (int y = 1; y < num_classes; ++y) if (cache.class_scores[y] > cache.class_scores[best_y]) best_y = y;
        return best_y;
    }

    void update_tm_weights(int y, bool is_pos, const ForwardCache& cache,
                           uint32_t prob_num, uint32_t prob_den,
                           int w_max_lim, FastRNG& rng) {
        if (prob_num == 0) return;
        const bool always_fire = (prob_num >= prob_den);
        const uint32_t p_thresh = always_fire ? 0xFFFFFFFFU
                                : static_cast<uint32_t>((static_cast<uint64_t>(prob_num) << 32) / prob_den);
        if (always_fire || rng.next_u32() < p_thresh) {
            bias[y] = std::clamp(bias[y] + (is_pos ? 1 : -1), -T_margin * 4, T_margin * 4);
        }
        const int delta = is_pos ? 1 : -1;
        for (int k : cache.active_clauses) {
            if (!always_fire && rng.next_u32() >= p_thresh) continue;
            int16_t& w = W[static_cast<size_t>(k) * C_PAD + y];
            w = static_cast<int16_t>(std::clamp(static_cast<int>(w) + delta, -w_max_lim, w_max_lim));
        }
    }

    void decay_weights(int div) {
        if (div <= 1) return;
        for (int16_t& w : W) {
            if (w > 0) w = static_cast<int16_t>(w - std::max(1, w / div));
            else if (w < 0) w = static_cast<int16_t>(w + std::max(1, (-w) / div));
        }
    }

    void backward_and_update(int true_label, const ForwardCache& cache, FastRNG& rng,
                             const int* comb_scores = nullptr, int T_comb = 0, int comb_pct = 0) {
        const int T = T_margin, denom = 2 * T;
        const bool use_comb = (comb_scores != nullptr && T_comb > 0 && comb_pct > 0);
        auto update_class = [&](int y, bool is_pos) {
            uint32_t prob_num = 0, prob_den = static_cast<uint32_t>(denom);
            if (!use_comb) {
                int s = std::clamp(cache.class_scores[y], -T, T);
                prob_num = static_cast<uint32_t>(is_pos ? (T - s) : (T + s));
            } else {
                int sh = std::clamp(cache.class_scores[y], -T, T);
                int sc = std::clamp(comb_scores[y], -T_comb, T_comb);
                int64_t ph = (static_cast<int64_t>(is_pos ? (T - sh) : (T + sh)) * 1024LL) / (2LL * T);
                int64_t pc = (static_cast<int64_t>(is_pos ? (T_comb - sc) : (T_comb + sc)) * 1024LL) / (2LL * T_comb);
                int64_t pe = (pc * comb_pct + ph * (100 - comb_pct) + 50) / 100;
                prob_num = static_cast<uint32_t>(std::clamp<int64_t>(pe, 0, 1024));
                prob_den = 1024U;
            }
            if (prob_num == 0) return;
            if (rng.bernoulli(prob_num, prob_den)) {
                bias[y] = std::clamp(bias[y] + (is_pos ? 1 : -1), -T * 2, T * 2);
            }
            for (int k : cache.active_clauses) {
                if (rng.bernoulli(prob_num, prob_den)) {
                    int step = (cache.act[k] >= 3) ? 2 : 1;
                    int16_t& w = W[static_cast<size_t>(k) * C_PAD + y];
                    w = static_cast<int16_t>(std::clamp(static_cast<int>(w) + (is_pos ? step : -step), -W_max, W_max));
                }
            }
            for (int k : class_clauses[y]) {
                if (cache.dropped[k]) continue;
                if (!rng.bernoulli(prob_num, prob_den)) continue;
                int8_t pol = owner_pol[k];
                uint8_t fired = cache.act[k] > 0 ? 1 : 0;
                bool do_t1 = (is_pos && pol > 0) || (!is_pos && pol < 0);
                if (do_t1) bank.feedback_type1_avx2(k, fired, cache.pyr_vec.data(), rng);
                else if (fired) bank.feedback_type2_avx2(k, cache.pyr_vec.data(), rng);
            }
        };
        update_class(true_label, true);
        const int* rank_scores = use_comb ? comb_scores : cache.class_scores.data();
        int hardest_wrong = (true_label + 1) % num_classes;
        int second_wrong  = (true_label + 2) % num_classes;
        int hardest_s = -2000000000, second_s = -2000000000;
        for (int y = 0; y < num_classes; ++y) {
            if (y == true_label) continue;
            int sc = rank_scores[y];
            if (sc > hardest_s) {
                second_s = hardest_s; second_wrong = hardest_wrong;
                hardest_s = sc; hardest_wrong = y;
            } else if (sc > second_s) {
                second_s = sc; second_wrong = y;
            }
        }
        int neg_y = hardest_wrong;
        if (static_cast<int>(rng.bounded(100)) >= neg_hard_pct) {
            int r = static_cast<int>(rng.bounded(static_cast<uint32_t>(num_classes - 1)));
            neg_y = (r >= true_label) ? (r + 1) : r;
        }
        update_class(neg_y, false);
        if (num_classes >= 50 && second_wrong != neg_y) {
            update_class(second_wrong, false);
        }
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
        int swa_tag = (swa_equal_mode && swa_count > 0) ? -swa_count : swa_count;
        os.write(reinterpret_cast<const char*>(&swa_tag), sizeof(int));
    }

    void load_bin(std::istream& is) {
        bank.load_bin(is);
        is.read(reinterpret_cast<char*>(W.data()), W.size() * sizeof(int16_t));
        is.read(reinterpret_cast<char*>(bias.data()), bias.size() * sizeof(int32_t));
        is.read(reinterpret_cast<char*>(W_acc.data()), W_acc.size() * sizeof(int32_t));
        is.read(reinterpret_cast<char*>(bias_acc.data()), bias_acc.size() * sizeof(int64_t));
        int swa_tag = 0;
        is.read(reinterpret_cast<char*>(&swa_tag), sizeof(int));
        swa_equal_mode = (swa_tag < 0);
        swa_count = swa_equal_mode ? -swa_tag : swa_tag;
        W_swa.clear();
        bias_swa.clear();
    }
};

}
