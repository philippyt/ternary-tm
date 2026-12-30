#pragma once
#include <algorithm>
#include <cstdint>
#include <immintrin.h>
#include <vector>
#include "ttm/rng.hpp"

namespace ttm {

static inline int8_t ternarize(int v, int eps) {
    if (v > eps) return 1;
    if (v < -eps) return -1;
    return 0;
}

static inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

struct Image {
    int H = 0;
    int W = 0;
    int C = 0;
    int label = 0;
    std::vector<uint8_t> px;

    inline uint8_t at(int c, int y, int x) const {
        return px[static_cast<size_t>(c) * H * W + y * W + x];
    }
    inline uint8_t& at(int c, int y, int x) {
        return px[static_cast<size_t>(c) * H * W + y * W + x];
    }
};

struct TernaryMap {
    int H = 0;
    int W = 0;
    int C = 0;
    std::vector<int8_t> data;

    void resize(int h, int w, int c) {
        H = h;
        W = w;
        C = c;
        data.assign(static_cast<size_t>(h) * w * c, 0);
    }

    inline int8_t* pixel_ptr(int y, int x) {
        return data.data() + (static_cast<size_t>(y) * W + x) * C;
    }
    inline const int8_t* pixel_ptr(int y, int x) const {
        return data.data() + (static_cast<size_t>(y) * W + x) * C;
    }
};

inline void ternary_pool_2x2(const TernaryMap& in, TernaryMap& out, int thresh = 1) {
    const int oH = std::max(1, in.H / 2);
    const int oW = std::max(1, in.W / 2);
    const int C = in.C;
    out.resize(oH, oW, C);
    const __m256i v_pos_th = _mm256_set1_epi8(static_cast<char>(thresh - 1));
    const __m256i v_neg_th = _mm256_set1_epi8(static_cast<char>(1 - thresh));
    const __m256i v_one    = _mm256_set1_epi8(1);
    for (int y = 0; y < oH; ++y) {
        int y0 = y * 2;
        int y1 = std::min(in.H - 1, y0 + 1);
        for (int x = 0; x < oW; ++x) {
            int x0 = x * 2;
            int x1 = std::min(in.W - 1, x0 + 1);
            const int8_t* p00 = in.pixel_ptr(y0, x0);
            const int8_t* p01 = in.pixel_ptr(y0, x1);
            const int8_t* p10 = in.pixel_ptr(y1, x0);
            const int8_t* p11 = in.pixel_ptr(y1, x1);
            int8_t* dst = out.pixel_ptr(y, x);
            int c = 0;
            for (; c + 32 <= C; c += 32) {
                __m256i s = _mm256_add_epi8(
                    _mm256_add_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p00 + c)),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p01 + c))),
                    _mm256_add_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p10 + c)),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p11 + c))));
                __m256i gt = _mm256_and_si256(_mm256_cmpgt_epi8(s, v_pos_th), v_one);
                __m256i lt = _mm256_and_si256(_mm256_cmpgt_epi8(v_neg_th, s), v_one);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), _mm256_sub_epi8(gt, lt));
            }
            for (; c < C; ++c) {
                int s = static_cast<int>(p00[c]) + p01[c] + p10[c] + p11[c];
                dst[c] = (s >= thresh) ? 1 : ((s <= -thresh) ? -1 : 0);
            }
        }
    }
}

inline void pool_2x2_nonsat(const TernaryMap& in, TernaryMap& out) {
    const int oH = std::max(1, in.H / 2);
    const int oW = std::max(1, in.W / 2);
    const int C = in.C;
    out.resize(oH, oW, C);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_one  = _mm256_set1_epi8(1);
    const __m256i v_two  = _mm256_set1_epi8(2);
    for (int y = 0; y < oH; ++y) {
        int y0 = y * 2;
        int y1 = std::min(in.H - 1, y0 + 1);
        for (int x = 0; x < oW; ++x) {
            int x0 = x * 2;
            int x1 = std::min(in.W - 1, x0 + 1);
            const int8_t* p00 = in.pixel_ptr(y0, x0);
            const int8_t* p01 = in.pixel_ptr(y0, x1);
            const int8_t* p10 = in.pixel_ptr(y1, x0);
            const int8_t* p11 = in.pixel_ptr(y1, x1);
            int8_t* dst = out.pixel_ptr(y, x);
            int c = 0;
            for (; c + 32 <= C; c += 32) {
                __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p00 + c));
                __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p01 + c));
                __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p10 + c));
                __m256i e = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p11 + c));
                __m256i cp = _mm256_add_epi8(
                    _mm256_add_epi8(_mm256_and_si256(_mm256_cmpgt_epi8(a, v_zero), v_one),
                                    _mm256_and_si256(_mm256_cmpgt_epi8(b, v_zero), v_one)),
                    _mm256_add_epi8(_mm256_and_si256(_mm256_cmpgt_epi8(d, v_zero), v_one),
                                    _mm256_and_si256(_mm256_cmpgt_epi8(e, v_zero), v_one)));
                __m256i cu = _mm256_add_epi8(
                    _mm256_add_epi8(_mm256_and_si256(_mm256_cmpeq_epi8(a, v_zero), v_one),
                                    _mm256_and_si256(_mm256_cmpeq_epi8(b, v_zero), v_one)),
                    _mm256_add_epi8(_mm256_and_si256(_mm256_cmpeq_epi8(d, v_zero), v_one),
                                    _mm256_and_si256(_mm256_cmpeq_epi8(e, v_zero), v_one)));
                __m256i is_pos = _mm256_and_si256(_mm256_cmpgt_epi8(cp, v_one), v_one);
                __m256i is_neg = _mm256_and_si256(
                    _mm256_and_si256(_mm256_cmpeq_epi8(cp, v_zero), _mm256_cmpgt_epi8(v_two, cu)), v_one);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), _mm256_sub_epi8(is_pos, is_neg));
            }
            for (; c < C; ++c) {
                int8_t v[4] = {p00[c], p01[c], p10[c], p11[c]};
                int cp = 0, cu = 0;
                for (int i = 0; i < 4; ++i) {
                    if (v[i] > 0) ++cp;
                    else if (v[i] == 0) ++cu;
                }
                dst[c] = (cp >= 2) ? int8_t{1} : ((cp == 1 || cu >= 2) ? int8_t{0} : int8_t{-1});
            }
        }
    }
}

inline void apply_kleene_cutout(TernaryMap& map, FastRNG& rng, int box_size) {
    if (box_size <= 0 || box_size >= map.H || box_size >= map.W) return;
    int y0 = static_cast<int>(rng.bounded(static_cast<uint32_t>(map.H - box_size + 1)));
    int x0 = static_cast<int>(rng.bounded(static_cast<uint32_t>(map.W - box_size + 1)));
    for (int y = y0; y < y0 + box_size; ++y) {
        for (int x = x0; x < x0 + box_size; ++x) {
            int8_t* p = map.pixel_ptr(y, x);
            std::fill(p, p + map.C, int8_t{0});
        }
    }
}

inline Image flip_horizontal(const Image& src) {
    Image out = src;
    const int H = src.H, W = src.W, C = src.C;
    for (int c = 0; c < C; ++c) {
        const size_t co = static_cast<size_t>(c) * H * W;
        for (int y = 0; y < H; ++y) {
            const size_t ro = co + static_cast<size_t>(y) * W;
            for (int x = 0; x < W; ++x) {
                out.px[ro + x] = src.px[ro + (W - 1 - x)];
            }
        }
    }
    return out;
}

inline Image shift_image(const Image& src, int dx, int dy) {
    Image out = src;
    const int H = src.H, W = src.W, C = src.C;
    auto reflect = [](int v, int lim) {
        if (v < 0) v = -v;
        if (v >= lim) v = 2 * lim - 2 - v;
        return clamp_i(v, 0, lim - 1);
    };
    for (int c = 0; c < C; ++c) {
        const size_t co = static_cast<size_t>(c) * H * W;
        for (int y = 0; y < H; ++y) {
            int sy = reflect(y - dy, H);
            for (int x = 0; x < W; ++x) {
                int sx = reflect(x - dx, W);
                out.px[co + y * W + x] = src.px[co + sy * W + sx];
            }
        }
    }
    return out;
}

inline Image affine_image_int(const Image& src, int deg, int scale_q10, int shear_q10, int dx, int dy, bool zero_border) {
    static constexpr int cos_q10[16] = {
        1024, 1024, 1023, 1023, 1022, 1020, 1018, 1016,
        1014, 1011, 1008, 1005, 1002,  998,  994,  989
    };
    static constexpr int sin_q10[16] = {
           0,   18,   36,   54,   71,   89,  107,  125,
         143,  160,  178,  195,  213,  230,  248,  265
    };
    int ad = deg < 0 ? -deg : deg;
    if (ad > 15) ad = 15;
    int cs = cos_q10[ad];
    int sn = (deg < 0) ? -sin_q10[ad] : sin_q10[ad];

    int inv_s = (1024 * 1024) / std::max(512, scale_q10);
    int a00 = (cs * inv_s) >> 10;
    int a01 = ((sn + ((cs * shear_q10) >> 10)) * inv_s) >> 10;
    int a10 = (-sn * inv_s) >> 10;
    int a11 = (cs * inv_s) >> 10;

    Image out = src;
    const int H = src.H, W = src.W, C = src.C;
    const int cy2 = (H - 1) * 512;
    const int cx2 = (W - 1) * 512;

    for (int y = 0; y < H; ++y) {
        int dy_c = (y << 10) - cy2 - (dy << 10);
        for (int x = 0; x < W; ++x) {
            int dx_c = (x << 10) - cx2 - (dx << 10);
            int sx_q = ((a00 * dx_c + a01 * dy_c) >> 10) + cx2;
            int sy_q = ((a10 * dx_c + a11 * dy_c) >> 10) + cy2;

            int x0 = sx_q >> 10;
            int y0 = sy_q >> 10;
            int fx = sx_q & 1023;
            int fy = sy_q & 1023;

            if (zero_border && (x0 < -1 || x0 >= W || y0 < -1 || y0 >= H)) {
                for (int c = 0; c < C; ++c) out.px[static_cast<size_t>(c) * H * W + y * W + x] = 0;
                continue;
            }
            auto reflect_i = [](int v, int lim) {
                if (v < 0) v = -v;
                if (v >= lim) v = 2 * lim - 2 - v;
                return clamp_i(v, 0, lim - 1);
            };
            int ix0 = zero_border ? clamp_i(x0, 0, W - 1) : reflect_i(x0, W);
            int ix1 = zero_border ? clamp_i(x0 + 1, 0, W - 1) : reflect_i(x0 + 1, W);
            int iy0 = zero_border ? clamp_i(y0, 0, H - 1) : reflect_i(y0, H);
            int iy1 = zero_border ? clamp_i(y0 + 1, 0, H - 1) : reflect_i(y0 + 1, H);
            int wx0 = 1024 - fx, wx1 = fx;
            int wy0 = 1024 - fy, wy1 = fy;

            for (int c = 0; c < C; ++c) {
                const size_t co = static_cast<size_t>(c) * H * W;
                int v00 = (zero_border && (x0 < 0 || y0 < 0 || x0 >= W || y0 >= H)) ? 0 : src.px[co + iy0 * W + ix0];
                int v01 = (zero_border && (x0 + 1 < 0 || y0 < 0 || x0 + 1 >= W || y0 >= H)) ? 0 : src.px[co + iy0 * W + ix1];
                int v10 = (zero_border && (x0 < 0 || y0 + 1 < 0 || x0 >= W || y0 + 1 >= H)) ? 0 : src.px[co + iy1 * W + ix0];
                int v11 = (zero_border && (x0 + 1 < 0 || y0 + 1 < 0 || x0 + 1 >= W || y0 + 1 >= H)) ? 0 : src.px[co + iy1 * W + ix1];
                int top = (v00 * wx0 + v01 * wx1) >> 10;
                int bot = (v10 * wx0 + v11 * wx1) >> 10;
                int val = (top * wy0 + bot * wy1 + 512) >> 10;
                out.px[co + y * W + x] = static_cast<uint8_t>(clamp_i(val, 0, 255));
            }
        }
    }
    return out;
}

inline Image augment_image(const Image& src, FastRNG& rng,
                           bool allow_flip, int max_shift, int max_deg,
                           bool allow_jitter, bool zero_border) {
    Image img = (allow_flip && (rng.next_u32() & 1U)) ? flip_horizontal(src) : src;
    int dx = max_shift > 0 ? static_cast<int>(rng.bounded(static_cast<uint32_t>(2 * max_shift + 1))) - max_shift : 0;
    int dy = max_shift > 0 ? static_cast<int>(rng.bounded(static_cast<uint32_t>(2 * max_shift + 1))) - max_shift : 0;

    if (max_deg > 0) {
        int deg = static_cast<int>(rng.bounded(static_cast<uint32_t>(2 * max_deg + 1))) - max_deg;
        int sc = 1024 + static_cast<int>(rng.bounded(165)) - 82;
        int sh = static_cast<int>(rng.bounded(129)) - 64;
        if (deg != 0 || dx != 0 || dy != 0 || sc != 1024 || sh != 0) {
            img = affine_image_int(img, deg, sc, sh, dx, dy, zero_border);
        }
    } else if (dx != 0 || dy != 0) {
        img = shift_image(img, dx, dy);
    }

    if (allow_jitter && (rng.next_u32() & 1U)) {
        int delta = static_cast<int>(rng.bounded(33)) - 16;
        int gain = 64 + static_cast<int>(rng.bounded(17)) - 8;
        for (uint8_t& p : img.px) {
            int v = (((static_cast<int>(p) - 128) * gain) >> 6) + 128 + delta;
            p = static_cast<uint8_t>(clamp_i(v, 0, 255));
        }
    }
    return img;
}

}
