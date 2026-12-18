#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <immintrin.h>
#include <vector>
#include "utm_tensor.hpp"

namespace utm {

// Pure-integer 2D integral image over arbitrary H x W grid (size (H+1) * (W+1))
struct Integral2D {
    int H = 0, W = 0;
    std::vector<int> ii;

    void build(const int* src, int h, int w) {
        H = h; W = w;
        const int stride = w + 1;
        const size_t need = static_cast<size_t>(h + 1) * stride;
        if (ii.size() != need) ii.resize(need);
        int* dst = ii.data();
        std::fill(dst, dst + stride, 0);
        for (int y = 0; y < h; ++y) {
            int row_acc = 0;
            const int* srow = src + y * w;
            const int* prev = dst + y * stride;
            int* cur = dst + (y + 1) * stride;
            cur[0] = 0;
            for (int x = 0; x < w; ++x) {
                row_acc += srow[x];
                cur[x + 1] = prev[x + 1] + row_acc;
            }
        }
    }

    inline int box_sum(int y0, int x0, int y1, int x1, int& area_out) const {
        if (y0 < 0) y0 = 0;
        if (x0 < 0) x0 = 0;
        if (y1 >= H) y1 = H - 1;
        if (x1 >= W) x1 = W - 1;
        area_out = (y1 - y0 + 1) * (x1 - x0 + 1);
        const int stride = W + 1;
        return ii[(y1 + 1) * stride + (x1 + 1)] - ii[y0 * stride + (x1 + 1)]
             - ii[(y1 + 1) * stride + x0]       + ii[y0 * stride + x0];
    }
};

// AVX2 8-Bin Interleaved 2D Integral Image: builds & queries all 8 orientation bins in 1 YMM register!
struct Integral2D_8 {
    int H = 0, W = 0;
    std::vector<int> ii; // [(H+1) * (W+1) * 8]

    void build(const int* src8, int h, int w) {
        H = h; W = w;
        const int stride = (w + 1) * 8;
        const size_t need = static_cast<size_t>(h + 1) * stride;
        if (ii.size() != need) ii.resize(need);
        int* dst = ii.data();
        std::fill(dst, dst + stride, 0);
        const __m256i vzero = _mm256_setzero_si256();
        for (int y = 0; y < h; ++y) {
            __m256i row_acc = vzero;
            const int* srow = src8 + static_cast<size_t>(y) * w * 8;
            const int* prev = dst + static_cast<size_t>(y) * stride;
            int* cur = dst + static_cast<size_t>(y + 1) * stride;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cur), vzero);
            for (int x = 0; x < w; ++x) {
                row_acc = _mm256_add_epi32(row_acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srow + x * 8)));
                __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + (x + 1) * 8));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(cur + (x + 1) * 8), _mm256_add_epi32(pv, row_acc));
            }
        }
    }

    inline int box_sum8(int y0, int x0, int y1, int x1, int out8[8], int& area_out) const {
        if (y0 < 0) y0 = 0;
        if (x0 < 0) x0 = 0;
        if (y1 >= H) y1 = H - 1;
        if (x1 >= W) x1 = W - 1;
        area_out = (y1 - y0 + 1) * (x1 - x0 + 1);
        const int stride = (W + 1) * 8;
        const int* base = ii.data();
        __m256i br = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + (y1 + 1) * stride + (x1 + 1) * 8));
        __m256i tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + y0 * stride + (x1 + 1) * 8));
        __m256i bl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + (y1 + 1) * stride + x0 * 8));
        __m256i tl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + y0 * stride + x0 * 8));
        __m256i s = _mm256_add_epi32(_mm256_sub_epi32(br, tr), _mm256_sub_epi32(tl, bl));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8), s);
        return out8[0] + out8[1] + out8[2] + out8[3] + out8[4] + out8[5] + out8[6] + out8[7];
    }
};

// Pure-integer 8-bin unsigned orientation (0..180 deg) via exact integer tangent boundaries (zero floats!)
static inline int quantize_orient8_unsigned(int gx, int gy) {
    if (gy < 0 || (gy == 0 && gx < 0)) { gx = -gx; gy = -gy; }
    int ax = gx < 0 ? -gx : gx;
    int ay128 = gy * 128;
    // tan(11.25)=25/128, tan(33.75)=86/128, tan(56.25)=192/128, tan(78.75)=644/128
    if (ay128 <= ax * 25) return 0;
    if (ay128 >= ax * 644) return 4;
    if (gx >= 0) {
        if (ay128 <= ax * 86) return 1;
        if (ay128 <= ax * 192) return 2;
        return 3;
    } else {
        if (ay128 <= ax * 86) return 7;
        if (ay128 <= ax * 192) return 6;
        return 5;
    }
}

// Pure-integer 8-bin signed orientation (0..360 deg) via exact integer tangent boundaries (tan(22.5)=53/128, tan(67.5)=309/128)
static inline int quantize_orient8_signed(int gx, int gy) {
    int ax = gx < 0 ? -gx : gx;
    int ay = gy < 0 ? -gy : gy;
    int oct = 0;
    if (ay * 128 <= ax * 53) {
        oct = (gx >= 0) ? 0 : 4;
    } else if (ay * 128 >= ax * 309) {
        oct = (gy >= 0) ? 2 : 6;
    } else if (gx >= 0) {
        oct = (gy >= 0) ? 1 : 7;
    } else {
        oct = (gy >= 0) ? 3 : 5;
    }
    return oct;
}

// Universal Pure-Integer Vision Front-End (ZERO dataset-specific hacks, works on ANY H x W x C!):
//   - Grayscale (C == 1: MNIST, K-MNIST, Fashion-MNIST) -> 48 channels:
//       Half 0 [Ch  0..23]: Multi-scale Pure-Int Shape/Gradient (8-bin 4x4 Unsigned HOG,
//                           8-bin 8x8 Unsigned HOG, 8-bin 4x4 Signed 0-360° HOG; Kleene-0 on flat cells)
//       Half 1 [Ch 24..47]: Universal Ink/Tone/Contrast/Contours (4-level sharp intensity thermometer,
//                           3x3 & 5x5 pooled ink density, 3x3 & 7x7 adaptive contrast, 4-dir 1px NMS
//                           thin contours, signed Gx/Gy, 2nd-deriv Laplacian/DoG/curvature, roughness)
//   - Color RGB (C == 3: CIFAR-10, CIFAR-100) -> 64 channels:
//       Half 0 [Ch  0..31]: Multi-scale Pure-Int Shape/Gradient (8-bin 4x4 Unsigned HOG,
//                           8-bin 8x8 Unsigned HOG, 8-bin 4x4 Signed 0-360° HOG, 4-dir 1px NMS thin
//                           contours, Laplacian/DoG, gradient energy & roughness)
//       Half 1 [Ch 32..63]: Multi-scale Cell-Pooled & Sharp Color/Luminance (4x4 & 8x8 pooled
//                           R-G, 2B-R-G, 2G-R-B, Y, Saturation; sharp multi-level RGB & opponent
//                           thermometers; illumination-normalized RGB; local 3x3/5x5 contrast & chroma edges)
inline int universal_vision_channels(int img_C) {
    return (img_C == 1) ? 48 : 64;
}

struct VisionScratch {
    std::vector<int> R, G, B, Y, RG, BY, GM, SAT;
    std::vector<int> E_u8, E_s8; // Interleaved [N * 8] for AVX2 Integral2D_8!
    Integral2D_8 II_u8, II_s8;
    Integral2D ii_Y, ii_RG, ii_BY, ii_GM, ii_SAT;
    std::vector<int> MAG;
    std::vector<uint8_t> DIR, NMS;
    int mean_Y = 0;
    int hist_Y[64] = {};
    int fg_cnt = 0;
};

inline void encode_vision_universal(const Image& img, TernaryMap& out, VisionScratch& sc) {
    const int H = img.H, W = img.W, N = H * W;
    const bool is_rgb = (img.C >= 3);
    const int C_out = universal_vision_channels(img.C);
    out.resize(H, W, C_out);

    auto iabs = [](int v) { return v < 0 ? -v : v; };

    sc.Y.resize(N);
    if (is_rgb) {
        sc.R.resize(N); sc.G.resize(N); sc.B.resize(N);
        sc.RG.resize(N); sc.BY.resize(N); sc.GM.resize(N); sc.SAT.resize(N);
    }

    int sum_R = 0, sum_G = 0, sum_B = 0, sum_Y = 0;
    for (int i = 0; i < N; ++i) {
        if (is_rgb) {
            int r = img.px[i];
            int g = img.px[N + i];
            int b = img.px[2 * N + i];
            int y = (r + 2 * g + b) >> 2;
            sc.R[i] = r; sc.G[i] = g; sc.B[i] = b; sc.Y[i] = y;
            sc.RG[i] = r - g;
            sc.BY[i] = 2 * b - r - g;
            sc.GM[i] = 2 * g - r - b;
            sc.SAT[i] = std::max({r, g, b}) - std::min({r, g, b});
            sum_R += r; sum_G += g; sum_B += b; sum_Y += y;
        } else {
            int y = img.px[i];
            sc.Y[i] = y;
            sum_Y += y;
        }
    }
    const int mean_Y = sum_Y / std::max(1, N);
    sc.mean_Y = mean_Y;
    const int mean_R = is_rgb ? (sum_R / std::max(1, N)) : mean_Y;
    const int mean_G = is_rgb ? (sum_G / std::max(1, N)) : mean_Y;
    const int mean_B = is_rgb ? (sum_B / std::max(1, N)) : mean_Y;

    // Pure-integer per-image foreground quartiles (Q25/Q50/Q75 of Y > 8 via exact 64-bin histogram!)
    // Exposes internal fabric folds/buttons/strokes identically across dark coats and bright shirts!
    int fg_q25 = 64, fg_q50 = 128, fg_q75 = 192;
    if (!is_rgb) {
        std::fill(sc.hist_Y, sc.hist_Y + 64, 0);
        int fg_cnt = 0;
        for (int i = 0; i < N; ++i) {
            if (sc.Y[i] > 8) { ++sc.hist_Y[sc.Y[i] >> 2]; ++fg_cnt; }
        }
        sc.fg_cnt = fg_cnt;
        if (fg_cnt >= 16) {
            int acc = 0, t25 = fg_cnt / 4, t50 = fg_cnt / 2, t75 = (3 * fg_cnt) / 4;
            bool g25 = false, g50 = false, g75 = false;
            for (int b = 0; b < 64; ++b) {
                acc += sc.hist_Y[b];
                if (!g25 && acc >= t25) { fg_q25 = b * 4 + 2; g25 = true; }
                if (!g50 && acc >= t50) { fg_q50 = b * 4 + 2; g50 = true; }
                if (!g75 && acc >= t75) { fg_q75 = b * 4 + 2; g75 = true; }
            }
        }
    }

    sc.E_u8.assign(static_cast<size_t>(N) * 8, 0);
    sc.E_s8.assign(static_cast<size_t>(N) * 8, 0);
    sc.MAG.assign(N, 0);
    sc.DIR.assign(N, 0);
    sc.NMS.assign(N, 0);

    // Step 1: Gradients (max-RGB Dalal-Triggs for color, exact luminance for grayscale) + soft 8-bin HOG voting
    for (int y = 0; y < H; ++y) {
        int ym = clamp_i(y - 1, 0, H - 1), yp = clamp_i(y + 1, 0, H - 1);
        for (int x = 0; x < W; ++x) {
            int xm = clamp_i(x - 1, 0, W - 1), xp = clamp_i(x + 1, 0, W - 1);
            int idx = y * W + x;

            int gx = sc.Y[y * W + xp] - sc.Y[y * W + xm];
            int gy = sc.Y[yp * W + x] - sc.Y[ym * W + x];
            int mag = iabs(gx) + iabs(gy);

            if (is_rgb) {
                int gxr = sc.R[y * W + xp] - sc.R[y * W + xm], gyr = sc.R[yp * W + x] - sc.R[ym * W + x];
                int mr = iabs(gxr) + iabs(gyr);
                int gxg = sc.G[y * W + xp] - sc.G[y * W + xm], gyg = sc.G[yp * W + x] - sc.G[ym * W + x];
                int mg = iabs(gxg) + iabs(gyg);
                int gxb = sc.B[y * W + xp] - sc.B[y * W + xm], gyb = sc.B[yp * W + x] - sc.B[ym * W + x];
                int mb = iabs(gxb) + iabs(gyb);
                gx = gxr; gy = gyr; mag = mr;
                if (mg > mag) { gx = gxg; gy = gyg; mag = mg; }
                if (mb > mag) { gx = gxb; gy = gyb; mag = mb; }
            }

            sc.MAG[idx] = mag;
            int ax = iabs(gx), ay = iabs(gy);
            if (ay * 128 <= ax * 53) sc.DIR[idx] = 0;
            else if (ay * 128 >= ax * 309) sc.DIR[idx] = 1;
            else sc.DIR[idx] = ((gx ^ gy) >= 0) ? 2 : 3;

            if (mag >= 6) {
                int* eu = sc.E_u8.data() + static_cast<size_t>(idx) * 8;
                int bu = quantize_orient8_unsigned(gx, gy);
                eu[bu] += 3 * mag;
                eu[(bu + 1) & 7] += mag;
                eu[(bu + 7) & 7] += mag;

                int* es = sc.E_s8.data() + static_cast<size_t>(idx) * 8;
                int bs = quantize_orient8_signed(gx, gy);
                es[bs] += 3 * mag;
                es[(bs + 1) & 7] += mag;
                es[(bs + 7) & 7] += mag;
            }
        }
    }

    // 1px Non-Maximum Suppression thin contour ridges
    for (int y = 0; y < H; ++y) {
        int ym = clamp_i(y - 1, 0, H - 1), yp = clamp_i(y + 1, 0, H - 1);
        for (int x = 0; x < W; ++x) {
            int xm = clamp_i(x - 1, 0, W - 1), xp = clamp_i(x + 1, 0, W - 1);
            int idx = y * W + x;
            int m = sc.MAG[idx];
            if (m < 24) continue;
            uint8_t d = sc.DIR[idx];
            int m1 = 0, m2 = 0;
            if (d == 0)      { m1 = sc.MAG[y * W + xm];  m2 = sc.MAG[y * W + xp]; }
            else if (d == 1) { m1 = sc.MAG[ym * W + x];  m2 = sc.MAG[yp * W + x]; }
            else if (d == 2) { m1 = sc.MAG[ym * W + xm]; m2 = sc.MAG[yp * W + xp]; }
            else             { m1 = sc.MAG[ym * W + xp]; m2 = sc.MAG[yp * W + xm]; }
            if (m >= m1 && m >= m2) sc.NMS[idx] = 1;
        }
    }

    // Step 2: Build pure-integer 2D integral images (AVX2 8-bin interleaved for HOG!)
    sc.II_u8.build(sc.E_u8.data(), H, W);
    sc.II_s8.build(sc.E_s8.data(), H, W);
    sc.ii_Y.build(sc.Y.data(), H, W);
    if (is_rgb) {
        sc.ii_RG.build(sc.RG.data(), H, W);
        sc.ii_BY.build(sc.BY.data(), H, W);
        sc.ii_GM.build(sc.GM.data(), H, W);
        sc.ii_SAT.build(sc.SAT.data(), H, W);
    }

    // Step 3: Emit universal Kleene ternary channels (ZERO integer divisions in pixel loop!)
    static constexpr uint8_t opp_dir[4] = {1, 0, 3, 2};
    for (int y = 0; y < H; ++y) {
        int ym = clamp_i(y - 1, 0, H - 1), yp = clamp_i(y + 1, 0, H - 1);
        for (int x = 0; x < W; ++x) {
            int xm = clamp_i(x - 1, 0, W - 1), xp = clamp_i(x + 1, 0, W - 1);
            int idx = y * W + x;
            int8_t* dst = out.pixel_ptr(y, x);

            int cu4[8], cu8[8], cs4[8];
            int a4 = 16, a8 = 64;
            int tot_u4 = sc.II_u8.box_sum8(y - 2, x - 2, y + 1, x + 1, cu4, a4);
            int tot_u8 = sc.II_u8.box_sum8(y - 4, x - 4, y + 3, x + 3, cu8, a8);
            int tot_s4 = sc.II_s8.box_sum8(y - 2, x - 2, y + 1, x + 1, cs4, a4);
            const int tot4_x16 = tot_u4 * 16;
            const int tot8_x64 = tot_u8 * 64;

            // Ch 0..7: 4x4 Unsigned HOG (flat cells -> 0 Kleene abstain!)
            if (tot4_x16 < 450 * a4) {
                for (int b = 0; b < 8; ++b) dst[b] = 0;
            } else {
                const int hi = tot_u4 * 2;
                for (int b = 0; b < 8; ++b) {
                    if (cu4[b] * 10 > hi) dst[b] = 1;
                    else if (cu4[b] * 16 < tot_u4) dst[b] = -1;
                    else dst[b] = 0;
                }
            }
            // Ch 8..15: 8x8 Coarse Unsigned HOG
            if (tot8_x64 < 1800 * a8) {
                for (int b = 0; b < 8; ++b) dst[8 + b] = 0;
            } else {
                const int hi = tot_u8 * 2;
                for (int b = 0; b < 8; ++b) {
                    if (cu8[b] * 10 > hi) dst[8 + b] = 1;
                    else if (cu8[b] * 16 < tot_u8) dst[8 + b] = -1;
                    else dst[8 + b] = 0;
                }
            }
            // Ch 16..23: 4x4 Signed 0-360° HOG (distinguishes light->dark vs dark->light boundaries!)
            if (tot4_x16 < 450 * a4) {
                for (int b = 0; b < 8; ++b) dst[16 + b] = 0;
            } else {
                const int hi = tot_s4 * 2;
                for (int b = 0; b < 8; ++b) {
                    if (cs4[b] * 10 > hi) dst[16 + b] = 1;
                    else if (cs4[b] * 16 < tot_s4) dst[16 + b] = -1;
                    else dst[16 + b] = 0;
                }
            }

            // Shared luminance local geometry (used by both Grayscale and RGB)
            int yc = sc.Y[idx];
            int y_tl = sc.Y[ym * W + xm], y_tc = sc.Y[ym * W + x], y_tr = sc.Y[ym * W + xp];
            int y_ml = sc.Y[y  * W + xm],                          y_mr = sc.Y[y  * W + xp];
            int y_bl = sc.Y[yp * W + xm], y_bc = sc.Y[yp * W + x], y_br = sc.Y[yp * W + xp];
            int lap = 4 * yc - (y_tc + y_bc + y_ml + y_mr);
            int rough = iabs(yc - y_tl) + iabs(yc - y_tc) + iabs(yc - y_tr) + iabs(yc - y_ml)
                      + iabs(yc - y_mr) + iabs(yc - y_bl) + iabs(yc - y_bc) + iabs(yc - y_br);
            int a3 = 1, a5 = 1, a7 = 1;
            int s3_y = sc.ii_Y.box_sum(y - 1, x - 1, y + 1, x + 1, a3);
            int s5_y = sc.ii_Y.box_sum(y - 2, x - 2, y + 2, x + 2, a5);
            int s7_y = sc.ii_Y.box_sum(y - 3, x - 3, y + 3, x + 3, a7);
            int gx_y = y_mr - y_ml;
            int gy_y = y_bc - y_tc;
            bool is_thin = (sc.NMS[idx] != 0);
            uint8_t db = sc.DIR[idx];

            if (!is_rgb) {
                // GRAYSCALE HALF 1 [Ch 24..47]: Ink + Per-Image Foreground Quartiles + Multi-Scale Sobel/Contrast + NMS
                dst[24] = ternarize(yc - 20,  10);
                dst[25] = ternarize(yc - 72,  16);
                dst[26] = ternarize(yc - 136, 18);
                dst[27] = ternarize(yc - 196, 16);
                dst[28] = (yc <= 8) ? int8_t{-1} : ternarize(yc - fg_q25, 10);
                dst[29] = (yc <= 8) ? int8_t{-1} : ternarize(yc - fg_q50, 10);
                dst[30] = (yc <= 8) ? int8_t{-1} : ternarize(yc - fg_q75, 10);
                dst[31] = ternarize(s5_y - 64 * a5, 20 * a5);
                dst[32] = ternarize(yc * a3 - s3_y, 6 * a3);
                dst[33] = ternarize(yc * a7 - s7_y, 12 * a7);
                dst[34] = ternarize(s3_y * a7 - s7_y * a3, 8 * a3 * a7);
                dst[35] = ternarize(yc - mean_Y, 16);
                for (int d = 0; d < 4; ++d) {
                    if (!is_thin) dst[36 + d] = 0;
                    else if (db == d) dst[36 + d] = 1;
                    else if (db == opp_dir[d]) dst[36 + d] = -1;
                    else dst[36 + d] = 0;
                }
                int ym2 = clamp_i(y - 2, 0, H - 1), yp2 = clamp_i(y + 2, 0, H - 1);
                int xm2 = clamp_i(x - 2, 0, W - 1), xp2 = clamp_i(x + 2, 0, W - 1);
                int g5x = (sc.Y[ym * W + xp2] + sc.Y[y * W + xp2] + sc.Y[yp * W + xp2]) -
                          (sc.Y[ym * W + xm2] + sc.Y[y * W + xm2] + sc.Y[yp * W + xm2]);
                int g5y = (sc.Y[yp2 * W + xm] + sc.Y[yp2 * W + x] + sc.Y[yp2 * W + xp]) -
                          (sc.Y[ym2 * W + xm] + sc.Y[ym2 * W + x] + sc.Y[ym2 * W + xp]);
                dst[40] = ternarize(gx_y, 16);
                dst[41] = ternarize(gy_y, 16);
                dst[42] = ternarize(g5x, 36);
                dst[43] = ternarize(g5y, 36);
                int d2x = y_ml + y_mr - 2 * yc;
                int d2y = y_tc + y_bc - 2 * yc;
                dst[44] = ternarize(lap, 14);
                dst[45] = ternarize(d2x, 12);
                dst[46] = ternarize(d2y, 12);
                dst[47] = ternarize(rough - 110, 36);
            } else {
                // COLOR RGB: Complete Half 0 [Ch 24..31] (Shape/Contour/Energy)
                for (int d = 0; d < 4; ++d) {
                    if (!is_thin) dst[24 + d] = 0;
                    else if (db == d) dst[24 + d] = 1;
                    else if (db == opp_dir[d]) dst[24 + d] = -1;
                    else dst[24 + d] = 0;
                }
                dst[28] = ternarize(lap, 12);
                dst[29] = ternarize(s3_y * a7 - s7_y * a3, 5 * a3 * a7);
                dst[30] = ternarize(tot4_x16 - 2200 * a4, 900 * a4);
                dst[31] = ternarize(rough - 100, 36);

                // COLOR RGB HALF 1 [Ch 32..63]: Shift-Invariant Cell-Pooled + Sharp Color/Luminance (ZERO divisions!)
                int s4_rg = sc.ii_RG.box_sum(y - 2, x - 2, y + 1, x + 1, a4);
                int s4_by = sc.ii_BY.box_sum(y - 2, x - 2, y + 1, x + 1, a4);
                int s4_gm = sc.ii_GM.box_sum(y - 2, x - 2, y + 1, x + 1, a4);
                int s4_y  = sc.ii_Y.box_sum(y - 2, x - 2, y + 1, x + 1, a4);
                int s4_s  = sc.ii_SAT.box_sum(y - 2, x - 2, y + 1, x + 1, a4);

                int s8_rg = sc.ii_RG.box_sum(y - 4, x - 4, y + 3, x + 3, a8);
                int s8_by = sc.ii_BY.box_sum(y - 4, x - 4, y + 3, x + 3, a8);
                int s8_gm = sc.ii_GM.box_sum(y - 4, x - 4, y + 3, x + 3, a8);
                int s8_y  = sc.ii_Y.box_sum(y - 4, x - 4, y + 3, x + 3, a8);
                int s8_s  = sc.ii_SAT.box_sum(y - 4, x - 4, y + 3, x + 3, a8);

                // Ch 32..39: 4x4 shift-invariant pooled color opponents, luminance & saturation
                dst[32] = ternarize(s4_rg, 12 * a4);
                dst[33] = ternarize(s4_rg, 36 * a4);
                dst[34] = ternarize(s4_by, 20 * a4);
                dst[35] = ternarize(s4_by, 56 * a4);
                dst[36] = ternarize(s4_gm, 18 * a4);
                dst[37] = ternarize(s4_y - 128 * a4, 22 * a4);
                dst[38] = ternarize(s4_y - mean_Y * a4, 16 * a4);
                dst[39] = ternarize(s4_s - 44 * a4, 16 * a4);

                // Ch 40..47: 8x8 coarse pooled color opponents, luminance & saturation
                dst[40] = ternarize(s8_rg, 10 * a8);
                dst[41] = ternarize(s8_rg, 30 * a8);
                dst[42] = ternarize(s8_by, 18 * a8);
                dst[43] = ternarize(s8_by, 48 * a8);
                dst[44] = ternarize(s8_gm, 16 * a8);
                dst[45] = ternarize(s8_y - 128 * a8, 22 * a8);
                dst[46] = ternarize(s8_y - mean_Y * a8, 14 * a8);
                dst[47] = ternarize(s8_s - 44 * a8, 16 * a8);

                // Ch 48..53: Multi-level sharp RGB thermometers
                int r = sc.R[idx], g = sc.G[idx], b = sc.B[idx];
                dst[48] = ternarize(r - 92,  18);
                dst[49] = ternarize(r - 164, 18);
                dst[50] = ternarize(g - 92,  18);
                dst[51] = ternarize(g - 164, 18);
                dst[52] = ternarize(b - 92,  18);
                dst[53] = ternarize(b - 164, 18);

                // Ch 54..56: Illumination-normalized RGB
                dst[54] = ternarize(r - mean_R, 18);
                dst[55] = ternarize(g - mean_G, 18);
                dst[56] = ternarize(b - mean_B, 18);

                // Ch 57..61: Local center-surround contrast (luminance + chromatic)
                dst[57] = ternarize(yc * a3 - s3_y, 5 * a3);
                dst[58] = ternarize(yc * a5 - s5_y, 9 * a5);
                dst[59] = ternarize(sc.RG[idx] * a4 - s4_rg, 8 * a4);
                dst[60] = ternarize(sc.BY[idx] * a4 - s4_by, 14 * a4);
                dst[61] = ternarize(sc.GM[idx] * a4 - s4_gm, 12 * a4);

                // Ch 62..63: Chromatic gradient strength & sharp saturation
                int drg_x = sc.RG[y * W + xp] - sc.RG[y * W + xm];
                int drg_y = sc.RG[yp * W + x] - sc.RG[ym * W + x];
                int dby_x = sc.BY[y * W + xp] - sc.BY[y * W + xm];
                int dby_y = sc.BY[yp * W + x] - sc.BY[ym * W + x];
                int c_edge = iabs(drg_x) + iabs(drg_y) + iabs(dby_x) + iabs(dby_y);
                dst[62] = ternarize(c_edge - 44, 18);
                dst[63] = ternarize(sc.SAT[idx] - 72, 20);
            }
        }
    }
}

// Universal Pure-Integer Vision Front-End View 1 (Orthogonal Shift-Invariant Complement to View 0!):
//   - Color RGB (64ch):
//       Half 0 [Ch  0..31]: 3x3 Fine & 6x6 Mid Luminance HOG (16ch) + 4x4 Chromatic-Opponent HOG (8ch)
//                           + Multi-Scale Adaptive Local Thresholding & 3x3 Steerable Bars (8ch)
//       Half 1 [Ch 32..63]: 4x4 & 8x8 8-Sector Saturation-Gated Kleene Hue Wheel (16ch)
//                           + Per-Image Adaptive RGB Quantiles Q25/Q50/Q75 (9ch) + Chromatic DoG & Sat Quantiles (7ch)
//   - Grayscale (48ch):
//       Half 0 [Ch  0..23]: 3x3 Fine Unsigned HOG (8ch) + 6x6 Mid Unsigned HOG (8ch) + Multi-Scale Adaptive Thresh (8ch)
//       Half 1 [Ch 24..47]: 8-Level Fine Thermometer + Foreground Quintiles + Morphology + Box Density
//   100% pure integer, ZERO divisions in pixel loop, identical API (48ch Grayscale / 64ch RGB)!
inline void encode_vision_view1(const Image& img, TernaryMap& out, VisionScratch& sc, bool reuse_base = false) {
    const int H = img.H, W = img.W, N = H * W;
    const bool is_rgb = (img.C >= 3);
    const int C_out = universal_vision_channels(img.C);
    out.resize(H, W, C_out);

    auto iabs = [](int v) { return v < 0 ? -v : v; };

    int hist_R[64] = {0}, hist_G[64] = {0}, hist_B[64] = {0}, hist_S[64] = {0};
    if (!reuse_base) {
        sc.Y.resize(N);
        if (is_rgb) {
            sc.R.resize(N); sc.G.resize(N); sc.B.resize(N);
            sc.RG.resize(N); sc.BY.resize(N); sc.GM.resize(N); sc.SAT.resize(N);
        } else {
            std::fill(sc.hist_Y, sc.hist_Y + 64, 0);
            sc.fg_cnt = 0;
        }
        for (int i = 0; i < N; ++i) {
            if (is_rgb) {
                int r = img.px[i], g = img.px[N + i], b = img.px[2 * N + i];
                int y = (r + 2 * g + b) >> 2;
                int sat = std::max({r, g, b}) - std::min({r, g, b});
                sc.R[i] = r; sc.G[i] = g; sc.B[i] = b; sc.Y[i] = y;
                sc.RG[i] = r - g;
                sc.BY[i] = 2 * b - r - g;
                sc.GM[i] = 2 * g - r - b;
                sc.SAT[i] = sat;
                ++hist_R[r >> 2]; ++hist_G[g >> 2]; ++hist_B[b >> 2]; ++hist_S[sat >> 2];
            } else {
                int y = img.px[i];
                sc.Y[i] = y;
                if (y > 8) { ++sc.hist_Y[y >> 2]; ++sc.fg_cnt; }
            }
        }
    } else if (is_rgb) {
        for (int i = 0; i < N; ++i) {
            ++hist_R[sc.R[i] >> 2]; ++hist_G[sc.G[i] >> 2]; ++hist_B[sc.B[i] >> 2]; ++hist_S[sc.SAT[i] >> 2];
        }
    }

    auto hist_quant = [](const int hist[64], int total, int num, int den, int fallback) {
        if (total < 16) return fallback;
        int target = (total * num) / den, acc = 0;
        for (int b = 0; b < 64; ++b) {
            acc += hist[b];
            if (acc >= target) return b * 4 + 2;
        }
        return 250;
    };

    int r25 = hist_quant(hist_R, N, 1, 4, 64),  r50 = hist_quant(hist_R, N, 1, 2, 128), r75 = hist_quant(hist_R, N, 3, 4, 192);
    int g25 = hist_quant(hist_G, N, 1, 4, 64),  g50 = hist_quant(hist_G, N, 1, 2, 128), g75 = hist_quant(hist_G, N, 3, 4, 192);
    int b25 = hist_quant(hist_B, N, 1, 4, 64),  b50 = hist_quant(hist_B, N, 1, 2, 128), b75 = hist_quant(hist_B, N, 3, 4, 192);
    int s25 = hist_quant(hist_S, N, 1, 4, 32),  s75 = hist_quant(hist_S, N, 3, 4, 96);
    int fq20 = hist_quant(sc.hist_Y, sc.fg_cnt, 1, 5, 52),  fq40 = hist_quant(sc.hist_Y, sc.fg_cnt, 2, 5, 104);
    int fq60 = hist_quant(sc.hist_Y, sc.fg_cnt, 3, 5, 156), fq80 = hist_quant(sc.hist_Y, sc.fg_cnt, 4, 5, 208);

    // Step 1: Soft 8-bin HOG voting (Luminance Y + Chromatic-Opponent gradients for RGB; reuse Grayscale Y-HOG from View 0!)
    if (!reuse_base || is_rgb) {
        sc.E_u8.assign(static_cast<size_t>(N) * 8, 0);
        sc.E_s8.assign(static_cast<size_t>(N) * 8, 0);
        for (int y = 0; y < H; ++y) {
            int ym = clamp_i(y - 1, 0, H - 1), yp = clamp_i(y + 1, 0, H - 1);
            for (int x = 0; x < W; ++x) {
                int xm = clamp_i(x - 1, 0, W - 1), xp = clamp_i(x + 1, 0, W - 1);
                int idx = y * W + x;
                // Pure luminance gradient (distinct from View 0's max-RGB!)
                int gx = sc.Y[y * W + xp] - sc.Y[y * W + xm];
                int gy = sc.Y[yp * W + x] - sc.Y[ym * W + x];
                int mag = iabs(gx) + iabs(gy);
                if (mag >= 6) {
                    int* eu = sc.E_u8.data() + static_cast<size_t>(idx) * 8;
                    int bu = quantize_orient8_unsigned(gx, gy);
                    eu[bu] += 3 * mag; eu[(bu + 1) & 7] += mag; eu[(bu + 7) & 7] += mag;
                    if (!is_rgb) {
                        int* es = sc.E_s8.data() + static_cast<size_t>(idx) * 8;
                        int bs = quantize_orient8_signed(gx, gy);
                        es[bs] += 3 * mag; es[(bs + 1) & 7] += mag; es[(bs + 7) & 7] += mag;
                    }
                }
                if (is_rgb) {
                    int gx1 = sc.RG[y * W + xp] - sc.RG[y * W + xm], gy1 = sc.RG[yp * W + x] - sc.RG[ym * W + x];
                    int m1 = iabs(gx1) + iabs(gy1);
                    int gx2 = (sc.BY[y * W + xp] - sc.BY[y * W + xm]) >> 1, gy2 = (sc.BY[yp * W + x] - sc.BY[ym * W + x]) >> 1;
                    int m2 = iabs(gx2) + iabs(gy2);
                    int cgx = (m2 > m1) ? gx2 : gx1;
                    int cgy = (m2 > m1) ? gy2 : gy1;
                    int cmag = (m2 > m1) ? m2 : m1;
                    if (cmag >= 6) {
                        int* es = sc.E_s8.data() + static_cast<size_t>(idx) * 8;
                        int bc = quantize_orient8_unsigned(cgx, cgy);
                        es[bc] += 3 * cmag; es[(bc + 1) & 7] += cmag; es[(bc + 7) & 7] += cmag;
                    }
                }
            }
        }
        sc.II_u8.build(sc.E_u8.data(), H, W);
        sc.II_s8.build(sc.E_s8.data(), H, W);
    }
    if (!reuse_base) {
        sc.ii_Y.build(sc.Y.data(), H, W);
        if (is_rgb) {
            sc.ii_RG.build(sc.RG.data(), H, W);
            sc.ii_BY.build(sc.BY.data(), H, W);
            sc.ii_GM.build(sc.GM.data(), H, W);
            sc.ii_SAT.build(sc.SAT.data(), H, W);
        }
    }

    auto emit_hue8 = [](int8_t* dst8, int s_rg, int s_by, int s_sat, int area, int sat_th) {
        if (s_sat < sat_th * area) {
            for (int b = 0; b < 8; ++b) dst8[b] = 0;
            return;
        }
        int sec = quantize_orient8_signed(s_rg * 2, s_by);
        int opp = (sec + 4) & 7;
        for (int b = 0; b < 8; ++b) {
            if (b == sec || b == ((sec + 1) & 7) || b == ((sec + 7) & 7)) dst8[b] = 1;
            else if (b == opp || b == ((opp + 1) & 7) || b == ((opp + 7) & 7)) dst8[b] = -1;
            else dst8[b] = 0;
        }
    };

    for (int y = 0; y < H; ++y) {
        int ym1 = clamp_i(y - 1, 0, H - 1), yp1 = clamp_i(y + 1, 0, H - 1);
        for (int x = 0; x < W; ++x) {
            int xm1 = clamp_i(x - 1, 0, W - 1), xp1 = clamp_i(x + 1, 0, W - 1);
            int idx = y * W + x;
            int8_t* dst = out.pixel_ptr(y, x);

            int yc = sc.Y[idx];
            int y_tl = sc.Y[ym1 * W + xm1], y_tc = sc.Y[ym1 * W + x], y_tr = sc.Y[ym1 * W + xp1];
            int y_ml = sc.Y[y   * W + xm1],                           y_mr = sc.Y[y   * W + xp1];
            int y_bl = sc.Y[yp1 * W + xm1], y_bc = sc.Y[yp1 * W + x], y_br = sc.Y[yp1 * W + xp1];

            int a3 = 1, a5 = 1, a9 = 1, a15 = 1;
            int s3_y  = sc.ii_Y.box_sum(y - 1, x - 1, y + 1, x + 1, a3);
            int s5_y  = sc.ii_Y.box_sum(y - 2, x - 2, y + 2, x + 2, a5);
            int s9_y  = sc.ii_Y.box_sum(y - 4, x - 4, y + 4, x + 4, a9);
            int s15_y = sc.ii_Y.box_sum(y - 7, x - 7, y + 7, x + 7, a15);

            int mn3 = std::min({yc, y_tl, y_tc, y_tr, y_ml, y_mr, y_bl, y_bc, y_br});
            int mx3 = std::max({yc, y_tl, y_tc, y_tr, y_ml, y_mr, y_bl, y_bc, y_br});

            if (!is_rgb) {
                // GRAYSCALE HALF 0 [Ch 0..23]: 3x3 Fine HOG + 6x6 Mid HOG + Multi-Scale Adaptive Thresholding!
                int c3[8], c6[8], ac3 = 9, ac6 = 36;
                int t3 = sc.II_u8.box_sum8(y - 1, x - 1, y + 1, x + 1, c3, ac3);
                int t6 = sc.II_u8.box_sum8(y - 3, x - 3, y + 2, x + 2, c6, ac6);
                if (t3 * 9 < 260 * ac3) { for (int b = 0; b < 8; ++b) dst[b] = 0; }
                else {
                    int hi = t3 * 2;
                    for (int b = 0; b < 8; ++b) dst[b] = (c3[b] * 10 > hi) ? 1 : ((c3[b] * 16 < t3) ? -1 : 0);
                }
                if (t6 * 36 < 900 * ac6) { for (int b = 0; b < 8; ++b) dst[8 + b] = 0; }
                else {
                    int hi = t6 * 2;
                    for (int b = 0; b < 8; ++b) dst[8 + b] = (c6[b] * 10 > hi) ? 1 : ((c6[b] * 16 < t6) ? -1 : 0);
                }
                dst[16] = ternarize(yc * a3  - s3_y,   5 * a3);
                dst[17] = ternarize(yc * a5  - s5_y,   8 * a5);
                dst[18] = ternarize(yc * a9  - s9_y,  12 * a9);
                dst[19] = ternarize(yc * a15 - s15_y, 16 * a15);
                dst[20] = ternarize(2 * yc - (y_ml + y_mr), 14);
                dst[21] = ternarize(2 * yc - (y_tc + y_bc), 14);
                dst[22] = ternarize(2 * yc - (y_tr + y_bl), 14);
                dst[23] = ternarize(2 * yc - (y_tl + y_br), 14);

                // GRAYSCALE HALF 1 [Ch 24..47]: 8-Level Fine Thermometer + Quintiles + Morphology + Box Density
                dst[24] = ternarize(yc -  16, 10); dst[25] = ternarize(yc -  44, 12);
                dst[26] = ternarize(yc -  76, 12); dst[27] = ternarize(yc - 108, 12);
                dst[28] = ternarize(yc - 140, 12); dst[29] = ternarize(yc - 172, 12);
                dst[30] = ternarize(yc - 204, 12); dst[31] = ternarize(yc - 232, 10);
                dst[32] = (yc <= 8) ? int8_t{-1} : ternarize(yc - fq20, 10);
                dst[33] = (yc <= 8) ? int8_t{-1} : ternarize(yc - fq40, 10);
                dst[34] = (yc <= 8) ? int8_t{-1} : ternarize(yc - fq60, 10);
                dst[35] = (yc <= 8) ? int8_t{-1} : ternarize(yc - fq80, 10);
                dst[36] = ternarize(mx3 - 64, 24);
                dst[37] = ternarize(mx3 - 160, 24);
                dst[38] = ternarize(mn3 - 32, 16);
                dst[39] = ternarize(mn3 - 112, 24);
                dst[40] = ternarize((mx3 - mn3) - 48, 20);
                dst[41] = ternarize((mx3 - mn3) - 120, 28);
                dst[42] = ternarize(s3_y  - 48 * a3,  18 * a3);
                dst[43] = ternarize(s3_y  - 140 * a3, 22 * a3);
                dst[44] = ternarize(s5_y  - 64 * a5,  20 * a5);
                dst[45] = ternarize(s9_y  - 64 * a9,  20 * a9);
                dst[46] = ternarize(s15_y - 64 * a15, 20 * a15);
                dst[47] = ternarize((mx3 - yc) - (yc - mn3), 14);
            } else {
                // COLOR RGB HALF 0 [Ch 0..31]: 3x3 Fine Y-HOG + 6x6 Mid Y-HOG + 4x4 Chromatic-Opponent HOG + Adaptive Thresh!
                int c3[8], c6[8], cc4[8], ac3 = 9, ac6 = 36, ac4 = 16;
                int t3  = sc.II_u8.box_sum8(y - 1, x - 1, y + 1, x + 1, c3, ac3);
                int t6  = sc.II_u8.box_sum8(y - 3, x - 3, y + 2, x + 2, c6, ac6);
                int tc4 = sc.II_s8.box_sum8(y - 2, x - 2, y + 1, x + 1, cc4, ac4);
                // Ch 0..7: 3x3 Fine Luminance HOG (sharper than View 0's 4x4!)
                if (t3 * 9 < 240 * ac3) { for (int b = 0; b < 8; ++b) dst[b] = 0; }
                else {
                    int hi = t3 * 2;
                    for (int b = 0; b < 8; ++b) dst[b] = (c3[b] * 10 > hi) ? 1 : ((c3[b] * 16 < t3) ? -1 : 0);
                }
                // Ch 8..15: 6x6 Mid Luminance HOG (fills the scale gap between 4x4 and 8x8!)
                if (t6 * 36 < 950 * ac6) { for (int b = 0; b < 8; ++b) dst[8 + b] = 0; }
                else {
                    int hi = t6 * 2;
                    for (int b = 0; b < 8; ++b) dst[8 + b] = (c6[b] * 10 > hi) ? 1 : ((c6[b] * 16 < t6) ? -1 : 0);
                }
                // Ch 16..23: 4x4 Chromatic-Opponent HOG (color-boundary orientation, orthogonal to luminance!)
                if (tc4 * 16 < 320 * ac4) { for (int b = 0; b < 8; ++b) dst[16 + b] = 0; }
                else {
                    int hi = tc4 * 2;
                    for (int b = 0; b < 8; ++b) dst[16 + b] = (cc4[b] * 10 > hi) ? 1 : ((cc4[b] * 16 < tc4) ? -1 : 0);
                }
                // Ch 24..31: Multi-Scale Adaptive Thresholding + 3x3 Steerable Bars
                dst[24] = ternarize(yc * a3  - s3_y,   5 * a3);
                dst[25] = ternarize(yc * a5  - s5_y,   8 * a5);
                dst[26] = ternarize(yc * a9  - s9_y,  12 * a9);
                dst[27] = ternarize(yc * a15 - s15_y, 16 * a15);
                dst[28] = ternarize(2 * yc - (y_ml + y_mr), 12);
                dst[29] = ternarize(2 * yc - (y_tc + y_bc), 12);
                dst[30] = ternarize((mx3 - mn3) - 42, 18);
                dst[31] = ternarize(s3_y * a9 - s9_y * a3, 6 * a3 * a9);

                // COLOR RGB HALF 1 [Ch 32..63]: 8-Sector Kleene Hue Wheel (4x4 & 8x8) + Adaptive RGB Quantiles + Chroma DoG
                int a4 = 1, a8 = 1;
                int s4_rg = sc.ii_RG.box_sum(y - 2, x - 2, y + 1, x + 1, a4);
                int s4_by = sc.ii_BY.box_sum(y - 2, x - 2, y + 1, x + 1, a4);
                int s4_s  = sc.ii_SAT.box_sum(y - 2, x - 2, y + 1, x + 1, a4);
                emit_hue8(dst + 32, s4_rg, s4_by, s4_s, a4, 22);

                int s8_rg = sc.ii_RG.box_sum(y - 4, x - 4, y + 3, x + 3, a8);
                int s8_by = sc.ii_BY.box_sum(y - 4, x - 4, y + 3, x + 3, a8);
                int s8_s  = sc.ii_SAT.box_sum(y - 4, x - 4, y + 3, x + 3, a8);
                emit_hue8(dst + 40, s8_rg, s8_by, s8_s, a8, 18);

                int r = sc.R[idx], g = sc.G[idx], b = sc.B[idx];
                dst[48] = ternarize(r - r25, 14); dst[49] = ternarize(r - r50, 14); dst[50] = ternarize(r - r75, 14);
                dst[51] = ternarize(g - g25, 14); dst[52] = ternarize(g - g50, 14); dst[53] = ternarize(g - g75, 14);
                dst[54] = ternarize(b - b25, 14); dst[55] = ternarize(b - b50, 14); dst[56] = ternarize(b - b75, 14);

                int s3_rg = sc.ii_RG.box_sum(y - 1, x - 1, y + 1, x + 1, a3);
                int s3_by = sc.ii_BY.box_sum(y - 1, x - 1, y + 1, x + 1, a3);
                int s3_gm = sc.ii_GM.box_sum(y - 1, x - 1, y + 1, x + 1, a3);
                int s3_s  = sc.ii_SAT.box_sum(y - 1, x - 1, y + 1, x + 1, a3);
                int s9_rg = sc.ii_RG.box_sum(y - 4, x - 4, y + 4, x + 4, a9);
                int s9_by = sc.ii_BY.box_sum(y - 4, x - 4, y + 4, x + 4, a9);
                int s9_gm = sc.ii_GM.box_sum(y - 4, x - 4, y + 4, x + 4, a9);
                int s9_s  = sc.ii_SAT.box_sum(y - 4, x - 4, y + 4, x + 4, a9);
                dst[57] = ternarize(s3_rg * a9 - s9_rg * a3,  8 * a3 * a9);
                dst[58] = ternarize(s3_by * a9 - s9_by * a3, 14 * a3 * a9);
                dst[59] = ternarize(s3_gm * a9 - s9_gm * a3, 12 * a3 * a9);
                dst[60] = ternarize(s3_s  * a9 - s9_s  * a3, 10 * a3 * a9);
                dst[61] = ternarize(sc.SAT[idx] - s25, 12);
                dst[62] = ternarize(sc.SAT[idx] - s75, 14);
                dst[63] = ternarize(s4_s * a9 - s9_s * a4, 10 * a4 * a9);
            }
        }
    }
}

inline void encode_vision_dispatch(const Image& img, TernaryMap& out, VisionScratch& sc, int view_mode, bool reuse_base = false) {
    if (view_mode == 1) encode_vision_view1(img, out, sc, reuse_base);
    else encode_vision_universal(img, out, sc);
}

} // namespace utm
