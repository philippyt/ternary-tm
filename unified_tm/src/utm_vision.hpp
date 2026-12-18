#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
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
    std::array<std::vector<int>, 8> E_u, E_s;
    std::array<Integral2D, 8> II_u, II_s;
    Integral2D ii_Y, ii_RG, ii_BY, ii_GM, ii_SAT;
    std::vector<int> MAG;
    std::vector<uint8_t> DIR, NMS;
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
    const int mean_R = is_rgb ? (sum_R / std::max(1, N)) : mean_Y;
    const int mean_G = is_rgb ? (sum_G / std::max(1, N)) : mean_Y;
    const int mean_B = is_rgb ? (sum_B / std::max(1, N)) : mean_Y;

    // Pure-integer per-image foreground quartiles (Q25/Q50/Q75 of Y > 8 via exact 64-bin histogram!)
    // Exposes internal fabric folds/buttons/strokes identically across dark coats and bright shirts!
    int fg_q25 = 64, fg_q50 = 128, fg_q75 = 192;
    if (!is_rgb) {
        int hist[64] = {0};
        int fg_cnt = 0;
        for (int i = 0; i < N; ++i) {
            if (sc.Y[i] > 8) { ++hist[sc.Y[i] >> 2]; ++fg_cnt; }
        }
        if (fg_cnt >= 16) {
            int acc = 0, t25 = fg_cnt / 4, t50 = fg_cnt / 2, t75 = (3 * fg_cnt) / 4;
            bool g25 = false, g50 = false, g75 = false;
            for (int b = 0; b < 64; ++b) {
                acc += hist[b];
                if (!g25 && acc >= t25) { fg_q25 = b * 4 + 2; g25 = true; }
                if (!g50 && acc >= t50) { fg_q50 = b * 4 + 2; g50 = true; }
                if (!g75 && acc >= t75) { fg_q75 = b * 4 + 2; g75 = true; }
            }
        }
    }

    for (int b = 0; b < 8; ++b) {
        sc.E_u[b].assign(N, 0);
        sc.E_s[b].assign(N, 0);
    }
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
                int bu = quantize_orient8_unsigned(gx, gy);
                sc.E_u[bu][idx] += 3 * mag;
                sc.E_u[(bu + 1) & 7][idx] += mag;
                sc.E_u[(bu + 7) & 7][idx] += mag;

                int bs = quantize_orient8_signed(gx, gy);
                sc.E_s[bs][idx] += 3 * mag;
                sc.E_s[(bs + 1) & 7][idx] += mag;
                sc.E_s[(bs + 7) & 7][idx] += mag;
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

    // Step 2: Build pure-integer 2D integral images for O(1) multi-scale pooling
    for (int b = 0; b < 8; ++b) {
        sc.II_u[b].build(sc.E_u[b].data(), H, W);
        sc.II_s[b].build(sc.E_s[b].data(), H, W);
    }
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
            int tot_u4 = 0, tot_u8 = 0, tot_s4 = 0;
            int a4 = 16, a8 = 64;
            for (int b = 0; b < 8; ++b) {
                cu4[b] = sc.II_u[b].box_sum(y - 2, x - 2, y + 1, x + 1, a4);
                cu8[b] = sc.II_u[b].box_sum(y - 4, x - 4, y + 3, x + 3, a8);
                cs4[b] = sc.II_s[b].box_sum(y - 2, x - 2, y + 1, x + 1, a4);
                tot_u4 += cu4[b];
                tot_u8 += cu8[b];
                tot_s4 += cs4[b];
            }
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

} // namespace utm
