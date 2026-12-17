#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include "cifar10.hpp"
#include "ternary_tensor.hpp"

namespace dttm {

// Layer 0: Native Ternary Vision Front-End v3 (Zero parameters, 100% pure integer).
// Converts a 32x32 RGB image into a 32x32x64 (or 48 for v2) TernaryMap {-1, 0, +1}:
//   Ch  0..7 : Radius-1 Local Ternary Patterns (8 neighbors vs center luminance)
//   Ch  8..15: Radius-2 Local Ternary Patterns (8 neighbors at dist 2 vs center luminance)
//   Ch 16..17: Local luminance contrast vs 3x3 mean (eps=4, eps=14)
//   Ch 18..19: Color opponent R - G (eps=8, eps=24)
//   Ch 20..21: Color opponent 2B - R - G (Blue vs Yellow, eps=14, eps=40)
//   Ch 22    : Color opponent R - B (eps=10)
//   Ch 23..26: Spatial color-opponent gradients (d(R-G)/dx, d(R-G)/dy, d(B-Y)/dx, d(B-Y)/dy)
//   Ch 27..28: Global luminance level Y - 128 (eps=16, eps=48)
//   Ch 29    : Relative luminance Y - image_mean_Y (illumination-invariant, eps=16)
//   Ch 30    : Color saturation Max(R,G,B)-Min(R,G,B) - 40 (eps=14)
//   Ch 31    : Local luminance contrast vs 5x5 mean (eps=10)
//   Ch 32..35: Oriented 3x3 Sobel edges (Gx, Gy, G+45, G-45) at fine threshold (eps=24)
//   Ch 36..39: Oriented 3x3 Sobel edges (Gx, Gy, G+45, G-45) at strong threshold (eps=64)
//   Ch 40..41: Local texture roughness (3x3 L1 variation vs smooth/busy thresholds)
//   Ch 42..47: Multi-level explicit RGB color thresholds (R-96, R-160, G-96, G-160, B-96, B-160)
//   --- NEW v3 orthogonal channels (Ch 48..63 -> exact 64-bit word per pixel!) ---
//   Ch 48..49: Polarity-invariant edge orientation (|Gx|-|Gy|, |G+45|-|G-45|)
//   Ch 50..51: Polarity-invariant edge magnitude (|Gx|+|Gy| vs medium/strong contour)
//   Ch 52..53: 3x3 Laplacian corner/blob & m3-m5 Difference-of-Gaussians center-surround
//   Ch 54..56: Illumination-normalized color (R-mean_R, G-mean_G, B-mean_B)
//   Ch 57..58: Green-vs-Magenta opponent (2G - R - B at fine/strong thresholds)
//   Ch 59..60: Local 3x3 chromatic contrast (RG - m3_RG, BY - m3_BY)
//   Ch 61    : Chromatic edge strength (|dRG_x|+|dRG_y|+|dBY_x|+|dBY_y|, catches camouflaged shapes)
//   Ch 62..63: Coarse 5x5 horizontal & vertical luminance gradients
//   --- NEW v5 fine-grained part/shape/thermometer channels (Ch 64..95 -> exact 3x32 AVX2 lanes!) ---
//   Ch 64..67: 5x5 diagonal gradients (G5_+45, G5_-45), coarse edge orientation (|G5_x|-|G5_y|), coarse edge energy
//   Ch 68..71: Fine 2nd-derivative Hessian curvature (d2x vertical ridge, d2y horizontal ridge, d2+45, d2-45)
//   Ch 72..75: Apex/Ear-Tip & Corner detectors (upward V-apex, downward V-apex, corner curvature, 5x5 ring blob)
//   Ch 76..83: 4-level fine thermometer shading (Y-64, Y-192, R-56, R-200, G-56, G-200, B-56, B-200)
//   Ch 84..85: High saturation (SAT-80) & 5x5 fur/feather texture roughness
//   Ch 86..89: 5x5 chromatic center-surround (RG-m5_RG, BY-m5_BY, GM-m5_GM) & warm-vs-luminance (R-mean_Y)
//   Ch 90..91: Fine R-G & B-Y edge orientation dominance (|dRG_x|-|dRG_y|, |dBY_x|-|dBY_y|)
//   Ch 92..95: Pure-integer spatial coordinate tags (row third, row half, col center, radial center)
enum class VisionMode {
    FULL_96 = 0,       // Exact v5 96ch (or 48/64ch) hybrid front-end
    HOG_SHAPE = 1,     // 32ch: Pure-Integer 8-bin HOG (4x4 + 8x8 cells) + Hessian curvature (color-invariant!)
    EDGE_ADAPTIVE = 2, // 32ch: Pure-Integer Canny-like NMS thin contours + Multi-Scale Adaptive Mean/Gauss/Otsu!
    COLOR_THERM = 3,   // 48ch: Pure-Integer Multi-Scale 4x4/8x8 Pooled Color Thermometers + Local RGB Texture + Otsu!
    HOG_COLOR = 4,     // 64ch: Joint 32ch HOG + 32ch Multi-Scale 4x4/8x8 Pooled Color-Opponent Histograms!
    SIGNED_HOG = 5     // 48ch: Signed 0..360° HOG (3x3/6x6/12x12) + Chromatic-Gradient HOG + 6x6 Regional Color!
};

inline const char* vision_mode_name(VisionMode m) {
    switch (m) {
        case VisionMode::HOG_SHAPE:     return "hog32";
        case VisionMode::EDGE_ADAPTIVE: return "edge32";
        case VisionMode::COLOR_THERM:   return "color48";
        case VisionMode::HOG_COLOR:     return "hogcol64";
        case VisionMode::SIGNED_HOG:    return "shog48";
        default:                        return "full96";
    }
}

inline int l0_channels_for_mode(VisionMode mode, int requested_ch) {
    switch (mode) {
        case VisionMode::HOG_SHAPE:     return 32;
        case VisionMode::EDGE_ADAPTIVE: return 32;
        case VisionMode::COLOR_THERM:   return 48;
        case VisionMode::HOG_COLOR:     return 64;
        case VisionMode::SIGNED_HOG:    return 48;
        default:
            return (requested_ch >= 96) ? 96 : ((requested_ch >= 64) ? 64 : 48);
    }
}

// Helper: Pure-integer 2D integral image (33x33) box sum over clamped [y0..y1] x [x0..x1]
inline void build_integral32(const std::array<int, 1024>& src, std::array<int, 33 * 33>& ii) {
    ii.fill(0);
    for (int y = 0; y < 32; ++y) {
        int row_acc = 0;
        for (int x = 0; x < 32; ++x) {
            row_acc += src[y * 32 + x];
            ii[(y + 1) * 33 + (x + 1)] = ii[y * 33 + (x + 1)] + row_acc;
        }
    }
}

inline int box_sum32(const std::array<int, 33 * 33>& ii, int y0, int x0, int y1, int x1, int& area_out) {
    if (y0 < 0) y0 = 0;
    if (x0 < 0) x0 = 0;
    if (y1 > 31) y1 = 31;
    if (x1 > 31) x1 = 31;
    area_out = (y1 - y0 + 1) * (x1 - x0 + 1);
    return ii[(y1 + 1) * 33 + (x1 + 1)] - ii[y0 * 33 + (x1 + 1)]
         - ii[(y1 + 1) * 33 + x0]       + ii[y0 * 33 + x0];
}

// Modality 1: HOG_SHAPE (32ch pure-integer, 100% color & exposure invariant!)
//   Ch  0..7 : 4x4 cell normalized 8-orientation HOG (medium threshold, flat=0 Kleene abstain!)
//   Ch  8..15: 4x4 cell strong dominant 8-orientation HOG
//   Ch 16..23: 8x8 coarse cell normalized 8-orientation HOG
//   Ch 24..27: Signed luminance Gx, Gy + 4x4 & 8x8 local gradient energy density
//   Ch 28..31: Pure geometric curvature: apex_up, apex_down, cardinal-vs-diagonal ratio, 2D corner energy
inline void encode_hog_shape_32(const Image32& img, TernaryMap& out) {
    out.resize(32, 32, 32);
    std::array<int, 1024> R{}, G{}, B{}, Y{};
    for (int i = 0; i < 1024; ++i) {
        R[i] = img.px[i];
        G[i] = img.px[1024 + i];
        B[i] = img.px[2048 + i];
        Y[i] = (R[i] + 2 * G[i] + B[i]) >> 2;
    }

    auto clamp32 = [](int v) { return v < 0 ? 0 : (v >= 32 ? 31 : v); };
    auto iabs = [](int v) { return v < 0 ? -v : v; };

    std::array<std::array<int, 1024>, 8> E{};
    std::array<int, 1024> GX_Y{}, GY_Y{};

    // Step 1: Dalal-Triggs max-RGB-channel [-1, 0, +1] gradient + soft 8-bin pure-integer orientation voting
    for (int y = 0; y < 32; ++y) {
        int ym = clamp32(y - 1), yp = clamp32(y + 1);
        for (int x = 0; x < 32; ++x) {
            int xm = clamp32(x - 1), xp = clamp32(x + 1);
            int idx = y * 32 + x;

            int gxr = R[y * 32 + xp] - R[y * 32 + xm];
            int gyr = R[yp * 32 + x] - R[ym * 32 + x];
            int mr = iabs(gxr) + iabs(gyr);

            int gxg = G[y * 32 + xp] - G[y * 32 + xm];
            int gyg = G[yp * 32 + x] - G[ym * 32 + x];
            int mg = iabs(gxg) + iabs(gyg);

            int gxb = B[y * 32 + xp] - B[y * 32 + xm];
            int gyb = B[yp * 32 + x] - B[ym * 32 + x];
            int mb = iabs(gxb) + iabs(gyb);

            int gx = gxr, gy = gyr, mag = mr;
            if (mg > mag) { gx = gxg; gy = gyg; mag = mg; }
            if (mb > mag) { gx = gxb; gy = gyb; mag = mb; }

            GX_Y[idx] = Y[y * 32 + xp] - Y[y * 32 + xm];
            GY_Y[idx] = Y[yp * 32 + x] - Y[ym * 32 + x];

            if (mag < 6) continue; // Suppress sensor quantization noise

            // Unsigned orientation in [0, 180) degrees: ensure gy >= 0
            if (gy < 0 || (gy == 0 && gx < 0)) {
                gx = -gx;
                gy = -gy;
            }
            int ax = iabs(gx);
            int ay128 = gy * 128;

            // Exact pure-integer tangent boundaries: tan(11.25°)=25/128, tan(33.75°)=86/128, tan(56.25°)=192/128, tan(78.75°)=644/128
            int bin = 0;
            if (ay128 <= ax * 25) {
                bin = 0;
            } else if (ay128 >= ax * 644) {
                bin = 4;
            } else if (gx >= 0) {
                if (ay128 <= ax * 86) bin = 1;
                else if (ay128 <= ax * 192) bin = 2;
                else bin = 3;
            } else {
                if (ay128 <= ax * 86) bin = 7;
                else if (ay128 <= ax * 192) bin = 6;
                else bin = 5;
            }

            // Symmetric soft pure-integer angular voting (primary 3x, neighbors 1x)
            E[bin][idx] += 3 * mag;
            E[(bin + 1) & 7][idx] += mag;
            E[(bin + 7) & 7][idx] += mag;
        }
    }

    // Step 2: 2D pure-integer integral images for fast O(1) 4x4 and 8x8 cell pooling
    std::array<std::array<int, 33 * 33>, 8> II{};
    for (int b = 0; b < 8; ++b) build_integral32(E[b], II[b]);

    // Step 3: Emit 32 pure-integer Kleene ternary channels per pixel
    for (int y = 0; y < 32; ++y) {
        int ym = clamp32(y - 1), yp = clamp32(y + 1);
        for (int x = 0; x < 32; ++x) {
            int xm = clamp32(x - 1), xp = clamp32(x + 1);
            int idx = y * 32 + x;
            int8_t* dst = out.pixel_ptr(y, x);

            int c4[8], c8[8];
            int tot4 = 0, tot8 = 0;
            int a4 = 16, a8 = 64;
            for (int b = 0; b < 8; ++b) {
                c4[b] = box_sum32(II[b], y - 2, x - 2, y + 1, x + 1, a4);
                c8[b] = box_sum32(II[b], y - 4, x - 4, y + 3, x + 3, a8);
                tot4 += c4[b];
                tot8 += c8[b];
            }

            // Scale border cells to full 16 / 64 area equivalents for threshold consistency
            int tot4_norm = (tot4 * 16) / std::max(1, a4);
            int tot8_norm = (tot8 * 64) / std::max(1, a8);

            // Ch 0..7: 4x4 fine HOG orientation ratio (flat cells -> 0 Kleene abstain!)
            if (tot4_norm < 500) {
                for (int b = 0; b < 8; ++b) dst[b] = 0;
            } else {
                for (int b = 0; b < 8; ++b) {
                    int v10 = c4[b] * 10;
                    if (v10 > tot4 * 2) dst[b] = 1;       // > 20% cell energy
                    else if (c4[b] * 16 < tot4) dst[b] = -1; // < 6.25% cell energy
                    else dst[b] = 0;
                }
            }

            // Ch 8..15: 4x4 strong dominant HOG orientation (> 30% vs < 10%)
            if (tot4_norm < 900) {
                for (int b = 0; b < 8; ++b) dst[8 + b] = 0;
            } else {
                for (int b = 0; b < 8; ++b) {
                    int v10 = c4[b] * 10;
                    if (v10 > tot4 * 3) dst[8 + b] = 1;
                    else if (v10 < tot4) dst[8 + b] = -1;
                    else dst[8 + b] = 0;
                }
            }

            // Ch 16..23: 8x8 coarse cell HOG orientation (> 20% vs < 6.25%)
            if (tot8_norm < 2000) {
                for (int b = 0; b < 8; ++b) dst[16 + b] = 0;
            } else {
                for (int b = 0; b < 8; ++b) {
                    int v10 = c8[b] * 10;
                    if (v10 > tot8 * 2) dst[16 + b] = 1;
                    else if (c8[b] * 16 < tot8) dst[16 + b] = -1;
                    else dst[16 + b] = 0;
                }
            }

            // Ch 24..27: Signed polarity gradients & multi-scale edge energy density
            dst[24] = ternarize(GX_Y[idx], 14);
            dst[25] = ternarize(GY_Y[idx], 14);
            dst[26] = ternarize(tot4_norm - 2200, 900);
            dst[27] = ternarize(tot8_norm - 9000, 3500);

            // Ch 28..31: Pure geometric apex / cardinal-vs-diagonal / 2D corner curvature
            int yc   = Y[idx];
            int y_tl = Y[ym * 32 + xm], y_tc = Y[ym * 32 + x], y_tr = Y[ym * 32 + xp];
            int y_ml = Y[y  * 32 + xm],                        y_mr = Y[y  * 32 + xp];
            int y_bl = Y[yp * 32 + xm], y_bc = Y[yp * 32 + x], y_br = Y[yp * 32 + xp];
            int d2x = y_ml + y_mr - 2 * yc;
            int d2y = y_tc + y_bc - 2 * yc;
            int d2p = y_bl + y_tr - 2 * yc;
            int d2m = y_tl + y_br - 2 * yc;
            int apex_up   = (2 * yc + y_bl + y_br) - (2 * y_tc + y_tl + y_tr);
            int apex_down = (2 * yc + y_tl + y_tr) - (2 * y_bc + y_bl + y_br);
            int corner_e  = (iabs(d2x) + iabs(d2y)) - iabs(d2p - d2m);
            int card4 = c4[0] + c4[4];
            int diag4 = c4[2] + c4[6];

            dst[28] = ternarize(apex_up, 22);
            dst[29] = ternarize(apex_down, 22);
            dst[30] = ternarize(card4 - diag4, tot4 / 6 + 120);
            dst[31] = ternarize(corner_e - 14, 10);
        }
    }
}

// Helper: Exact pure-integer Otsu global threshold over 32-bin histogram of [0..255] channel
inline int pure_int_otsu_threshold(const std::array<int, 1024>& ch) {
    int hist[32] = {0};
    int64_t total_sum = 0;
    for (int i = 0; i < 1024; ++i) {
        int b = ch[i] >> 3;
        ++hist[b];
        total_sum += b;
    }
    int64_t w0 = 0, sum0 = 0;
    int64_t best_metric = -1;
    int best_bin = 15;
    for (int b = 0; b < 31; ++b) {
        w0 += hist[b];
        if (w0 == 0) continue;
        int64_t w1 = 1024 - w0;
        if (w1 == 0) break;
        sum0 += static_cast<int64_t>(b) * hist[b];
        int64_t sum1 = total_sum - sum0;
        int64_t diff = sum0 * w1 - sum1 * w0; // proportional to w0*w1*(mu0 - mu1)
        int64_t metric = (diff / 16) * (diff / 16) / (w0 * w1);
        if (metric > best_metric) {
            best_metric = metric;
            best_bin = b;
        }
    }
    return best_bin * 8 + 4;
}

// Modality 2: EDGE_ADAPTIVE (32ch pure-integer — Canny-like 1px NMS Contours + Multi-Scale Adaptive Thresholding + Otsu!)
//   Ch  0..7 : Canny-like 1px NMS + hysteresis thin contours on Y, R, G, B at fine & strong scales
//   Ch  8..11: Oriented 1px thin NMS contours (0°, 90°, +45°, -45° on luminance/max-RGB)
//   Ch 12..15: 3x3 Gaussian-weighted Adaptive Threshold on Y, R, G, B
//   Ch 16..19: 7x7 Adaptive Mean Threshold on Y, R, G, B
//   Ch 20..23: 11x11 Adaptive Mean Threshold on Y, R, G, B
//   Ch 24..27: Exact pure-integer Otsu Global Adaptive Threshold on Y, R, G, B
//   Ch 28..31: 5x5 Morphological Top-Hat / Black-Hat + Multi-Scale DoB (m3-m7, m7-m11)
inline void encode_edge_adaptive_32(const Image32& img, TernaryMap& out) {
    out.resize(32, 32, 32);
    std::array<std::array<int, 1024>, 4> CH{}; // 0=Y, 1=R, 2=G, 3=B
    for (int i = 0; i < 1024; ++i) {
        int r = img.px[i];
        int g = img.px[1024 + i];
        int b = img.px[2048 + i];
        CH[0][i] = (r + 2 * g + b) >> 2;
        CH[1][i] = r;
        CH[2][i] = g;
        CH[3][i] = b;
    }

    auto clamp32 = [](int v) { return v < 0 ? 0 : (v >= 32 ? 31 : v); };
    auto iabs = [](int v) { return v < 0 ? -v : v; };

    // Step 1: Compute Sobel mag, 4-axis orientation, NMS ridge & Canny hysteresis for Y, R, G, B
    std::array<std::array<int, 1024>, 4> MAG{};
    std::array<std::array<uint8_t, 1024>, 4> DIR{};
    std::array<std::array<uint8_t, 1024>, 4> NMS_FINE{};
    std::array<std::array<uint8_t, 1024>, 4> NMS_STRONG{};

    for (int c = 0; c < 4; ++c) {
        const auto& C = CH[c];
        for (int y = 0; y < 32; ++y) {
            int ym = clamp32(y - 1), yp = clamp32(y + 1);
            for (int x = 0; x < 32; ++x) {
                int xm = clamp32(x - 1), xp = clamp32(x + 1);
                int idx = y * 32 + x;
                int gx = (C[ym * 32 + xp] + 2 * C[y * 32 + xp] + C[yp * 32 + xp]) -
                         (C[ym * 32 + xm] + 2 * C[y * 32 + xm] + C[yp * 32 + xm]);
                int gy = (C[yp * 32 + xm] + 2 * C[yp * 32 + x] + C[yp * 32 + xp]) -
                         (C[ym * 32 + xm] + 2 * C[ym * 32 + x] + C[ym * 32 + xp]);
                int ax = iabs(gx), ay = iabs(gy);
                MAG[c][idx] = ax + ay;
                // Quantize normal direction into 4 axes: 0=horiz(0°), 1=vert(90°), 2=+45°, 3=-45°
                if (ay * 128 <= ax * 53) DIR[c][idx] = 0;
                else if (ay * 128 >= ax * 309) DIR[c][idx] = 1;
                else DIR[c][idx] = ((gx ^ gy) >= 0) ? 2 : 3;
            }
        }
        // Non-Maximum Suppression + 2-level strong/weak marking
        std::array<uint8_t, 1024> is_nms{};
        for (int y = 0; y < 32; ++y) {
            int ym = clamp32(y - 1), yp = clamp32(y + 1);
            for (int x = 0; x < 32; ++x) {
                int xm = clamp32(x - 1), xp = clamp32(x + 1);
                int idx = y * 32 + x;
                int m = MAG[c][idx];
                if (m < 32) continue;
                int m1 = 0, m2 = 0;
                uint8_t d = DIR[c][idx];
                if (d == 0)      { m1 = MAG[c][y * 32 + xm];  m2 = MAG[c][y * 32 + xp]; }
                else if (d == 1) { m1 = MAG[c][ym * 32 + x];  m2 = MAG[c][yp * 32 + x]; }
                else if (d == 2) { m1 = MAG[c][ym * 32 + xm]; m2 = MAG[c][yp * 32 + xp]; }
                else             { m1 = MAG[c][ym * 32 + xp]; m2 = MAG[c][yp * 32 + xm]; }
                if (m >= m1 && m >= m2) is_nms[idx] = 1;
            }
        }
        // 1-pass Canny hysteresis linking
        for (int y = 0; y < 32; ++y) {
            int ym = clamp32(y - 1), yp = clamp32(y + 1);
            for (int x = 0; x < 32; ++x) {
                int xm = clamp32(x - 1), xp = clamp32(x + 1);
                int idx = y * 32 + x;
                if (!is_nms[idx]) continue;
                int m = MAG[c][idx];
                bool near_strong_f = false, near_strong_s = false;
                if (m >= 60) near_strong_f = true;
                if (m >= 120) near_strong_s = true;
                if ((!near_strong_f && m >= 28) || (!near_strong_s && m >= 60)) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        int ny = (dy < 0) ? ym : ((dy > 0) ? yp : y);
                        for (int dx = -1; dx <= 1; ++dx) {
                            int nx = (dx < 0) ? xm : ((dx > 0) ? xp : x);
                            int ni = ny * 32 + nx;
                            if (is_nms[ni]) {
                                if (MAG[c][ni] >= 60) near_strong_f = true;
                                if (MAG[c][ni] >= 120) near_strong_s = true;
                            }
                        }
                    }
                }
                if (m >= 28 && near_strong_f) NMS_FINE[c][idx] = 1;
                if (m >= 60 && near_strong_s) NMS_STRONG[c][idx] = 1;
            }
        }
    }

    // Step 2: Integral images + Otsu thresholds for Y, R, G, B
    std::array<std::array<int, 33 * 33>, 4> II{};
    int otsu_T[4];
    for (int c = 0; c < 4; ++c) {
        build_integral32(CH[c], II[c]);
        otsu_T[c] = pure_int_otsu_threshold(CH[c]);
    }

    // Step 3: Emit 32 pure-integer Kleene channels
    for (int y = 0; y < 32; ++y) {
        int ym = clamp32(y - 1), yp = clamp32(y + 1);
        for (int x = 0; x < 32; ++x) {
            int xm = clamp32(x - 1), xp = clamp32(x + 1);
            int idx = y * 32 + x;
            int8_t* dst = out.pixel_ptr(y, x);

            // Ch 0..7: Thin NMS contours on Y, R, G, B (fine & strong)
            for (int c = 0; c < 4; ++c) {
                int m = MAG[c][idx];
                dst[c]     = NMS_FINE[c][idx]   ? int8_t{1} : ((m < 20) ? int8_t{-1} : int8_t{0});
                dst[4 + c] = NMS_STRONG[c][idx] ? int8_t{1} : ((m < 44) ? int8_t{-1} : int8_t{0});
            }

            // Ch 8..11: Oriented 1px thin NMS contours (pick max-energy channel at pixel!)
            int best_c = 0;
            for (int c = 1; c < 4; ++c) if (MAG[c][idx] > MAG[best_c][idx]) best_c = c;
            bool is_thin = (NMS_FINE[best_c][idx] != 0);
            uint8_t d_best = DIR[best_c][idx];
            // Opposing axes: 0<->1 (horiz vs vert), 2<->3 (+45 vs -45)
            static constexpr uint8_t opp_dir[4] = {1, 0, 3, 2};
            for (int d = 0; d < 4; ++d) {
                if (!is_thin) dst[8 + d] = 0;
                else if (d_best == d) dst[8 + d] = 1;
                else if (d_best == opp_dir[d]) dst[8 + d] = -1;
                else dst[8 + d] = 0;
            }

            // Ch 12..27: Multi-scale Adaptive Gaussian 3x3, Adaptive Mean 7x7, 11x11, and Otsu Global on Y, R, G, B
            int m3_y = 0, m7_y = 0, m11_y = 0;
            for (int c = 0; c < 4; ++c) {
                const auto& C = CH[c];
                int val = C[idx];
                // 3x3 Gaussian-weighted mean (1,2,1; 2,4,2; 1,2,1) / 16
                int g3 = (4 * val + 2 * (C[ym * 32 + x] + C[yp * 32 + x] + C[y * 32 + xm] + C[y * 32 + xp])
                        + C[ym * 32 + xm] + C[ym * 32 + xp] + C[yp * 32 + xm] + C[yp * 32 + xp]) >> 4;
                int a7 = 1, a11 = 1;
                int m7  = box_sum32(II[c], y - 3, x - 3, y + 3, x + 3, a7)  / a7;
                int m11 = box_sum32(II[c], y - 5, x - 5, y + 5, x + 5, a11) / a11;

                dst[12 + c] = ternarize(val - g3, 4);
                dst[16 + c] = ternarize(val - m7, 8);
                dst[20 + c] = ternarize(val - m11, 11);
                dst[24 + c] = ternarize(val - otsu_T[c], 8);

                if (c == 0) {
                    int a3 = 1;
                    m3_y = box_sum32(II[0], y - 1, x - 1, y + 1, x + 1, a3) / a3;
                    m7_y = m7;
                    m11_y = m11;
                }
            }

            // Ch 28..31: 5x5 Morphological Top-Hat / Black-Hat + Multi-Scale Difference-of-Boxes
            int min5 = 255, max5 = 0;
            for (int dy = -2; dy <= 2; ++dy) {
                int ny = clamp32(y + dy);
                int ro = ny * 32;
                for (int dx = -2; dx <= 2; ++dx) {
                    int v = CH[0][ro + clamp32(x + dx)];
                    if (v < min5) min5 = v;
                    if (v > max5) max5 = v;
                }
            }
            int yc = CH[0][idx];
            dst[28] = ternarize((yc - min5) - 16, 9);
            dst[29] = ternarize((max5 - yc) - 16, 9);
            dst[30] = ternarize(m3_y - m7_y, 5);
            dst[31] = ternarize(m7_y - m11_y, 4);
        }
    }
}

// Modality 3: COLOR_THERM (48ch pure-integer — Multi-Scale 4x4/8x8 Pooled Color Histograms + Chromatic Contrast + Otsu! ZERO HOG!)
//   Ch  0..11: 4x4 pooled 4-level RGB thermometers (64, 112, 160, 208)
//   Ch 12..20: 4x4 pooled Adaptive RGB (m4_C - mean_C) + 8x8 pooled Adaptive RGB (m8_C - mean_C) + Otsu RGB silhouettes
//   Ch 21..32: 4x4 & 8x8 pooled Color Opponents (RG, BY, GM at fine & strong thresholds)
//   Ch 33..38: Multi-scale Chromatic Center-Surround (m4 - m8 on RG, BY, GM, R, G, B -> foreground vs background!)
//   Ch 39..41: 4x4 & 8x8 pooled Saturation thermometers
//   Ch 42..47: Local pixel-vs-4x4 RGB texture contrast + 4x4 pooled chromatic texture roughness (|R-m4_R| etc.)
inline void encode_color_therm_48(const Image32& img, TernaryMap& out) {
    out.resize(32, 32, 48);
    std::array<int, 1024> R{}, G{}, B{}, RG{}, BY{}, GM{}, SAT{};
    int sum_R = 0, sum_G = 0, sum_B = 0;
    for (int i = 0; i < 1024; ++i) {
        int r = img.px[i];
        int g = img.px[1024 + i];
        int b = img.px[2048 + i];
        R[i] = r; G[i] = g; B[i] = b;
        sum_R += r; sum_G += g; sum_B += b;
        RG[i] = r - g;
        BY[i] = 2 * b - r - g;
        GM[i] = 2 * g - r - b;
        SAT[i] = std::max({r, g, b}) - std::min({r, g, b});
    }
    int mean_R = sum_R >> 10;
    int mean_G = sum_G >> 10;
    int mean_B = sum_B >> 10;
    int otsu_R = pure_int_otsu_threshold(R);
    int otsu_G = pure_int_otsu_threshold(G);
    int otsu_B = pure_int_otsu_threshold(B);

    std::array<int, 33 * 33> ii_R{}, ii_G{}, ii_B{}, ii_RG{}, ii_BY{}, ii_GM{}, ii_SAT{};
    build_integral32(R, ii_R);
    build_integral32(G, ii_G);
    build_integral32(B, ii_B);
    build_integral32(RG, ii_RG);
    build_integral32(BY, ii_BY);
    build_integral32(GM, ii_GM);
    build_integral32(SAT, ii_SAT);

    auto iabs = [](int v) { return v < 0 ? -v : v; };
    std::array<int, 1024> DEV_R{}, DEV_G{}, DEV_B{};
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            int idx = y * 32 + x;
            int a4 = 1;
            int m4r = box_sum32(ii_R, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m4g = box_sum32(ii_G, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m4b = box_sum32(ii_B, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            DEV_R[idx] = iabs(R[idx] - m4r);
            DEV_G[idx] = iabs(G[idx] - m4g);
            DEV_B[idx] = iabs(B[idx] - m4b);
        }
    }
    std::array<int, 33 * 33> ii_DR{}, ii_DG{}, ii_DB{};
    build_integral32(DEV_R, ii_DR);
    build_integral32(DEV_G, ii_DG);
    build_integral32(DEV_B, ii_DB);

    static constexpr int th4[4] = {64, 112, 160, 208};

    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            int idx = y * 32 + x;
            int8_t* dst = out.pixel_ptr(y, x);
            int a4 = 1, a8 = 1;
            int m4_r = box_sum32(ii_R, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m4_g = box_sum32(ii_G, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m4_b = box_sum32(ii_B, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m8_r = box_sum32(ii_R, y - 4, x - 4, y + 3, x + 3, a8) / a8;
            int m8_g = box_sum32(ii_G, y - 4, x - 4, y + 3, x + 3, a8) / a8;
            int m8_b = box_sum32(ii_B, y - 4, x - 4, y + 3, x + 3, a8) / a8;

            // Ch 0..11: 4x4 pooled 4-level RGB thermometers (crisp deadzone -> ~40% Kleene zeros!)
            for (int t = 0; t < 4; ++t) {
                dst[t]     = ternarize(m4_r - th4[t], 22);
                dst[4 + t] = ternarize(m4_g - th4[t], 22);
                dst[8 + t] = ternarize(m4_b - th4[t], 22);
            }

            // Ch 12..20: 4x4 & 8x8 Adaptive RGB + Otsu RGB silhouettes
            dst[12] = ternarize(m4_r - mean_R, 22);
            dst[13] = ternarize(m4_g - mean_G, 22);
            dst[14] = ternarize(m4_b - mean_B, 22);
            dst[15] = ternarize(m8_r - mean_R, 18);
            dst[16] = ternarize(m8_g - mean_G, 18);
            dst[17] = ternarize(m8_b - mean_B, 18);
            dst[18] = ternarize(m4_r - otsu_R, 18);
            dst[19] = ternarize(m4_g - otsu_G, 18);
            dst[20] = ternarize(m4_b - otsu_B, 18);

            // Ch 21..32: 4x4 & 8x8 pooled Color Opponents (fine + strong)
            int m4_rg = box_sum32(ii_RG, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m4_by = box_sum32(ii_BY, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m4_gm = box_sum32(ii_GM, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m8_rg = box_sum32(ii_RG, y - 4, x - 4, y + 3, x + 3, a8) / a8;
            int m8_by = box_sum32(ii_BY, y - 4, x - 4, y + 3, x + 3, a8) / a8;
            int m8_gm = box_sum32(ii_GM, y - 4, x - 4, y + 3, x + 3, a8) / a8;

            dst[21] = ternarize(m4_rg, 12);
            dst[22] = ternarize(m4_rg, 34);
            dst[23] = ternarize(m4_by, 20);
            dst[24] = ternarize(m4_by, 58);
            dst[25] = ternarize(m4_gm, 18);
            dst[26] = ternarize(m4_gm, 50);

            dst[27] = ternarize(m8_rg, 10);
            dst[28] = ternarize(m8_rg, 28);
            dst[29] = ternarize(m8_by, 18);
            dst[30] = ternarize(m8_by, 50);
            dst[31] = ternarize(m8_gm, 16);
            dst[32] = ternarize(m8_gm, 44);

            // Ch 33..38: Multi-Scale Chromatic Center-Surround (4x4 vs 8x8 foreground-background pop!)
            dst[33] = ternarize(m4_rg - m8_rg, 8);
            dst[34] = ternarize(m4_by - m8_by, 14);
            dst[35] = ternarize(m4_gm - m8_gm, 12);
            dst[36] = ternarize(m4_r - m8_r, 12);
            dst[37] = ternarize(m4_g - m8_g, 12);
            dst[38] = ternarize(m4_b - m8_b, 12);

            // Ch 39..41: 4x4 & 8x8 Saturation
            int m4_sat = box_sum32(ii_SAT, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m8_sat = box_sum32(ii_SAT, y - 4, x - 4, y + 3, x + 3, a8) / a8;
            dst[39] = ternarize(m4_sat - 44, 16);
            dst[40] = ternarize(m4_sat - 88, 22);
            dst[41] = ternarize(m8_sat - 44, 16);

            // Ch 42..47: Local pixel-vs-4x4 contrast + 4x4 pooled chromatic texture variance!
            dst[42] = ternarize(R[idx] - m4_r, 12);
            dst[43] = ternarize(G[idx] - m4_g, 12);
            dst[44] = ternarize(B[idx] - m4_b, 12);
            int d4r = box_sum32(ii_DR, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int d4g = box_sum32(ii_DG, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int d4b = box_sum32(ii_DB, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            dst[45] = ternarize(d4r - 18, 9);
            dst[46] = ternarize(d4g - 18, 9);
            dst[47] = ternarize(d4b - 18, 9);
        }
    }
}

// Modality 4: HOG_COLOR (64ch pure-integer — Joint 32ch HOG + 32ch Multi-Scale 4x4/8x8 Pooled Color-Opponent Histograms!)
//   Ch  0..31: Exact 32ch Pure-Integer HOG + Curvature (the 73.78% color-invariant shape engine!)
//   Ch 32..63: 32ch Shift-Invariant 4x4 & 8x8 Pooled Color-Opponent, Adaptive RGB, Saturation, Center-Surround & Chromatic Gradients!
inline void encode_hog_color_64(const Image32& img, TernaryMap& out) {
    TernaryMap hog32;
    encode_hog_shape_32(img, hog32);
    out.resize(32, 32, 64);

    std::array<int, 1024> R{}, G{}, B{}, Y{}, RG{}, BY{}, GM{}, SAT{};
    int sum_R = 0, sum_G = 0, sum_B = 0;
    for (int i = 0; i < 1024; ++i) {
        int r = img.px[i];
        int g = img.px[1024 + i];
        int b = img.px[2048 + i];
        R[i] = r; G[i] = g; B[i] = b;
        Y[i] = (r + 2 * g + b) >> 2;
        sum_R += r; sum_G += g; sum_B += b;
        RG[i] = r - g;
        BY[i] = 2 * b - r - g;
        GM[i] = 2 * g - r - b;
        SAT[i] = std::max({r, g, b}) - std::min({r, g, b});
    }
    int mean_R = sum_R >> 10;
    int mean_G = sum_G >> 10;
    int mean_B = sum_B >> 10;

    auto clamp32 = [](int v) { return v < 0 ? 0 : (v >= 32 ? 31 : v); };
    std::array<int, 1024> DRGX{}, DRGY{}, DBYX{}, DBYY{};
    for (int y = 0; y < 32; ++y) {
        int ym = clamp32(y - 1), yp = clamp32(y + 1);
        for (int x = 0; x < 32; ++x) {
            int xm = clamp32(x - 1), xp = clamp32(x + 1);
            int idx = y * 32 + x;
            DRGX[idx] = RG[y * 32 + xp] - RG[y * 32 + xm];
            DRGY[idx] = RG[yp * 32 + x] - RG[ym * 32 + x];
            DBYX[idx] = BY[y * 32 + xp] - BY[y * 32 + xm];
            DBYY[idx] = BY[yp * 32 + x] - BY[ym * 32 + x];
        }
    }

    std::array<int, 33 * 33> ii_R{}, ii_G{}, ii_B{}, ii_Y{}, ii_RG{}, ii_BY{}, ii_GM{}, ii_SAT{};
    std::array<int, 33 * 33> ii_DRGX{}, ii_DRGY{}, ii_DBYX{}, ii_DBYY{};
    build_integral32(R, ii_R); build_integral32(G, ii_G); build_integral32(B, ii_B); build_integral32(Y, ii_Y);
    build_integral32(RG, ii_RG); build_integral32(BY, ii_BY); build_integral32(GM, ii_GM); build_integral32(SAT, ii_SAT);
    build_integral32(DRGX, ii_DRGX); build_integral32(DRGY, ii_DRGY);
    build_integral32(DBYX, ii_DBYX); build_integral32(DBYY, ii_DBYY);

    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            const int8_t* hsrc = hog32.pixel_ptr(y, x);
            int8_t* dst = out.pixel_ptr(y, x);
            for (int c = 0; c < 32; ++c) dst[c] = hsrc[c];

            int a4 = 1, a8 = 1;
            int m4_rg = box_sum32(ii_RG, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m4_by = box_sum32(ii_BY, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m4_gm = box_sum32(ii_GM, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m8_rg = box_sum32(ii_RG, y - 4, x - 4, y + 3, x + 3, a8) / a8;
            int m8_by = box_sum32(ii_BY, y - 4, x - 4, y + 3, x + 3, a8) / a8;
            int m8_gm = box_sum32(ii_GM, y - 4, x - 4, y + 3, x + 3, a8) / a8;

            // Ch 32..37: 4x4 pooled color opponents (fine + strong)
            dst[32] = ternarize(m4_rg, 12);
            dst[33] = ternarize(m4_rg, 34);
            dst[34] = ternarize(m4_by, 20);
            dst[35] = ternarize(m4_by, 58);
            dst[36] = ternarize(m4_gm, 18);
            dst[37] = ternarize(m4_gm, 50);

            // Ch 38..43: 8x8 pooled color opponents (fine + strong)
            dst[38] = ternarize(m8_rg, 10);
            dst[39] = ternarize(m8_rg, 28);
            dst[40] = ternarize(m8_by, 18);
            dst[41] = ternarize(m8_by, 50);
            dst[42] = ternarize(m8_gm, 16);
            dst[43] = ternarize(m8_gm, 44);

            // Ch 44..49: 4x4 pooled Adaptive RGB + Absolute RGB
            int m4_r = box_sum32(ii_R, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m4_g = box_sum32(ii_G, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m4_b = box_sum32(ii_B, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            dst[44] = ternarize(m4_r - mean_R, 22);
            dst[45] = ternarize(m4_g - mean_G, 22);
            dst[46] = ternarize(m4_b - mean_B, 22);
            dst[47] = ternarize(m4_r - 128, 30);
            dst[48] = ternarize(m4_g - 128, 30);
            dst[49] = ternarize(m4_b - 128, 30);

            // Ch 50..52: 4x4 & 8x8 pooled Saturation
            int m4_sat = box_sum32(ii_SAT, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m8_sat = box_sum32(ii_SAT, y - 4, x - 4, y + 3, x + 3, a8) / a8;
            dst[50] = ternarize(m4_sat - 44, 16);
            dst[51] = ternarize(m8_sat - 44, 16);
            dst[52] = ternarize(m4_sat - 90, 22);

            // Ch 53..56: 4x4 vs 8x8 Chromatic & Luminance Center-Surround
            int m4_y = box_sum32(ii_Y, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int m8_y = box_sum32(ii_Y, y - 4, x - 4, y + 3, x + 3, a8) / a8;
            dst[53] = ternarize(m4_rg - m8_rg, 8);
            dst[54] = ternarize(m4_by - m8_by, 14);
            dst[55] = ternarize(m4_gm - m8_gm, 12);
            dst[56] = ternarize(m4_y  - m8_y,  12);

            // Ch 57..60: 4x4 pooled signed Chromatic-Opponent gradients
            int g4_rgx = box_sum32(ii_DRGX, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int g4_rgy = box_sum32(ii_DRGY, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int g4_byx = box_sum32(ii_DBYX, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            int g4_byy = box_sum32(ii_DBYY, y - 2, x - 2, y + 1, x + 1, a4) / a4;
            dst[57] = ternarize(g4_rgx, 5);
            dst[58] = ternarize(g4_rgy, 5);
            dst[59] = ternarize(g4_byx, 9);
            dst[60] = ternarize(g4_byy, 9);

            // Ch 61..63: 4x4 pooled Luminance 3-level thermometer
            dst[61] = ternarize(m4_y - 72,  22);
            dst[62] = ternarize(m4_y - 128, 26);
            dst[63] = ternarize(m4_y - 184, 22);
        }
    }
}

// Modality 5: SIGNED_HOG (48ch pure-integer — Signed 0..360° Multi-Scale HOG (3x3/6x6/12x12) + Chromatic-Gradient HOG + 6x6 Color!)
//   Ch  0..7 : 3x3 fine cell SIGNED 0..360° 8-bin orientation HOG (polarity-sensitive!)
//   Ch  8..15: 6x6 medium cell SIGNED 0..360° 8-bin orientation HOG
//   Ch 16..23: 12x12 macro cell SIGNED 0..360° 8-bin orientation HOG (whole-object silhouette!)
//   Ch 24..31: 4x4 cell 4-bin Chromatic-Opponent HOG (RG 4-orient + BY 4-orient)
//   Ch 32..39: 8x8 cell 4-bin Chromatic-Opponent HOG (RG 4-orient + BY 4-orient)
//   Ch 40..47: 6x6 regional Color-Opponent, Saturation & Adaptive RGB/Y
inline void encode_signed_hog_48(const Image32& img, TernaryMap& out) {
    out.resize(32, 32, 48);
    std::array<int, 1024> R{}, G{}, B{}, Y{}, RG{}, BY{}, GM{}, SAT{};
    int sum_R = 0, sum_G = 0, sum_B = 0, sum_Y = 0;
    for (int i = 0; i < 1024; ++i) {
        int r = img.px[i];
        int g = img.px[1024 + i];
        int b = img.px[2048 + i];
        R[i] = r; G[i] = g; B[i] = b;
        Y[i] = (r + 2 * g + b) >> 2;
        sum_R += r; sum_G += g; sum_B += b; sum_Y += Y[i];
        RG[i] = r - g;
        BY[i] = 2 * b - r - g;
        GM[i] = 2 * g - r - b;
        SAT[i] = std::max({r, g, b}) - std::min({r, g, b});
    }
    int mean_R = sum_R >> 10, mean_G = sum_G >> 10, mean_B = sum_B >> 10, mean_Y = sum_Y >> 10;

    auto clamp32 = [](int v) { return v < 0 ? 0 : (v >= 32 ? 31 : v); };
    auto iabs = [](int v) { return v < 0 ? -v : v; };

    std::array<std::array<int, 1024>, 8> ES{}; // 8 SIGNED 45° bins covering [0°, 360°)
    std::array<std::array<int, 1024>, 4> ERG{}, EBY{}; // 4 unsigned chromatic gradient orientation bins

    for (int y = 0; y < 32; ++y) {
        int ym = clamp32(y - 1), yp = clamp32(y + 1);
        for (int x = 0; x < 32; ++x) {
            int xm = clamp32(x - 1), xp = clamp32(x + 1);
            int idx = y * 32 + x;

            // Max-RGB signed gradient (preserves exact 0..360° direction!)
            int gxr = R[y * 32 + xp] - R[y * 32 + xm], gyr = R[yp * 32 + x] - R[ym * 32 + x];
            int gxg = G[y * 32 + xp] - G[y * 32 + xm], gyg = G[yp * 32 + x] - G[ym * 32 + x];
            int gxb = B[y * 32 + xp] - B[y * 32 + xm], gyb = B[yp * 32 + x] - B[ym * 32 + x];
            int gx = gxr, gy = gyr, mag = iabs(gxr) + iabs(gyr);
            int mg = iabs(gxg) + iabs(gyg); if (mg > mag) { gx = gxg; gy = gyg; mag = mg; }
            int mb = iabs(gxb) + iabs(gyb); if (mb > mag) { gx = gxb; gy = gyb; mag = mb; }

            if (mag >= 6) {
                // Exact pure-integer 8-sector signed angle in [0..7]: tan(22.5°)=53/128, tan(67.5°)=309/128
                int ax = iabs(gx), ay = iabs(gy);
                int sbin = 0;
                if (ay * 128 <= ax * 53) {
                    sbin = (gx >= 0) ? 0 : 4; // 0° or 180°
                } else if (ay * 128 >= ax * 309) {
                    sbin = (gy >= 0) ? 2 : 6; // 90° or 270°
                } else if (gx >= 0 && gy >= 0) {
                    sbin = 1; // 45°
                } else if (gx < 0 && gy >= 0) {
                    sbin = 3; // 135°
                } else if (gx < 0 && gy < 0) {
                    sbin = 5; // 225°
                } else {
                    sbin = 7; // 315°
                }
                ES[sbin][idx] += 3 * mag;
                ES[(sbin + 1) & 7][idx] += mag;
                ES[(sbin + 7) & 7][idx] += mag;
            }

            // Chromatic-Opponent 4-orientation HOG on RG and BY
            auto vote_chroma4 = [&](const std::array<int, 1024>& ch, std::array<std::array<int, 1024>, 4>& dstE, int min_m) {
                int cgx = ch[y * 32 + xp] - ch[y * 32 + xm];
                int cgy = ch[yp * 32 + x] - ch[ym * 32 + x];
                int ax = iabs(cgx), ay = iabs(cgy);
                int cm = ax + ay;
                if (cm < min_m) return;
                int b4 = 0;
                if (ay * 128 <= ax * 53) b4 = 0;
                else if (ay * 128 >= ax * 309) b4 = 2;
                else b4 = ((cgx ^ cgy) >= 0) ? 1 : 3;
                dstE[b4][idx] += 2 * cm;
                dstE[(b4 + 1) & 3][idx] += cm;
                dstE[(b4 + 3) & 3][idx] += cm;
            };
            vote_chroma4(RG, ERG, 6);
            vote_chroma4(BY, EBY, 10);
        }
    }

    std::array<std::array<int, 33 * 33>, 8> IIS{};
    for (int b = 0; b < 8; ++b) build_integral32(ES[b], IIS[b]);
    std::array<std::array<int, 33 * 33>, 4> IIRG{}, IIBY{};
    for (int b = 0; b < 4; ++b) {
        build_integral32(ERG[b], IIRG[b]);
        build_integral32(EBY[b], IIBY[b]);
    }
    std::array<int, 33 * 33> ii_R{}, ii_G{}, ii_B{}, ii_Y{}, ii_RG{}, ii_BY{}, ii_GM{}, ii_SAT{};
    build_integral32(R, ii_R); build_integral32(G, ii_G); build_integral32(B, ii_B); build_integral32(Y, ii_Y);
    build_integral32(RG, ii_RG); build_integral32(BY, ii_BY); build_integral32(GM, ii_GM); build_integral32(SAT, ii_SAT);

    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            int8_t* dst = out.pixel_ptr(y, x);

            // Helper for 8-bin signed HOG cell normalization
            auto emit_hog8 = [&](int r_lo, int r_hi, int ref_area, int min_e, int out_off) {
                int c[8], tot = 0, area = 1;
                for (int b = 0; b < 8; ++b) {
                    c[b] = box_sum32(IIS[b], y - r_lo, x - r_lo, y + r_hi, x + r_hi, area);
                    tot += c[b];
                }
                int tot_norm = (tot * ref_area) / std::max(1, area);
                if (tot_norm < min_e) {
                    for (int b = 0; b < 8; ++b) dst[out_off + b] = 0;
                } else {
                    for (int b = 0; b < 8; ++b) {
                        if (c[b] * 10 > tot * 2) dst[out_off + b] = 1;
                        else if (c[b] * 16 < tot) dst[out_off + b] = -1;
                        else dst[out_off + b] = 0;
                    }
                }
            };
            emit_hog8(1, 1, 9,   280,  0);  // Ch  0..7 : 3x3 fine signed HOG
            emit_hog8(3, 2, 36,  1100, 8);  // Ch  8..15: 6x6 medium signed HOG
            emit_hog8(6, 5, 144, 4200, 16); // Ch 16..23: 12x12 macro signed HOG

            // Helper for 4-bin chromatic HOG cell normalization
            auto emit_chog4 = [&](const std::array<std::array<int, 33 * 33>, 4>& ii4,
                                  int r_lo, int r_hi, int ref_area, int min_e, int out_off) {
                int c[4], tot = 0, area = 1;
                for (int b = 0; b < 4; ++b) {
                    c[b] = box_sum32(ii4[b], y - r_lo, x - r_lo, y + r_hi, x + r_hi, area);
                    tot += c[b];
                }
                int tot_norm = (tot * ref_area) / std::max(1, area);
                if (tot_norm < min_e) {
                    for (int b = 0; b < 4; ++b) dst[out_off + b] = 0;
                } else {
                    for (int b = 0; b < 4; ++b) {
                        if (c[b] * 10 > tot * 3) dst[out_off + b] = 1;      // > 30% of 4-bin energy
                        else if (c[b] * 10 < tot * 2) dst[out_off + b] = -1; // < 20% of 4-bin energy
                        else dst[out_off + b] = 0;
                    }
                }
            };
            emit_chog4(IIRG, 2, 1, 16, 260,  24); // Ch 24..27: 4x4 RG chromatic HOG
            emit_chog4(IIBY, 2, 1, 16, 440,  28); // Ch 28..31: 4x4 BY chromatic HOG
            emit_chog4(IIRG, 4, 3, 64, 1000, 32); // Ch 32..35: 8x8 RG chromatic HOG
            emit_chog4(IIBY, 4, 3, 64, 1700, 36); // Ch 36..39: 8x8 BY chromatic HOG

            // Ch 40..47: 6x6 regional Color-Opponent, Saturation & Adaptive RGB/Y
            int a6 = 1;
            int m6_rg  = box_sum32(ii_RG,  y - 3, x - 3, y + 2, x + 2, a6) / a6;
            int m6_by  = box_sum32(ii_BY,  y - 3, x - 3, y + 2, x + 2, a6) / a6;
            int m6_gm  = box_sum32(ii_GM,  y - 3, x - 3, y + 2, x + 2, a6) / a6;
            int m6_sat = box_sum32(ii_SAT, y - 3, x - 3, y + 2, x + 2, a6) / a6;
            int m6_y   = box_sum32(ii_Y,   y - 3, x - 3, y + 2, x + 2, a6) / a6;
            int m6_r   = box_sum32(ii_R,   y - 3, x - 3, y + 2, x + 2, a6) / a6;
            int m6_g   = box_sum32(ii_G,   y - 3, x - 3, y + 2, x + 2, a6) / a6;
            int m6_b   = box_sum32(ii_B,   y - 3, x - 3, y + 2, x + 2, a6) / a6;

            dst[40] = ternarize(m6_rg, 12);
            dst[41] = ternarize(m6_by, 20);
            dst[42] = ternarize(m6_gm, 18);
            dst[43] = ternarize(m6_sat - 46, 16);
            dst[44] = ternarize(m6_y - mean_Y, 18);
            dst[45] = ternarize(m6_r - mean_R, 20);
            dst[46] = ternarize(m6_g - mean_G, 20);
            dst[47] = ternarize(m6_b - mean_B, 20);
        }
    }
}

inline void encode_vision_ternary(const Image32& img, TernaryMap& out, int num_channels = 96,
                                  VisionMode mode = VisionMode::FULL_96) {
    if (mode == VisionMode::HOG_SHAPE)     { encode_hog_shape_32(img, out); return; }
    if (mode == VisionMode::EDGE_ADAPTIVE) { encode_edge_adaptive_32(img, out); return; }
    if (mode == VisionMode::COLOR_THERM)   { encode_color_therm_48(img, out); return; }
    if (mode == VisionMode::HOG_COLOR)     { encode_hog_color_64(img, out); return; }
    if (mode == VisionMode::SIGNED_HOG)    { encode_signed_hog_48(img, out); return; }
    const int C_out = (num_channels >= 96) ? 96 : ((num_channels >= 64) ? 64 : 48);
    const bool v3 = (C_out >= 64);
    const bool v5 = (C_out >= 96);
    out.resize(32, 32, C_out);

    std::array<int, 1024> R{}, G{}, B{}, Y{}, RG{}, BY{}, RB{}, GM{}, SAT{};

    int sum_R = 0, sum_G = 0, sum_B = 0, sum_Y = 0;
    for (int i = 0; i < 1024; ++i) {
        int r = img.px[i];
        int g = img.px[1024 + i];
        int b = img.px[2048 + i];
        R[i] = r;
        G[i] = g;
        B[i] = b;
        int y = (r + 2 * g + b) >> 2;
        Y[i] = y;
        sum_R += r;
        sum_G += g;
        sum_B += b;
        sum_Y += y;
        RG[i] = r - g;
        BY[i] = 2 * b - r - g;
        RB[i] = r - b;
        GM[i] = 2 * g - r - b;
        int mx = std::max({r, g, b});
        int mn = std::min({r, g, b});
        SAT[i] = mx - mn;
    }
    int mean_R = sum_R >> 10;
    int mean_G = sum_G >> 10;
    int mean_B = sum_B >> 10;
    int mean_Y = sum_Y >> 10;

    auto clamp_coord = [](int v) {
        return v < 0 ? 0 : (v >= 32 ? 31 : v);
    };
    auto iabs = [](int v) { return v < 0 ? -v : v; };

    static constexpr int dr1[8] = {-1, -1, 0, 1, 1,  1,  0, -1};
    static constexpr int dc1[8] = { 0,  1, 1, 1, 0, -1, -1, -1};

    for (int y = 0; y < 32; ++y) {
        int ym = clamp_coord(y - 1), yp = clamp_coord(y + 1);
        int ym2 = clamp_coord(y - 2), yp2 = clamp_coord(y + 2);
        for (int x = 0; x < 32; ++x) {
            int xm = clamp_coord(x - 1), xp = clamp_coord(x + 1);
            int xm2 = clamp_coord(x - 2), xp2 = clamp_coord(x + 2);
            int idx = y * 32 + x;
            int yc = Y[idx];
            int8_t* dst = out.pixel_ptr(y, x);

            // Ch 0..7: Radius-1 LTP
            int rough_l1 = 0;
            for (int d = 0; d < 8; ++d) {
                int ny = clamp_coord(y + dr1[d]);
                int nx = clamp_coord(x + dc1[d]);
                int diff = yc - Y[ny * 32 + nx];
                dst[d] = ternarize(diff, 5);
                rough_l1 += iabs(diff);
            }

            // Ch 8..15: Radius-2 LTP
            int rough_r2 = 0;
            for (int d = 0; d < 8; ++d) {
                int ny = clamp_coord(y + 2 * dr1[d]);
                int nx = clamp_coord(x + 2 * dc1[d]);
                int diff = yc - Y[ny * 32 + nx];
                dst[8 + d] = ternarize(diff, 8);
                rough_r2 += iabs(diff);
            }

            // 3x3 neighborhood values for mean + Sobel + Laplacian + Hessian
            int y_tl = Y[ym * 32 + xm], y_tc = Y[ym * 32 + x], y_tr = Y[ym * 32 + xp];
            int y_ml = Y[y  * 32 + xm],                        y_mr = Y[y  * 32 + xp];
            int y_bl = Y[yp * 32 + xm], y_bc = Y[yp * 32 + x], y_br = Y[yp * 32 + xp];

            int m3 = (y_tl + y_tc + y_tr + y_ml + yc + y_mr + y_bl + y_bc + y_br) / 9;
            dst[16] = ternarize(yc - m3, 4);
            dst[17] = ternarize(yc - m3, 14);

            // Color opponents
            dst[18] = ternarize(RG[idx], 8);
            dst[19] = ternarize(RG[idx], 24);
            dst[20] = ternarize(BY[idx], 14);
            dst[21] = ternarize(BY[idx], 40);
            dst[22] = ternarize(RB[idx], 10);

            // Spatial color-opponent gradients
            int drg_x = RG[y * 32 + xp] - RG[y * 32 + xm];
            int drg_y = RG[yp * 32 + x] - RG[ym * 32 + x];
            int dby_x = BY[y * 32 + xp] - BY[y * 32 + xm];
            int dby_y = BY[yp * 32 + x] - BY[ym * 32 + x];
            dst[23] = ternarize(drg_x, 8);
            dst[24] = ternarize(drg_y, 8);
            dst[25] = ternarize(dby_x, 14);
            dst[26] = ternarize(dby_y, 14);

            // Luminance levels & relative brightness
            dst[27] = ternarize(yc - 128, 16);
            dst[28] = ternarize(yc - 128, 48);
            dst[29] = ternarize(yc - mean_Y, 16);

            // Saturation & 5x5 local contrast (also compute 5x5 chromatic means if v5)
            dst[30] = ternarize(SAT[idx] - 40, 14);

            int m5 = 0, m5_rg = 0, m5_by = 0, m5_gm = 0;
            for (int dy = -2; dy <= 2; ++dy) {
                int ny = clamp_coord(y + dy);
                int row_off = ny * 32;
                for (int dx = -2; dx <= 2; ++dx) {
                    int ni = row_off + clamp_coord(x + dx);
                    m5 += Y[ni];
                    if (v5) {
                        m5_rg += RG[ni];
                        m5_by += BY[ni];
                        m5_gm += GM[ni];
                    }
                }
            }
            m5 /= 25;
            dst[31] = ternarize(yc - m5, 10);

            // Ch 32..39: Oriented 3x3 pure-integer Sobel edges (Gx, Gy, G+45, G-45)
            int gx  = (y_tr + 2 * y_mr + y_br) - (y_tl + 2 * y_ml + y_bl);
            int gy  = (y_bl + 2 * y_bc + y_br) - (y_tl + 2 * y_tc + y_tr);
            int gp45 = (y_tc + 2 * y_tr + y_mr) - (y_ml + 2 * y_bl + y_bc);
            int gm45 = (y_mr + 2 * y_br + y_bc) - (y_ml + 2 * y_tl + y_tc);

            dst[32] = ternarize(gx, 24);
            dst[33] = ternarize(gy, 24);
            dst[34] = ternarize(gp45, 24);
            dst[35] = ternarize(gm45, 24);
            dst[36] = ternarize(gx, 64);
            dst[37] = ternarize(gy, 64);
            dst[38] = ternarize(gp45, 64);
            dst[39] = ternarize(gm45, 64);

            // Ch 40..41: Local texture energy / roughness
            dst[40] = ternarize(rough_l1 - 80, 28);
            dst[41] = ternarize(rough_l1 - 160, 40);

            // Ch 42..47: Multi-level RGB color thresholds
            dst[42] = ternarize(R[idx] - 96, 18);
            dst[43] = ternarize(R[idx] - 160, 18);
            dst[44] = ternarize(G[idx] - 96, 18);
            dst[45] = ternarize(G[idx] - 160, 18);
            dst[46] = ternarize(B[idx] - 96, 18);
            dst[47] = ternarize(B[idx] - 160, 18);

            if (!v3) continue;

            // Ch 48..51: Polarity-invariant edge orientation & edge magnitude
            int agx = iabs(gx), agy = iabs(gy);
            int agp = iabs(gp45), agm = iabs(gm45);
            dst[48] = ternarize(agx - agy, 16);
            dst[49] = ternarize(agp - agm, 16);
            dst[50] = ternarize((agx + agy) - 64, 24);
            dst[51] = ternarize((agx + agy) - 140, 36);

            // Ch 52..53: 3x3 Laplacian & DoG center-surround (eyes, beaks, spots, corners!)
            int lap = 4 * yc - (y_tc + y_bc + y_ml + y_mr);
            dst[52] = ternarize(lap, 12);
            dst[53] = ternarize(m3 - m5, 5);

            // Ch 54..56: Illumination-normalized RGB
            dst[54] = ternarize(R[idx] - mean_R, 18);
            dst[55] = ternarize(G[idx] - mean_G, 18);
            dst[56] = ternarize(B[idx] - mean_B, 18);

            // Ch 57..58: Green-vs-Magenta opponent (foliage/grass/frog vs fur/skin/brick)
            dst[57] = ternarize(GM[idx], 18);
            dst[58] = ternarize(GM[idx], 44);

            // Ch 59..60: Local 3x3 chromatic contrast
            int m3_rg = (RG[ym * 32 + xm] + RG[ym * 32 + x] + RG[ym * 32 + xp] +
                         RG[y  * 32 + xm] + RG[idx]         + RG[y  * 32 + xp] +
                         RG[yp * 32 + xm] + RG[yp * 32 + x] + RG[yp * 32 + xp]) / 9;
            int m3_by = (BY[ym * 32 + xm] + BY[ym * 32 + x] + BY[ym * 32 + xp] +
                         BY[y  * 32 + xm] + BY[idx]         + BY[y  * 32 + xp] +
                         BY[yp * 32 + xm] + BY[yp * 32 + x] + BY[yp * 32 + xp]) / 9;
            dst[59] = ternarize(RG[idx] - m3_rg, 6);
            dst[60] = ternarize(BY[idx] - m3_by, 10);

            // Ch 61: Chromatic edge strength (catches camouflaged animals!)
            int chroma_edge = iabs(drg_x) + iabs(drg_y) + iabs(dby_x) + iabs(dby_y);
            dst[61] = ternarize(chroma_edge - 48, 20);

            // Ch 62..63: Coarse 5x5 horizontal & vertical luminance gradients
            int g5_x = (Y[ym * 32 + xp2] + Y[y * 32 + xp2] + Y[yp * 32 + xp2]) -
                       (Y[ym * 32 + xm2] + Y[y * 32 + xm2] + Y[yp * 32 + xm2]);
            int g5_y = (Y[yp2 * 32 + xm] + Y[yp2 * 32 + x] + Y[yp2 * 32 + xp]) -
                       (Y[ym2 * 32 + xm] + Y[ym2 * 32 + x] + Y[ym2 * 32 + xp]);
            dst[62] = ternarize(g5_x, 36);
            dst[63] = ternarize(g5_y, 36);

            if (!v5) continue;

            // Ch 64..67: Coarse 5x5 diagonal gradients, coarse orientation dominance & magnitude
            int g5_p45 = (Y[ym2 * 32 + xp] + Y[ym2 * 32 + xp2] + Y[ym * 32 + xp2]) -
                         (Y[yp  * 32 + xm2] + Y[yp2 * 32 + xm2] + Y[yp2 * 32 + xm]);
            int g5_m45 = (Y[yp  * 32 + xp2] + Y[yp2 * 32 + xp2] + Y[yp2 * 32 + xp]) -
                         (Y[ym2 * 32 + xm] + Y[ym2 * 32 + xm2] + Y[ym * 32 + xm2]);
            dst[64] = ternarize(g5_p45, 36);
            dst[65] = ternarize(g5_m45, 36);
            dst[66] = ternarize(iabs(g5_x) - iabs(g5_y), 20);
            dst[67] = ternarize((iabs(g5_x) + iabs(g5_y)) - 80, 32);

            // Ch 68..71: Second-derivative Hessian ridge/curvature detectors (whiskers, legs, beaks, roof lines!)
            int d2x = y_ml + y_mr - 2 * yc;
            int d2y = y_tc + y_bc - 2 * yc;
            int d2p = y_bl + y_tr - 2 * yc;
            int d2m = y_tl + y_br - 2 * yc;
            dst[68] = ternarize(d2x, 10);
            dst[69] = ternarize(d2y, 10);
            dst[70] = ternarize(d2p, 12);
            dst[71] = ternarize(d2m, 12);

            // Ch 72..75: Apex / Ear-Tip & Corner detectors (cat triangular ears vs dog rounded snout/floppy ears!)
            int apex_up   = (2 * yc + y_bl + y_br) - (2 * y_tc + y_tl + y_tr); // Upward pointed wedge
            int apex_down = (2 * yc + y_tl + y_tr) - (2 * y_bc + y_bl + y_br); // Downward wedge / snout
            int corner_e  = (iabs(d2x) + iabs(d2y)) - iabs(d2p - d2m);         // Junction / corner curvature
            int ring5     = (Y[ym2 * 32 + x] + Y[yp2 * 32 + x] + Y[y * 32 + xm2] + Y[y * 32 + xp2] +
                             Y[ym2 * 32 + xm2] + Y[ym2 * 32 + xp2] + Y[yp2 * 32 + xm2] + Y[yp2 * 32 + xp2]) >> 3;
            dst[72] = ternarize(apex_up, 24);
            dst[73] = ternarize(apex_down, 24);
            dst[74] = ternarize(corner_e - 16, 12);
            dst[75] = ternarize(yc - ring5, 10);

            // Ch 76..83: 4-level fine thermometer RGB & Y shading (fur shading, dark noses, bright metal!)
            dst[76] = ternarize(yc - 64, 16);
            dst[77] = ternarize(yc - 192, 16);
            dst[78] = ternarize(R[idx] - 56, 16);
            dst[79] = ternarize(R[idx] - 200, 16);
            dst[80] = ternarize(G[idx] - 56, 16);
            dst[81] = ternarize(G[idx] - 200, 16);
            dst[82] = ternarize(B[idx] - 56, 16);
            dst[83] = ternarize(B[idx] - 200, 16);

            // Ch 84..85: High saturation & radius-2 fur/feather roughness
            dst[84] = ternarize(SAT[idx] - 80, 18);
            dst[85] = ternarize(rough_r2 - 140, 40);

            // Ch 86..89: 5x5 chromatic center-surround & warm-vs-global-luminance
            dst[86] = ternarize(RG[idx] - (m5_rg / 25), 8);
            dst[87] = ternarize(BY[idx] - (m5_by / 25), 14);
            dst[88] = ternarize(GM[idx] - (m5_gm / 25), 12);
            dst[89] = ternarize(R[idx] - mean_Y, 20);

            // Ch 90..91: Chromatic edge orientation dominance
            dst[90] = ternarize(iabs(drg_x) - iabs(drg_y), 8);
            dst[91] = ternarize(iabs(dby_x) - iabs(dby_y), 12);

            // Ch 92..95: Spatial layout (row3 sky/mid/ground + radial center) + fine part features (dark eye/nose blob + diag/cardinal)!
            dst[92] = (y < 11) ? -1 : ((y >= 21) ? 1 : 0);       // Top/Mid/Bot vertical layout (sky vs water, ears vs paws!)
            int dyc = y - 16;
            int dxc = x - 16;
            int r2 = dyc * dyc + dxc * dxc;
            dst[93] = (r2 <= 81) ? 1 : ((r2 >= 180) ? -1 : 0);   // Center foreground vs background border!
            dst[94] = ternarize((m5 - yc) - 14, 12);             // Dark center blob vs surround (cat pupils, dog nose, bird eye!)
            dst[95] = ternarize((agp + agm) - (agx + agy), 20);  // Diagonal vs cardinal edge dominance (pointy ears vs boxy trucks!)
        }
    }
}

} // namespace dttm
