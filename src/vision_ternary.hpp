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
inline void encode_vision_ternary(const Image32& img, TernaryMap& out, int num_channels = 96) {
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
