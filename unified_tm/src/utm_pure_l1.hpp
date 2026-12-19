#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <vector>
#include "utm_clause_bank.hpp"
#include "utm_rng.hpp"
#include "utm_tensor.hpp"
#include "utm_zca.hpp"

namespace utm {

// Exact Pixel-Space ZCA Whitening Preprocessor (FIXED preprocessing from train statistics ONLY).
// ZERO k-means, ZERO PCA eigen-filter truncation: applies full symmetric ZCA W_zca = U (Lambda+eps)^(-1/2) U^T
// back into RGB pixel space and extracts the center-pixel whitened RGB + opponent values at 3x3 and 5x5 scales,
// polarity-split into non-canceling Kleene trits (+1 / 0 / -1) + fixed DC color/luma/contrast thermometers.
struct PureZCAPixelEncoder {
    int C_img = 3;
    int C_out = 64;
    int n_rect_half = 24; // 24 rectified whitened channels per half (48 total) + 16 DC (8 per half)
    int var_eps = 100;
    int tau_lo_q8 = 32;
    int tau_hi_q8 = 175;
    int tau_hi2_q8 = 320; // Second stronger threshold (~1.25 sigma)

    // Center-pixel rows of exact 3x3x3 and 5x5x3 ZCA matrices (3 rows each -> whitened center R, G, B!)
    int D3 = 27, D3_pad = 32;
    int D5 = 75, D5_pad = 80;
    std::vector<int16_t> C3_q10; // [3 * D3_pad]
    std::vector<int16_t> C5_q10; // [3 * D5_pad]

    static void fit_center_zca(const std::vector<Image>& imgs, const std::vector<int>& train_indices,
                               int P, int C_img, int var_eps, double eps_zca,
                               std::vector<int16_t>& C_q10, int& D_out, int& D_pad, FastRNG& rng) {
        D_out = P * P * C_img;
        D_pad = (D_out + 15) & ~15;
        const int n_tr = static_cast<int>(train_indices.size());
        const int half_p = P / 2;
        const int n_samples = 180000;

        std::vector<double> cov(static_cast<size_t>(D_out) * D_out, 0.0);
        std::vector<double> zbuf(D_out);
        for (int s = 0; s < n_samples; ++s) {
            const Image& im = imgs[train_indices[rng.bounded(static_cast<uint32_t>(n_tr))]];
            int cy = static_cast<int>(rng.bounded(static_cast<uint32_t>(im.H)));
            int cx = static_cast<int>(rng.bounded(static_cast<uint32_t>(im.W)));
            double sum = 0.0;
            int idx = 0;
            for (int c = 0; c < C_img; ++c) {
                for (int dy = 0; dy < P; ++dy) {
                    int y = IntegerZCAWhitener::reflect_idx(cy + dy - half_p, im.H);
                    for (int dx = 0; dx < P; ++dx) {
                        int x = IntegerZCAWhitener::reflect_idx(cx + dx - half_p, im.W);
                        double v = static_cast<double>(im.at(c, y, x));
                        zbuf[idx++] = v;
                        sum += v;
                    }
                }
            }
            double mu = sum / D_out;
            double var = 0.0;
            for (int i = 0; i < D_out; ++i) { double d = zbuf[i] - mu; zbuf[i] = d; var += d * d; }
            double inv_s = 1.0 / std::sqrt(var / D_out + static_cast<double>(var_eps));
            for (int i = 0; i < D_out; ++i) zbuf[i] *= inv_s;
            for (int i = 0; i < D_out; ++i) {
                double zi = zbuf[i];
                double* cr = cov.data() + static_cast<size_t>(i) * D_out;
                for (int j = i; j < D_out; ++j) cr[j] += zi * zbuf[j];
            }
        }
        const double inv_n = 1.0 / n_samples;
        for (int i = 0; i < D_out; ++i) {
            for (int j = i; j < D_out; ++j) {
                double v = cov[static_cast<size_t>(i) * D_out + j] * inv_n;
                cov[static_cast<size_t>(i) * D_out + j] = v;
                cov[static_cast<size_t>(j) * D_out + i] = v;
            }
        }
        std::vector<double> A = cov, V, evals;
        IntegerZCAWhitener::jacobi_eigen(D_out, A, V, evals);
        std::vector<double> inv_e(D_out);
        for (int k = 0; k < D_out; ++k) inv_e[k] = 1.0 / std::sqrt(std::max(0.0, evals[k]) + eps_zca);

        // Extract exact ZCA rows corresponding to center pixel (half_p, half_p) for each color channel c
        C_q10.assign(static_cast<size_t>(std::max(1, C_img)) * D_pad, 0);
        const int center_off = half_p * P + half_p;
        for (int c = 0; c < C_img; ++c) {
            int row_idx = c * (P * P) + center_off;
            std::vector<double> wrow(D_out, 0.0);
            for (int j = 0; j < D_out; ++j) {
                double s = 0.0;
                for (int k = 0; k < D_out; ++k)
                    s += V[static_cast<size_t>(row_idx) * D_out + k] * inv_e[k] * V[static_cast<size_t>(j) * D_out + k];
                wrow[j] = s;
            }
            // Exact unit-variance normalization on Sigma
            double var = 0.0;
            for (int i = 0; i < D_out; ++i) {
                double cs = 0.0;
                for (int j = 0; j < D_out; ++j) cs += cov[static_cast<size_t>(i) * D_out + j] * wrow[j];
                var += wrow[i] * cs;
            }
            double scale = 1024.0 / std::sqrt(std::max(1e-8, var));
            for (int j = 0; j < D_out; ++j) {
                C_q10[static_cast<size_t>(c) * D_pad + j] =
                    static_cast<int16_t>(std::clamp(std::round(wrow[j] * scale), -16384.0, 16384.0));
            }
        }
    }

    void fit(const std::vector<Image>& imgs, const std::vector<int>& train_indices,
             double eps_zca, FastRNG& rng) {
        C_img = imgs[train_indices[0]].C;
        C_out = 64;
        fit_center_zca(imgs, train_indices, 3, C_img, var_eps, eps_zca, C3_q10, D3, D3_pad, rng);
        fit_center_zca(imgs, train_indices, 5, C_img, var_eps, eps_zca, C5_q10, D5, D5_pad, rng);
    }

    // Encode 32x32x3 -> 32x32x64 pure pixel-space ZCA-whitened ternary map (zero PCA, zero k-means, zero HOG)
    void encode(const Image& img, TernaryMap& out) const {
        const int H = img.H, W = img.W;
        out.resize(H, W, C_out);

        std::vector<int> ii_c[3];
        const int iw = W + 1;
        for (int c = 0; c < std::min(3, C_img); ++c) {
            ii_c[c].assign(static_cast<size_t>(H + 1) * iw, 0);
            const uint8_t* src = img.px.data() + static_cast<size_t>(c) * H * W;
            for (int y = 0; y < H; ++y) {
                int racc = 0;
                for (int x = 0; x < W; ++x) {
                    racc += src[y * W + x];
                    ii_c[c][(y + 1) * iw + (x + 1)] = ii_c[c][y * iw + (x + 1)] + racc;
                }
            }
        }
        auto box_mean = [&](int c, int y0, int x0, int y1, int x1) -> int {
            y0 = std::max(0, y0); x0 = std::max(0, x0);
            y1 = std::min(H - 1, y1); x1 = std::min(W - 1, x1);
            int area = (y1 - y0 + 1) * (x1 - x0 + 1);
            int s = ii_c[c][(y1 + 1) * iw + (x1 + 1)] - ii_c[c][y0 * iw + (x1 + 1)]
                  - ii_c[c][(y1 + 1) * iw + x0]       + ii_c[c][y0 * iw + x0];
            return s / std::max(1, area);
        };
        auto dual_trit = [](int v, int thr, int band) -> int8_t {
            if (v > thr + band) return 1;
            if (v < thr - band) return -1;
            return 0;
        };
        auto emit_6_whitened = [&](int wR, int wG, int wB, int8_t* dst, int& ch) {
            int vals[6] = {
                wR, wG, wB,
                (wR + 2 * wG + wB) >> 2,
                (wR - wG) * 3 / 4,
                (((wR + wG) >> 1) - wB) * 3 / 4
            };
            for (int i = 0; i < 6; ++i) {
                int w = vals[i];
                // Level 1 (fine) polarity-split
                dst[ch++] = (w > tau_hi_q8)   ? int8_t{1} : ((w < tau_lo_q8)   ? int8_t{-1} : int8_t{0});
                dst[ch++] = (w < -tau_hi_q8)  ? int8_t{1} : ((w > -tau_lo_q8)  ? int8_t{-1} : int8_t{0});
                // Level 2 (strong) polarity-split
                dst[ch++] = (w > tau_hi2_q8)  ? int8_t{1} : ((w < tau_hi_q8)   ? int8_t{-1} : int8_t{0});
                dst[ch++] = (w < -tau_hi2_q8) ? int8_t{1} : ((w > -tau_hi_q8)  ? int8_t{-1} : int8_t{0});
            }
        };

        alignas(32) int16_t z3[32] = {}, z5[96] = {};
        int raw3[32], raw5[80];
        for (int cy = 0; cy < H; ++cy) {
            int y3[3] = {IntegerZCAWhitener::reflect_idx(cy - 1, H), cy, IntegerZCAWhitener::reflect_idx(cy + 1, H)};
            int y5[5];
            for (int d = 0; d < 5; ++d) y5[d] = IntegerZCAWhitener::reflect_idx(cy + d - 2, H);
            for (int cx = 0; cx < W; ++cx) {
                int x3[3] = {IntegerZCAWhitener::reflect_idx(cx - 1, W), cx, IntegerZCAWhitener::reflect_idx(cx + 1, W)};
                int x5[5];
                for (int d = 0; d < 5; ++d) x5[d] = IntegerZCAWhitener::reflect_idx(cx + d - 2, W);

                int sum3 = 0, idx3 = 0;
                for (int c = 0; c < C_img; ++c) {
                    const uint8_t* cb = img.px.data() + static_cast<size_t>(c) * H * W;
                    for (int dy = 0; dy < 3; ++dy) {
                        const uint8_t* r = cb + static_cast<size_t>(y3[dy]) * W;
                        for (int dx = 0; dx < 3; ++dx) { int v = r[x3[dx]]; raw3[idx3++] = v; sum3 += v; }
                    }
                }
                int mu3 = (sum3 + D3 / 2) / D3;
                uint32_t v3 = 0;
                for (int i = 0; i < D3; ++i) { int d = raw3[i] - mu3; raw3[i] = d; v3 += static_cast<uint32_t>(d * d); }
                int is3 = static_cast<int>(65536U / std::max<uint32_t>(1U, isqrt32(v3 / static_cast<uint32_t>(D3) + static_cast<uint32_t>(var_eps))));
                for (int i = 0; i < D3; ++i) z3[i] = static_cast<int16_t>(std::clamp((raw3[i] * is3) >> 8, -1024, 1024));

                int sum5 = 0, idx5 = 0;
                for (int c = 0; c < C_img; ++c) {
                    const uint8_t* cb = img.px.data() + static_cast<size_t>(c) * H * W;
                    for (int dy = 0; dy < 5; ++dy) {
                        const uint8_t* r = cb + static_cast<size_t>(y5[dy]) * W;
                        for (int dx = 0; dx < 5; ++dx) { int v = r[x5[dx]]; raw5[idx5++] = v; sum5 += v; }
                    }
                }
                int mu5 = (sum5 + D5 / 2) / D5;
                uint32_t v5 = 0;
                for (int i = 0; i < D5; ++i) { int d = raw5[i] - mu5; raw5[i] = d; v5 += static_cast<uint32_t>(d * d); }
                int is5 = static_cast<int>(65536U / std::max<uint32_t>(1U, isqrt32(v5 / static_cast<uint32_t>(D5) + static_cast<uint32_t>(var_eps))));
                for (int i = 0; i < D5; ++i) z5[i] = static_cast<int16_t>(std::clamp((raw5[i] * is5) >> 8, -1024, 1024));

                int wR3 = WhitenedDenseEncoder::dot_i16_avx2(z3, C3_q10.data() + 0 * D3_pad, D3_pad) >> 10;
                int wG3 = WhitenedDenseEncoder::dot_i16_avx2(z3, C3_q10.data() + 1 * D3_pad, D3_pad) >> 10;
                int wB3 = WhitenedDenseEncoder::dot_i16_avx2(z3, C3_q10.data() + 2 * D3_pad, D3_pad) >> 10;
                int wR5 = WhitenedDenseEncoder::dot_i16_avx2(z5, C5_q10.data() + 0 * D5_pad, D5_pad) >> 10;
                int wG5 = WhitenedDenseEncoder::dot_i16_avx2(z5, C5_q10.data() + 1 * D5_pad, D5_pad) >> 10;
                int wB5 = WhitenedDenseEncoder::dot_i16_avx2(z5, C5_q10.data() + 2 * D5_pad, D5_pad) >> 10;

                int8_t* dst = out.pixel_ptr(cy, cx);
                int ch = 0;
                emit_6_whitened(wR3, wG3, wB3, dst, ch); // 24 ch
                int r3 = box_mean(0, cy - 1, cx - 1, cy + 1, cx + 1);
                int g3 = box_mean(1, cy - 1, cx - 1, cy + 1, cx + 1);
                int b3 = box_mean(2, cy - 1, cx - 1, cy + 1, cx + 1);
                int L3 = (r3 + 2 * g3 + b3) >> 2, RG3 = r3 - g3, BY3 = ((r3 + g3) >> 1) - b3;
                int sat3 = std::max({r3, g3, b3}) - std::min({r3, g3, b3});
                dst[ch++] = dual_trit(L3, 85, 18);  dst[ch++] = dual_trit(L3, 155, 18);
                dst[ch++] = dual_trit(RG3, -18, 10); dst[ch++] = dual_trit(RG3, +18, 10);
                dst[ch++] = dual_trit(BY3, -22, 12); dst[ch++] = dual_trit(BY3, +22, 12);
                dst[ch++] = dual_trit(sat3, 32, 10); dst[ch++] = dual_trit(sat3, 84, 12);

                emit_6_whitened(wR5, wG5, wB5, dst, ch); // 24 ch
                int r7 = box_mean(0, cy - 3, cx - 3, cy + 3, cx + 3);
                int g7 = box_mean(1, cy - 3, cx - 3, cy + 3, cx + 3);
                int b7 = box_mean(2, cy - 3, cx - 3, cy + 3, cx + 3);
                int L7 = (r7 + 2 * g7 + b7) >> 2, RG7 = r7 - g7, BY7 = ((r7 + g7) >> 1) - b7;
                dst[ch++] = dual_trit(L7, 118, 20); dst[ch++] = dual_trit(RG7, 0, 12);
                dst[ch++] = dual_trit(BY7, 0, 14);  dst[ch++] = dual_trit(L3 - L7, +14, 6);
                dst[ch++] = dual_trit(L3 - L7, -14, 6); dst[ch++] = dual_trit(RG3 - RG7, 0, 8);
                dst[ch++] = dual_trit(BY3 - BY7, 0, 10); dst[ch++] = dual_trit(std::abs(L3 - L7), 18, 6);
            }
        }
    }

    void pool_2x2_kleene(const TernaryMap& in, TernaryMap& out) const {
        const int oH = std::max(1, in.H / 2), oW = std::max(1, in.W / 2);
        out.resize(oH, oW, C_out);
        for (int by = 0; by < oH; ++by) {
            int y0 = by * 2, y1 = std::min(in.H - 1, y0 + 1);
            for (int bx = 0; bx < oW; ++bx) {
                int x0 = bx * 2, x1 = std::min(in.W - 1, x0 + 1);
                const int8_t* p00 = in.pixel_ptr(y0, x0);
                const int8_t* p01 = in.pixel_ptr(y0, x1);
                const int8_t* p10 = in.pixel_ptr(y1, x0);
                const int8_t* p11 = in.pixel_ptr(y1, x1);
                int8_t* dst = out.pixel_ptr(by, bx);
                for (int c = 0; c < C_out; ++c) {
                    bool is_rect = (c < 24) || (c >= 32 && c < 56);
                    if (is_rect) dst[c] = std::max({p00[c], p01[c], p10[c], p11[c]});
                    else {
                        int s = p00[c] + p01[c] + p10[c] + p11[c];
                        dst[c] = (s >= 1) ? int8_t{1} : ((s <= -1) ? int8_t{-1} : int8_t{0});
                    }
                }
            }
        }
    }
};

// Upgraded Pure-Tsetlin Unsupervised Competitive Layer-1 Part Bank over ZCA-Whitened Ternary Patches!
// Enhancements over v1:
//   - Polarity-twin evaluation (+clause AND -clause on AC whitened trits -> 2*M rectified channels!)
//   - Configurable crisp literal budget (max_inc=12..16) + shift-tolerant mis_pen (1 or 2)
//   - Calibrated sparse +1 target (e.g. 12% +1, 38% Kleene unknown, 50% -1) strictly on train split
//   - Exact Kleene 2x2 OR-pooling + optional 16 DC color/luma/contrast channels
struct PureTMCompetitiveL1 {
    static constexpr int8_t INC_THRESH = 16;
    static constexpr int8_t MIN_STATE  = -64;
    static constexpr int8_t MAX_STATE  =  63;

    IntegerZCAWhitener zca;
    int M = 128;              // Learned TA clauses -> 2*M polarity-twin channels (if twin_pol) + 16 DC
    bool twin_pol = true;
    bool dual_tau = false;    // If true and zca.D_ac <= 64, encode 2*D_ac trits: fine (tau_q8) + strong (tau2_q8)!
    int tau2_q8 = 185;
    int mis_pen = 1;
    int max_inc_l1 = 14;
    int S_l1 = 16;
    int n_dc_map = 16;
    int C_out = 272;
    int D_feat = 48;          // Effective feature count (zca.D_tot or 2*zca.D_ac when dual_tau)
    int W64_feat = 1;         // 1 or 2 uint64_t words
    bool ac_only_mode = true;

    std::vector<int8_t> ta;        // [M * D_feat]
    std::vector<uint64_t> inc_pos; // [M * 2]
    std::vector<uint64_t> inc_neg; // [M * 2]
    std::vector<uint8_t> n_inc;    // [M]
    std::vector<int16_t> thr_lo_p, thr_hi_p; // [M] for positive twin
    std::vector<int16_t> thr_lo_n, thr_hi_n; // [M] for negative twin (AC flipped)

    uint64_t ac_mask[2] = {0ULL, 0ULL};
    uint64_t dc_mask[2] = {0ULL, 0ULL};

    inline void build_ac_dc_masks() {
        ac_mask[0] = ac_mask[1] = dc_mask[0] = dc_mask[1] = 0ULL;
        const int n_ac = dual_tau ? (2 * zca.D_ac) : zca.D_ac;
        for (int j = 0; j < n_ac; ++j) ac_mask[j >> 6] |= (1ULL << (j & 63));
        for (int j = n_ac; j < D_feat; ++j) dc_mask[j >> 6] |= (1ULL << (j & 63));
    }

    // Encode image into TernaryPatch128 grid (supports 1-level OR 2-level dual-tau whitened trits!)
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
        // Dual-tau exact ZCA patch encoding: bits [0..D_ac-1] at ±tau_q8, bits [D_ac..2*D_ac-1] at ±tau2_q8!
        const int H = img.H, W = img.W, C = img.C;
        const int P = zca.P, half_p = P / 2, D_ac = zca.D_ac, D_pad = zca.D_pad;
        out_grid.resize(static_cast<size_t>(H) * W);
        alignas(32) int16_t z_q8[128] = {};
        int raw[128];
        for (int cy = 0; cy < H; ++cy) {
            int ys[8];
            for (int dy = 0; dy < P; ++dy) ys[dy] = IntegerZCAWhitener::reflect_idx(cy + dy - half_p, H);
            for (int cx = 0; cx < W; ++cx) {
                int xs[8];
                for (int dx = 0; dx < P; ++dx) xs[dx] = IntegerZCAWhitener::reflect_idx(cx + dx - half_p, W);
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
                for (int j = 0; j < D_ac; ++j) {
                    int w_q8 = WhitenedDenseEncoder::dot_i16_avx2(z_q8, zca.W_q10.data() + static_cast<size_t>(j) * D_pad, D_pad) >> 10;
                    if (w_q8 > zca.tau_q8)        tp.pos[j >> 6] |= (1ULL << (j & 63));
                    else if (w_q8 < -zca.tau_q8)  tp.neg[j >> 6] |= (1ULL << (j & 63));
                    int j2 = D_ac + j;
                    if (w_q8 > tau2_q8)           tp.pos[j2 >> 6] |= (1ULL << (j2 & 63));
                    else if (w_q8 < -tau2_q8)     tp.neg[j2 >> 6] |= (1ULL << (j2 & 63));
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

    // Polarity-twin: flips AC whitened literals (detects opposite contrast polarity of same part!) while keeping DC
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

    void type2_update(int m, const TernaryPatch128& tp, bool flip_ac, FastRNG& rng) {
        const int D = D_feat;
        const int n_ac = dual_tau ? (2 * zca.D_ac) : zca.D_ac;
        int8_t* st = ta.data() + static_cast<size_t>(m) * D;
        int cur_inc = static_cast<int>(n_inc[m]);
        for (int j = 0; j < D; ++j) {
            int x = get_trit(tp, j);
            if (x == 0) continue;
            if (flip_ac && j < n_ac) x = -x;
            int s = static_cast<int>(st[j]);
            if (x > 0) {
                if (s >= INC_THRESH) {
                    if (rng.bounded(2U) == 0) st[j] = static_cast<int8_t>(s - 1);
                } else if (s > -INC_THRESH && cur_inc < max_inc_l1 && rng.bounded(static_cast<uint32_t>(S_l1)) == 0) {
                    int ns = s - 1; st[j] = static_cast<int8_t>(ns); if (ns <= -INC_THRESH) ++cur_inc;
                }
            } else {
                if (s <= -INC_THRESH) {
                    if (rng.bounded(2U) == 0) st[j] = static_cast<int8_t>(s + 1);
                } else if (s < INC_THRESH && cur_inc < max_inc_l1 && rng.bounded(static_cast<uint32_t>(S_l1)) == 0) {
                    int ns = s + 1; st[j] = static_cast<int8_t>(ns); if (ns >= INC_THRESH) ++cur_inc;
                }
            }
        }
        sync_clause(m);
    }

    int last_pos_pct = 15;
    int last_neg_pct = 47;

    // Re-calibrate per-channel 2x2 Kleene OR-pool thresholds strictly on train_indices (< 0.3s!)
    void recalibrate_thresholds(const std::vector<Image>& imgs, const std::vector<int>& train_indices,
                                int pos_pct, int neg_pct, FastRNG& rng) {
        last_pos_pct = pos_pct;
        last_neg_pct = neg_pct;
        const int n_tr = static_cast<int>(train_indices.size());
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
                if (max_b > min_b) {
                    if (vhi <= min_b - H_OFF) vhi = min_b - H_OFF + 1;
                    if (vhi <= vlo) {
                        if (vlo > min_b - H_OFF) vlo = vhi - 1;
                        else vhi = std::min(max_b - H_OFF, vlo + 1);
                    }
                }
                tlo[m] = static_cast<int16_t>(vlo); thi[m] = static_cast<int16_t>(vhi);
            }
        };
        calib_vec(hp, thr_lo_p, thr_hi_p);
        if (twin_pol) calib_vec(hn, thr_lo_n, thr_hi_n);
    }

    // Control C: Direct Supervised Pure-Tsetlin refinement of ZCA clauses on train class labels (NO L2 top-down!).
    // Trains a temporary 21-bin pure-Tsetlin ±1 readout over the 2*M ZCA channels and sends Type I/II directly to ZCA clauses.
    void fit_supervised_refine(const std::vector<Image>& imgs, const std::vector<int>& train_indices,
                               int num_classes, int n_epochs, int td_prob_den, FastRNG& rng) {
        constexpr int N_BINS = 21;
        const int n_ch = twin_pol ? (2 * M) : M;
        const int F = n_ch * N_BINS;
        const int C_PAD = (num_classes + 15) & ~15;
        std::vector<int16_t> W(static_cast<size_t>(F) * C_PAD, 0);
        std::vector<int32_t> bias(num_classes, 0);
        const int T_p = std::max(2000, F * 2);
        const uint32_t p_den = static_cast<uint32_t>(2 * T_p);
        const int n_tr = static_cast<int>(train_indices.size());
        std::vector<int> ord = train_indices;
        const bool fast_sym = ac_only_mode && (mis_pen == 1);

        std::vector<TernaryPatch128> pbuf;
        std::vector<uint8_t> bins(F);
        std::vector<int> best_score(n_ch), best_pix(n_ch), best_bin(n_ch);
        std::vector<int> sc(num_classes);

        for (int ep = 1; ep <= n_epochs; ++ep) {
            for (int i = n_tr - 1; i > 0; --i)
                std::swap(ord[i], ord[rng.bounded(static_cast<uint32_t>(i + 1))]);
            int ok = 0;
            for (int ii = 0; ii < n_tr; ++ii) {
                const Image& im = imgs[ord[ii]];
                const int tl = im.label;
                const int H = im.H, W_im = im.W, H2 = H / 2, W2 = W_im / 2;
                encode_patches(im, pbuf);
                std::fill(bins.begin(), bins.end(), uint8_t{0});
                std::fill(best_score.begin(), best_score.end(), -999999);
                std::fill(best_pix.begin(), best_pix.end(), 0);
                std::fill(best_bin.begin(), best_bin.end(), 20);

                for (int by = 0; by < H2; ++by) {
                    int y0 = by * 2, y1 = y0 + 1;
                    int gy4 = std::min(3, (by * 4) / H2), gy2 = std::min(1, (by * 2) / H2);
                    for (int bx = 0; bx < W2; ++bx) {
                        int x0 = bx * 2, x1 = x0 + 1;
                        int gx4 = std::min(3, (bx * 4) / W2), gx2 = std::min(1, (bx * 2) / W2);
                        int b4 = gy4 * 4 + gx4, b2 = 16 + gy2 * 2 + gx2;
                        int pix[4] = {y0 * W_im + x0, y0 * W_im + x1, y1 * W_im + x0, y1 * W_im + x1};
                        for (int m = 0; m < M; ++m) {
                            int s[4] = {eval_pos(m, pbuf[pix[0]]), eval_pos(m, pbuf[pix[1]]),
                                        eval_pos(m, pbuf[pix[2]]), eval_pos(m, pbuf[pix[3]])};
                            int ap = 0;
                            for (int q = 1; q < 4; ++q) if (s[q] > s[ap]) ap = q;
                            int cp = twin_pol ? (2 * m) : m;
                            if (s[ap] >= thr_hi_p[m]) {
                                uint8_t* br = bins.data() + static_cast<size_t>(cp) * N_BINS;
                                if (br[b4] < 16) ++br[b4];
                                if (br[b2] < 16) ++br[b2];
                                if (br[20] < 16) ++br[20];
                            }
                            if (s[ap] > best_score[cp]) { best_score[cp] = s[ap]; best_pix[cp] = pix[ap]; best_bin[cp] = b4; }
                            if (twin_pol) {
                                int sn[4];
                                if (fast_sym) { for (int q = 0; q < 4; ++q) sn[q] = -s[q]; }
                                else { for (int q = 0; q < 4; ++q) sn[q] = eval_neg_twin(m, pbuf[pix[q]]); }
                                int an = 0;
                                for (int q = 1; q < 4; ++q) if (sn[q] > sn[an]) an = q;
                                int cn = 2 * m + 1;
                                if (sn[an] >= thr_hi_n[m]) {
                                    uint8_t* br = bins.data() + static_cast<size_t>(cn) * N_BINS;
                                    if (br[b4] < 16) ++br[b4];
                                    if (br[b2] < 16) ++br[b2];
                                    if (br[20] < 16) ++br[20];
                                }
                                if (sn[an] > best_score[cn]) { best_score[cn] = sn[an]; best_pix[cn] = pix[an]; best_bin[cn] = b4; }
                            }
                        }
                    }
                }

                for (int y = 0; y < num_classes; ++y) sc[y] = bias[y];
                for (int f = 0; f < F; ++f) {
                    int a = bins[f];
                    if (a == 0) continue;
                    const int16_t* wr = W.data() + static_cast<size_t>(f) * C_PAD;
                    for (int y = 0; y < num_classes; ++y) sc[y] += a * wr[y];
                }
                int pred = 0;
                for (int y = 1; y < num_classes; ++y) if (sc[y] > sc[pred]) pred = y;
                if (pred == tl) ++ok;

                int hw = (tl + 1) % num_classes, hs = -2000000000;
                for (int y = 0; y < num_classes; ++y) if (y != tl && sc[y] > hs) { hs = sc[y]; hw = y; }
                int ny = (rng.bounded(4U) != 0) ? hw : static_cast<int>(rng.bounded(static_cast<uint32_t>(num_classes - 1)));
                if (ny >= tl && ny == tl) ny = (tl + 1) % num_classes;

                uint32_t pp = static_cast<uint32_t>(T_p - std::clamp(sc[tl], -T_p, T_p));
                uint32_t pn = static_cast<uint32_t>(T_p + std::clamp(sc[ny], -T_p, T_p));
                if (pp > 0) {
                    uint32_t th = (pp >= p_den) ? 0xFFFFFFFFU : static_cast<uint32_t>((static_cast<uint64_t>(pp) << 32) / p_den);
                    if (pp >= p_den || rng.next_u32() < th) bias[tl] += 1;
                    for (int f = 0; f < F; ++f) if (bins[f] && (pp >= p_den || rng.next_u32() < th)) {
                        int16_t& w = W[static_cast<size_t>(f) * C_PAD + tl];
                        if (w < 256) ++w;
                    }
                }
                if (pn > 0) {
                    uint32_t th = (pn >= p_den) ? 0xFFFFFFFFU : static_cast<uint32_t>((static_cast<uint64_t>(pn) << 32) / p_den);
                    if (pn >= p_den || rng.next_u32() < th) bias[ny] -= 1;
                    for (int f = 0; f < F; ++f) if (bins[f] && (pn >= p_den || rng.next_u32() < th)) {
                        int16_t& w = W[static_cast<size_t>(f) * C_PAD + ny];
                        if (w > -256) --w;
                    }
                }
                // After epoch 1 warmup of W, send direct class-label Type I/II TA feedback into ZCA clauses!
                if (ep >= 2) {
                    for (int m = 0; m < M; ++m) {
                        if (rng.bounded(static_cast<uint32_t>(std::max(1, td_prob_den * 4))) != 0) continue;
                        int best_c = twin_pol ? (2 * m) : m;
                        bool fl = false;
                        int w_tl = W[(static_cast<size_t>(best_c) * N_BINS + best_bin[best_c]) * C_PAD + tl]
                                 + W[(static_cast<size_t>(best_c) * N_BINS + 20) * C_PAD + tl];
                        int w_ny = W[(static_cast<size_t>(best_c) * N_BINS + best_bin[best_c]) * C_PAD + ny]
                                 + W[(static_cast<size_t>(best_c) * N_BINS + 20) * C_PAD + ny];
                        if (twin_pol) {
                            int cn = 2 * m + 1;
                            int w_tl_n = W[(static_cast<size_t>(cn) * N_BINS + best_bin[cn]) * C_PAD + tl]
                                       + W[(static_cast<size_t>(cn) * N_BINS + 20) * C_PAD + tl];
                            int w_ny_n = W[(static_cast<size_t>(cn) * N_BINS + best_bin[cn]) * C_PAD + ny]
                                       + W[(static_cast<size_t>(cn) * N_BINS + 20) * C_PAD + ny];
                            if (std::abs(w_tl_n - w_ny_n) > std::abs(w_tl - w_ny)) {
                                best_c = cn; fl = true; w_tl = w_tl_n; w_ny = w_ny_n;
                            }
                        }
                        if (w_tl > 4 && pp > 0 && rng.bounded(p_den) < pp)
                            type1_update(m, pbuf[best_pix[best_c]], fl, rng);
                        else if (w_ny > 4 && pn > 0 && rng.bounded(p_den) < pn)
                            type2_update(m, pbuf[best_pix[best_c]], fl, rng);
                    }
                }
            }
            if (ep >= 2) recalibrate_thresholds(imgs, train_indices, last_pos_pct, last_neg_pct, rng);
            double al = 0; for (int m = 0; m < M; ++m) al += n_inc[m];
            std::cout << "    [Control-C SupZCA Ep " << ep << "/" << n_epochs << "] tr="
                      << std::fixed << std::setprecision(2) << (100.0 * ok / n_tr)
                      << "% | avg_lits=" << std::setprecision(1) << (al / M) << "\n" << std::flush;
        }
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
        last_pos_pct = pos_pct;
        last_neg_pct = neg_pct;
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

        // Pool of whitened ternary patches from 2,500 train images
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

        // Greedy farthest-point seeding over high-density patches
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

        // Pure Competitive Tsetlin Automata Refinement (sign-invariant WTA if twin_pol!)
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

        // Calibrate per-channel 2x2 Kleene OR-pool thresholds strictly on 1,200 training images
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
        std::cout << "  [PureTM-L1 P=" << zca.P << " M=" << M << (twin_pol ? "x2" : "")
                  << (dual_tau ? " dualTau" : "") << " D=" << D_feat
                  << " -> C_out=" << C_out << "] avg_lits=" << std::fixed << std::setprecision(1) << (al / M)
                  << " mis=" << mis_pen << " tau=" << zca.tau_q8
                  << (dual_tau ? ("/" + std::to_string(tau2_q8)) : "") << "\n" << std::flush;
    }

    size_t compact_inference_bytes() const {
        // 2 bits per literal per clause (pos/neg bitmasks) + thresholds + ZCA matrix
        return static_cast<size_t>(M) * W64_feat * 16 + static_cast<size_t>(M) * (twin_pol ? 8 : 4)
             + zca.W_q10.size() * sizeof(int16_t);
    }

    void encode_to_16x16(const Image& img, std::vector<TernaryPatch128>& pbuf, TernaryMap& out16) const {
        encode_patches(img, pbuf);
        const int H = img.H, W = img.W, H2 = H / 2, W2 = W / 2;
        out16.resize(H2, W2, C_out);

        std::vector<int> ii_c[3];
        const int iw = W + 1;
        if (n_dc_map > 0) {
            for (int c = 0; c < std::min(3, img.C); ++c) {
                ii_c[c].assign(static_cast<size_t>(H + 1) * iw, 0);
                const uint8_t* src = img.px.data() + static_cast<size_t>(c) * H * W;
                for (int y = 0; y < H; ++y) {
                    int racc = 0;
                    for (int x = 0; x < W; ++x) { racc += src[y * W + x]; ii_c[c][(y + 1) * iw + (x + 1)] = ii_c[c][y * iw + (x + 1)] + racc; }
                }
            }
        }
        auto box_mean = [&](int c, int y0, int x0, int y1, int x1) -> int {
            y0 = std::max(0, y0); x0 = std::max(0, x0); y1 = std::min(H - 1, y1); x1 = std::min(W - 1, x1);
            int s = ii_c[c][(y1 + 1) * iw + (x1 + 1)] - ii_c[c][y0 * iw + (x1 + 1)]
                  - ii_c[c][(y1 + 1) * iw + x0]       + ii_c[c][y0 * iw + x0];
            return s / std::max(1, (y1 - y0 + 1) * (x1 - x0 + 1));
        };
        auto dual_trit = [](int v, int thr, int band) -> int8_t {
            return (v > thr + band) ? int8_t{1} : ((v < thr - band) ? int8_t{-1} : int8_t{0});
        };

        const int n_rect = twin_pol ? (2 * M) : M;
        const bool fast_sym = ac_only_mode && (mis_pen == 1);
        for (int by = 0; by < H2; ++by) {
            int y0 = by * 2, y1 = y0 + 1;
            for (int bx = 0; bx < W2; ++bx) {
                int x0 = bx * 2, x1 = x0 + 1;
                const TernaryPatch128 p00 = pbuf[static_cast<size_t>(y0) * W + x0];
                const TernaryPatch128 p01 = pbuf[static_cast<size_t>(y0) * W + x1];
                const TernaryPatch128 p10 = pbuf[static_cast<size_t>(y1) * W + x0];
                const TernaryPatch128 p11 = pbuf[static_cast<size_t>(y1) * W + x1];
                int8_t* dst = out16.pixel_ptr(by, bx);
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
                }
            }
        }
    }
};

// Mandatory Layer-1 Sanity Gate:
//   1. Audit trit balance (%-1, %0=Kleene unknown, %+1, plus per-channel min/max %+1) -> catches 98% "-1" collapse!
//   2. Fast 21-bin (4x4+2x2+1x1) Pure-Tsetlin ±1 Linear Probe strictly trained on train_indices -> evaluated on val_pool!
struct L1ProbeResult {
    double pct_neg = 0, pct_unk = 0, pct_pos = 0;
    double min_ch_pos = 0, max_ch_pos = 0;
    double probe_val_acc = 0;
};

template <typename EncodeFn>
L1ProbeResult run_l1_trit_and_linear_probe(const std::string& tag,
                                           const std::vector<Image>& tr_imgs, const std::vector<int>& train_indices,
                                           const std::vector<Image>& val_imgs, int num_classes,
                                           int C_map, EncodeFn&& encode_16x16_fn, int probe_epochs = 12) {
    constexpr int N_BINS = 21; // 16 (4x4) + 4 (2x2) + 1 (1x1)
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

    // Pure-Tsetlin ±1 Stochastic Linear Probe with equal-weight SWA (train split ONLY!)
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

    L1ProbeResult res;
    res.pct_neg = 100.0 * tot_n / tot_all;
    res.pct_unk = 100.0 * tot_u / tot_all;
    res.pct_pos = 100.0 * tot_p / tot_all;
    res.min_ch_pos = mn_p;
    res.max_ch_pos = mx_p;
    res.probe_val_acc = 100.0 * ok / std::max(1, n_va);
    std::cout << "  [PROBE " << tag << "] C=" << C_map
              << " | trits(-1/0/+1)=" << std::fixed << std::setprecision(1)
              << res.pct_neg << "%/" << res.pct_unk << "%/" << res.pct_pos
              << "% (ch +1 min/max=" << res.min_ch_pos << "%/" << res.max_ch_pos << "%)"
              << " | 21-bin TM-Linear-Probe VAL=" << std::setprecision(2) << res.probe_val_acc << "%\n" << std::flush;
    return res;
}

} // namespace utm
