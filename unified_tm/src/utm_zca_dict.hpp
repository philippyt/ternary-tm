#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <iostream>
#include <omp.h>
#include <vector>
#include "utm_rng.hpp"
#include "utm_tensor.hpp"
#include "utm_zca.hpp"

namespace utm {

// Pure-Integer AVX2 ZCA-Whitened Patch Dictionary Encoder (Coates & Ng style in Kleene Ternary!).
//
// Pipeline (100% fit on training split ONLY; 100% pure integer AVX2 at inference):
//   1. Extract P x P x C patches with pure-integer Local Contrast Normalization (LCN).
//   2. Offline fit ZCA whitening matrix W_zca = U (Lambda + eps*I)^(-1/2) U^T on training patches.
//   3. Learn M diverse local patch prototypes via spherical k-means in ZCA-whitened space.
//      Optionally ternarize each prototype to {-1, 0, +1}^D_ac (pure ternary whitened patch rules!).
//   4. Fold f_m = W_zca^T * d_m into int16 fixed-point kernels F_q10[M * D_pad] so inference is
//      ONE single AVX2 _mm256_madd_epi16 pass per pixel!
//   5. Polarity-split (+ / -) half-wave Kleene ternarization (+1 strong, 0 Kleene unknown, -1 absent)
//      + exact Kleene 2x2 OR-pooling (max in {-1, 0, +1}) -> 16x16 x (2*M + DC) TernaryMap,
//      PLUS graded 2x2/4x4 spatial pyramid counts for the Layer-1 Skip connection!
struct ZCADictionaryEncoder {
    int P = 4;             // Patch size (4 -> 4x4x3 = 48; 6 -> 6x6x3 = 108)
    int C_img = 3;
    int D_ac = 48;
    int D_pad = 48;
    int M_atoms = 128;     // Number of learned ZCA patch prototypes -> 2*M_atoms polarity-split channels
    int n_dc = 16;         // Local + context DC color/luma/saturation Kleene channels
    int C_out = 272;       // 2*M_atoms + n_dc
    bool ternary_atoms = true; // If true, prototypes d_m are quantized to {-1, 0, +1}^D_ac before folding W_zca!
    int var_eps = 100;

    // Folded int16 kernels F_q10[M_atoms * D_pad]: F_m = W_zca^T * d_m, scaled so std(F_m . z_q8 >> 10) == 256 (Q8)
    std::vector<int16_t> F_q10;
    // Calibrated per-polarity Kleene thresholds in Q8 (1 sigma = 256)
    int tau_lo_q8 = 128;   // ~0.50 sigma (below -> -1 absent)
    int tau_hi_q8 = 320;   // ~1.25 sigma (above -> +1 strong match; in between -> 0 Kleene unknown)

    void fit(const std::vector<Image>& imgs, const std::vector<int>& train_indices,
             int patch_sz, int num_atoms, bool tern_atoms, double eps_zca,
             int t_lo_q8, int t_hi_q8, FastRNG& rng) {
        P = patch_sz;
        C_img = imgs[train_indices[0]].C;
        D_ac = P * P * C_img;
        D_pad = (D_ac + 15) & ~15;
        M_atoms = num_atoms;
        ternary_atoms = tern_atoms;
        n_dc = (C_img >= 3) ? 16 : 8;
        C_out = 2 * M_atoms + n_dc;
        tau_lo_q8 = t_lo_q8;
        tau_hi_q8 = t_hi_q8;

        const int n_tr = static_cast<int>(train_indices.size());
        const int half_p = P / 2;
        const int n_samples = 160000;

        // 1. Sample LCN patches on training split ONLY
        std::vector<float> X(static_cast<size_t>(n_samples) * D_ac);
        std::vector<double> cov(static_cast<size_t>(D_ac) * D_ac, 0.0);
        std::vector<double> zbuf(D_ac);

        for (int s = 0; s < n_samples; ++s) {
            const Image& im = imgs[train_indices[rng.bounded(static_cast<uint32_t>(n_tr))]];
            int cy = static_cast<int>(rng.bounded(static_cast<uint32_t>(im.H)));
            int cx = static_cast<int>(rng.bounded(static_cast<uint32_t>(im.W)));
            bool fl = (rng.next_u32() & 1U) != 0;
            double sum = 0.0;
            int idx = 0;
            for (int c = 0; c < C_img; ++c) {
                for (int dy = 0; dy < P; ++dy) {
                    int y = IntegerZCAWhitener::reflect_idx(cy + dy - half_p, im.H);
                    for (int dx = 0; dx < P; ++dx) {
                        int dxf = fl ? (P - 1 - dx) : dx;
                        int x = IntegerZCAWhitener::reflect_idx(cx + dxf - half_p, im.W);
                        double v = static_cast<double>(im.at(c, y, x));
                        zbuf[idx++] = v;
                        sum += v;
                    }
                }
            }
            double mu = sum / D_ac;
            double var = 0.0;
            for (int i = 0; i < D_ac; ++i) { double d = zbuf[i] - mu; zbuf[i] = d; var += d * d; }
            double inv_s = 1.0 / std::sqrt(var / D_ac + static_cast<double>(var_eps));
            float* xrow = X.data() + static_cast<size_t>(s) * D_ac;
            for (int i = 0; i < D_ac; ++i) {
                double zv = zbuf[i] * inv_s;
                zbuf[i] = zv;
                xrow[i] = static_cast<float>(zv);
            }
            for (int i = 0; i < D_ac; ++i) {
                double zi = zbuf[i];
                double* crow = cov.data() + static_cast<size_t>(i) * D_ac;
                for (int j = i; j < D_ac; ++j) crow[j] += zi * zbuf[j];
            }
        }
        const double inv_n = 1.0 / n_samples;
        for (int i = 0; i < D_ac; ++i) {
            for (int j = i; j < D_ac; ++j) {
                double v = cov[static_cast<size_t>(i) * D_ac + j] * inv_n;
                cov[static_cast<size_t>(i) * D_ac + j] = v;
                cov[static_cast<size_t>(j) * D_ac + i] = v;
            }
        }

        // 2. Exact Jacobi ZCA whitening matrix W_zca = V * diag(1/sqrt(eval + eps_zca)) * V^T
        std::vector<double> A = cov, V, evals;
        IntegerZCAWhitener::jacobi_eigen(D_ac, A, V, evals);
        std::vector<double> Wzca(static_cast<size_t>(D_ac) * D_ac, 0.0);
        std::vector<double> inv_e(D_ac);
        for (int k = 0; k < D_ac; ++k) inv_e[k] = 1.0 / std::sqrt(std::max(0.0, evals[k]) + eps_zca);
        for (int i = 0; i < D_ac; ++i) {
            for (int j = 0; j < D_ac; ++j) {
                double s = 0.0;
                for (int k = 0; k < D_ac; ++k)
                    s += V[static_cast<size_t>(i) * D_ac + k] * inv_e[k] * V[static_cast<size_t>(j) * D_ac + k];
                Wzca[static_cast<size_t>(i) * D_ac + j] = s;
            }
        }

        // 3. Whiten 80,000 patches for spherical k-means dictionary learning
        const int n_km = std::min(n_samples, 80000);
        std::vector<float> Wp(static_cast<size_t>(n_km) * D_ac);
        #pragma omp parallel for schedule(static)
        for (int s = 0; s < n_km; ++s) {
            const float* xr = X.data() + static_cast<size_t>(s) * D_ac;
            float* wr = Wp.data() + static_cast<size_t>(s) * D_ac;
            double n2 = 0.0;
            for (int i = 0; i < D_ac; ++i) {
                double acc = 0.0;
                const double* wzr = Wzca.data() + static_cast<size_t>(i) * D_ac;
                for (int j = 0; j < D_ac; ++j) acc += wzr[j] * xr[j];
                wr[i] = static_cast<float>(acc);
                n2 += acc * acc;
            }
            // Keep raw whitened patch (energy-weighted spherical k-means per Coates & Ng 2012!)
            (void)n2;
        }

        // Initialize M_atoms unit-norm centroids from random high-energy whitened patches
        std::vector<float> D_dict(static_cast<size_t>(M_atoms) * D_ac, 0.0f);
        for (int m = 0; m < M_atoms; ++m) {
            int best_s = 0;
            float best_e = -1.0f;
            for (int t = 0; t < 8; ++t) {
                int s = static_cast<int>(rng.bounded(static_cast<uint32_t>(n_km)));
                const float* wr = Wp.data() + static_cast<size_t>(s) * D_ac;
                float e = 0.0f;
                for (int j = 0; j < D_ac; ++j) e += wr[j] * wr[j];
                if (e > best_e) { best_e = e; best_s = s; }
            }
            const float* wr = Wp.data() + static_cast<size_t>(best_s) * D_ac;
            float inv_nrm = 1.0f / std::sqrt(std::max(1e-6f, best_e));
            for (int j = 0; j < D_ac; ++j) D_dict[static_cast<size_t>(m) * D_ac + j] = wr[j] * inv_nrm;
        }

        // 10 iterations of Coates & Ng (2012) spherical k-means (sign-invariant max |d . w|!)
        const int km_iters = 10;
        std::vector<double> new_D(static_cast<size_t>(M_atoms) * D_ac);
        std::vector<int> cnt(M_atoms);
        for (int it = 0; it < km_iters; ++it) {
            std::fill(new_D.begin(), new_D.end(), 0.0);
            std::fill(cnt.begin(), cnt.end(), 0);
            #pragma omp parallel
            {
                std::vector<double> lD(static_cast<size_t>(M_atoms) * D_ac, 0.0);
                std::vector<int> lc(M_atoms, 0);
                #pragma omp for schedule(static)
                for (int s = 0; s < n_km; ++s) {
                    const float* wr = Wp.data() + static_cast<size_t>(s) * D_ac;
                    int bm = 0;
                    float best_abs = -1.0f, best_dot = 0.0f;
                    for (int m = 0; m < M_atoms; ++m) {
                        const float* dr = D_dict.data() + static_cast<size_t>(m) * D_ac;
                        float dot = 0.0f;
                        for (int j = 0; j < D_ac; ++j) dot += dr[j] * wr[j];
                        float ad = std::abs(dot);
                        if (ad > best_abs) { best_abs = ad; best_dot = dot; bm = m; }
                    }
                    // Signed projection accumulation (Coates & Ng spherical k-means!)
                    double* dst = lD.data() + static_cast<size_t>(bm) * D_ac;
                    for (int j = 0; j < D_ac; ++j) dst[j] += static_cast<double>(best_dot) * wr[j];
                    ++lc[bm];
                }
                #pragma omp critical
                {
                    for (size_t i = 0; i < new_D.size(); ++i) new_D[i] += lD[i];
                    for (int m = 0; m < M_atoms; ++m) cnt[m] += lc[m];
                }
            }
            for (int m = 0; m < M_atoms; ++m) {
                double n2 = 0.0;
                double* sr = new_D.data() + static_cast<size_t>(m) * D_ac;
                for (int j = 0; j < D_ac; ++j) n2 += sr[j] * sr[j];
                if (cnt[m] == 0 || n2 < 1e-8) {
                    int s = static_cast<int>(rng.bounded(static_cast<uint32_t>(n_km)));
                    const float* wr = Wp.data() + static_cast<size_t>(s) * D_ac;
                    double en = 0.0;
                    for (int j = 0; j < D_ac; ++j) en += wr[j] * wr[j];
                    float inv_e2 = 1.0f / static_cast<float>(std::sqrt(std::max(1e-6, en)));
                    for (int j = 0; j < D_ac; ++j) D_dict[static_cast<size_t>(m) * D_ac + j] = wr[j] * inv_e2;
                } else {
                    float inv_e2 = 1.0f / static_cast<float>(std::sqrt(n2));
                    for (int j = 0; j < D_ac; ++j) D_dict[static_cast<size_t>(m) * D_ac + j] = static_cast<float>(sr[j]) * inv_e2;
                }
            }
        }

        // 4. Optional ternarization of prototypes d_m -> {-1, 0, +1}^D_ac, then fold F_m = W_zca^T * d_m -> int16 Q10!
        F_q10.assign(static_cast<size_t>(M_atoms) * D_pad, 0);
        std::vector<double> dm(D_ac), fm(D_ac);
        for (int m = 0; m < M_atoms; ++m) {
            const float* dr = D_dict.data() + static_cast<size_t>(m) * D_ac;
            if (ternary_atoms) {
                // Ternarize prototype in whitened space: keep |d_j| > 0.7 * mean(|d|) as ±1, rest 0 (Kleene ignore)
                double mabs = 0.0;
                for (int j = 0; j < D_ac; ++j) mabs += std::abs(dr[j]);
                double thr = 0.70 * (mabs / D_ac);
                for (int j = 0; j < D_ac; ++j) {
                    dm[j] = (dr[j] > thr) ? 1.0 : ((dr[j] < -thr) ? -1.0 : 0.0);
                }
            } else {
                for (int j = 0; j < D_ac; ++j) dm[j] = dr[j];
            }
            // Fold W_zca^T * dm (W_zca is symmetric)
            for (int i = 0; i < D_ac; ++i) {
                double s = 0.0;
                const double* wzr = Wzca.data() + static_cast<size_t>(i) * D_ac;
                for (int j = 0; j < D_ac; ++j) s += wzr[j] * dm[j];
                fm[i] = s;
            }
            // Normalize exact output variance on Sigma: var = fm^T * cov * fm -> std == 1.0 (256 in Q8)
            double var = 0.0;
            for (int i = 0; i < D_ac; ++i) {
                double cs = 0.0;
                const double* cr = cov.data() + static_cast<size_t>(i) * D_ac;
                for (int j = 0; j < D_ac; ++j) cs += cr[j] * fm[j];
                var += fm[i] * cs;
            }
            double scale = 1024.0 / std::sqrt(std::max(1e-8, var));
            for (int i = 0; i < D_ac; ++i) {
                F_q10[static_cast<size_t>(m) * D_pad + i] =
                    static_cast<int16_t>(std::clamp(std::round(fm[i] * scale), -16384.0, 16384.0));
            }
        }
        std::cout << "  [ZCA-Dict P=" << P << " M=" << M_atoms << " (" << (ternary_atoms ? "ternary-atoms" : "int16-atoms")
                  << ") -> C_out=" << C_out << " | tau_lo=" << tau_lo_q8 << " tau_hi=" << tau_hi_q8 << "]\n" << std::flush;
    }

    // Pure-integer AVX2 forward: encode 32x32 image -> graded 2x2 Kleene OR-pooled 16x16 x C_out TernaryMap
    // AND optionally accumulate 21-bin (4x4 + 2x2 + 1x1) graded integer skip counts for Layer-1 Skip!
    void encode_to_16x16(const Image& img, TernaryMap& out16,
                         std::vector<uint16_t>* skip_21bin_out = nullptr, int skip_grade_shift = 6) const {
        const int H = img.H, W = img.W;
        const int H2 = H / 2, W2 = W / 2;
        const int half_p = P / 2;
        out16.resize(H2, W2, C_out);

        const int n_rect = 2 * M_atoms;
        if (skip_21bin_out) skip_21bin_out->assign(static_cast<size_t>(n_rect) * 21, 0);

        // Precompute 2D prefix sums for fast O(1) DC color/tone boxes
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

        // Pre-normalize all 4 LCN patches inside each 2x2 cell, then stream F_q10 linearly from L1!
        alignas(32) int16_t z4[4][128];
        int raw[128];

        for (int by = 0; by < H2; ++by) {
            const int gy4 = std::min(3, (by * 4) / H2);
            const int gy2 = std::min(1, (by * 2) / H2);
            for (int bx = 0; bx < W2; ++bx) {
                const int gx4 = std::min(3, (bx * 4) / W2);
                const int gx2 = std::min(1, (bx * 2) / W2);
                const int b4 = gy4 * 4 + gx4;
                const int b2 = 16 + gy2 * 2 + gx2;

                // Build the 4 LCN patches for the 2x2 cell
                for (int q = 0; q < 4; ++q) {
                    int cy = by * 2 + (q >> 1);
                    int cx = bx * 2 + (q & 1);
                    int ys[8], xs[8];
                    for (int d = 0; d < P; ++d) {
                        ys[d] = IntegerZCAWhitener::reflect_idx(cy + d - half_p, H);
                        xs[d] = IntegerZCAWhitener::reflect_idx(cx + d - half_p, W);
                    }
                    int sum_all = 0, idx = 0;
                    for (int c = 0; c < C_img; ++c) {
                        const uint8_t* cb = img.px.data() + static_cast<size_t>(c) * H * W;
                        for (int dy = 0; dy < P; ++dy) {
                            const uint8_t* r = cb + static_cast<size_t>(ys[dy]) * W;
                            for (int dx = 0; dx < P; ++dx) { int v = r[xs[dx]]; raw[idx++] = v; sum_all += v; }
                        }
                    }
                    int mu = (sum_all + D_ac / 2) / D_ac;
                    uint32_t va = 0;
                    for (int i = 0; i < D_ac; ++i) { int d = raw[i] - mu; raw[i] = d; va += static_cast<uint32_t>(d * d); }
                    int invs = static_cast<int>(65536U / std::max<uint32_t>(1U, isqrt32(va / static_cast<uint32_t>(D_ac) + static_cast<uint32_t>(var_eps))));
                    for (int i = 0; i < D_ac; ++i) z4[q][i] = static_cast<int16_t>(std::clamp((raw[i] * invs) >> 8, -1024, 1024));
                    for (int i = D_ac; i < D_pad; ++i) z4[q][i] = 0;
                }

                // Stream all M_atoms kernels against the 4 L1-resident patches -> exact Kleene 2x2 OR-pool!
                int8_t* dst = out16.pixel_ptr(by, bx);
                for (int m = 0; m < M_atoms; ++m) {
                    const int16_t* fm = F_q10.data() + static_cast<size_t>(m) * D_pad;
                    int w0 = WhitenedDenseEncoder::dot_i16_avx2(z4[0], fm, D_pad) >> 10;
                    int w1 = WhitenedDenseEncoder::dot_i16_avx2(z4[1], fm, D_pad) >> 10;
                    int w2 = WhitenedDenseEncoder::dot_i16_avx2(z4[2], fm, D_pad) >> 10;
                    int w3 = WhitenedDenseEncoder::dot_i16_avx2(z4[3], fm, D_pad) >> 10;

                    // Max positive-phase & max negative-phase across the 2x2 block == exact Kleene 2x2 OR!
                    int mx_p = std::max({w0, w1, w2, w3});
                    int mx_n = std::max({-w0, -w1, -w2, -w3});
                    dst[2 * m]     = (mx_p > tau_hi_q8) ? int8_t{1} : ((mx_p < tau_lo_q8) ? int8_t{-1} : int8_t{0});
                    dst[2 * m + 1] = (mx_n > tau_hi_q8) ? int8_t{1} : ((mx_n < tau_lo_q8) ? int8_t{-1} : int8_t{0});

                    if (skip_21bin_out) {
                        // Graded triangle activation (pure integer!) for 21-bin Layer-1 Skip
                        int gp = (mx_p > tau_lo_q8) ? std::min(16, (mx_p - tau_lo_q8) >> skip_grade_shift) : 0;
                        int gn = (mx_n > tau_lo_q8) ? std::min(16, (mx_n - tau_lo_q8) >> skip_grade_shift) : 0;
                        if (gp > 0) {
                            uint16_t* sp = skip_21bin_out->data() + static_cast<size_t>(2 * m) * 21;
                            sp[b4] = static_cast<uint16_t>(sp[b4] + gp);
                            sp[b2] = static_cast<uint16_t>(sp[b2] + gp);
                            sp[20] = static_cast<uint16_t>(sp[20] + gp);
                        }
                        if (gn > 0) {
                            uint16_t* sn = skip_21bin_out->data() + static_cast<size_t>(2 * m + 1) * 21;
                            sn[b4] = static_cast<uint16_t>(sn[b4] + gn);
                            sn[b2] = static_cast<uint16_t>(sn[b2] + gn);
                            sn[20] = static_cast<uint16_t>(sn[20] + gn);
                        }
                    }
                }

                // Append DC color/luma/saturation/contrast Kleene thermometers at center of 2x2 cell
                int cy = by * 2, cx = bx * 2;
                int ch = n_rect;
                if (C_img >= 3) {
                    int r3 = box_mean(0, cy - 1, cx - 1, cy + 2, cx + 2);
                    int g3 = box_mean(1, cy - 1, cx - 1, cy + 2, cx + 2);
                    int b3 = box_mean(2, cy - 1, cx - 1, cy + 2, cx + 2);
                    int r7 = box_mean(0, cy - 3, cx - 3, cy + 4, cx + 4);
                    int g7 = box_mean(1, cy - 3, cx - 3, cy + 4, cx + 4);
                    int b7 = box_mean(2, cy - 3, cx - 3, cy + 4, cx + 4);
                    int L3 = (r3 + 2 * g3 + b3) >> 2, L7 = (r7 + 2 * g7 + b7) >> 2;
                    int RG3 = r3 - g3, RG7 = r7 - g7;
                    int BY3 = ((r3 + g3) >> 1) - b3, BY7 = ((r7 + g7) >> 1) - b7;
                    int sat3 = std::max({r3, g3, b3}) - std::min({r3, g3, b3});
                    dst[ch++] = dual_trit(L3, 85, 18);
                    dst[ch++] = dual_trit(L3, 155, 18);
                    dst[ch++] = dual_trit(RG3, -18, 10);
                    dst[ch++] = dual_trit(RG3, +18, 10);
                    dst[ch++] = dual_trit(BY3, -22, 12);
                    dst[ch++] = dual_trit(BY3, +22, 12);
                    dst[ch++] = dual_trit(sat3, 32, 10);
                    dst[ch++] = dual_trit(sat3, 84, 12);
                    dst[ch++] = dual_trit(L7, 118, 20);
                    dst[ch++] = dual_trit(RG7, 0, 12);
                    dst[ch++] = dual_trit(BY7, 0, 14);
                    dst[ch++] = dual_trit(L3 - L7, +14, 6);
                    dst[ch++] = dual_trit(L3 - L7, -14, 6);
                    dst[ch++] = dual_trit(RG3 - RG7, 0, 8);
                    dst[ch++] = dual_trit(BY3 - BY7, 0, 10);
                    dst[ch++] = dual_trit(std::abs(L3 - L7), 18, 6);
                } else {
                    int L3 = box_mean(0, cy - 1, cx - 1, cy + 2, cx + 2);
                    int L7 = box_mean(0, cy - 3, cx - 3, cy + 4, cx + 4);
                    dst[ch++] = dual_trit(L3, 48, 16); dst[ch++] = dual_trit(L3, 104, 16);
                    dst[ch++] = dual_trit(L3, 160, 16); dst[ch++] = dual_trit(L3, 212, 16);
                    dst[ch++] = dual_trit(L7, 90, 18); dst[ch++] = dual_trit(L7, 165, 18);
                    dst[ch++] = dual_trit(L3 - L7, +12, 6); dst[ch++] = dual_trit(L3 - L7, -12, 6);
                }
            }
        }
    }

    // Exact Kleene 2x2 OR-pooling from 16x16 -> 8x8 (rectified atom channels use Kleene OR = max!)
    void pool_16_to_8(const TernaryMap& in16, TernaryMap& out8) const {
        const int oH = std::max(1, in16.H / 2), oW = std::max(1, in16.W / 2);
        const int n_rect = 2 * M_atoms;
        out8.resize(oH, oW, C_out);
        for (int by = 0; by < oH; ++by) {
            int y0 = by * 2, y1 = std::min(in16.H - 1, y0 + 1);
            for (int bx = 0; bx < oW; ++bx) {
                int x0 = bx * 2, x1 = std::min(in16.W - 1, x0 + 1);
                const int8_t* p00 = in16.pixel_ptr(y0, x0);
                const int8_t* p01 = in16.pixel_ptr(y0, x1);
                const int8_t* p10 = in16.pixel_ptr(y1, x0);
                const int8_t* p11 = in16.pixel_ptr(y1, x1);
                int8_t* dst = out8.pixel_ptr(by, bx);
                for (int c = 0; c < n_rect; ++c) dst[c] = std::max({p00[c], p01[c], p10[c], p11[c]});
                for (int c = n_rect; c < C_out; ++c) {
                    int s = p00[c] + p01[c] + p10[c] + p11[c];
                    dst[c] = (s >= 1) ? int8_t{1} : ((s <= -1) ? int8_t{-1} : int8_t{0});
                }
            }
        }
    }

    size_t compact_inference_bytes() const {
        return F_q10.size() * sizeof(int16_t);
    }
};

} // namespace utm
