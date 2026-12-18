#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <istream>
#include <ostream>
#include <vector>
#include "utm_rng.hpp"
#include "utm_tensor.hpp"

namespace utm {

// Exact pure-integer floor(sqrt(n)) for uint32_t (zero floating-point ops at inference!)
static inline uint32_t isqrt32(uint32_t n) {
    if (n == 0) return 0;
    uint32_t x = n;
    uint32_t y = (x + 1U) >> 1;
    while (y < x) {
        x = y;
        y = (x + n / x) >> 1;
    }
    return x;
}

// Bit-packed ternary patch (up to 128 trits: pos/neg bitmasks; 00 = Kleene unknown)
struct TernaryPatch128 {
    uint64_t pos[2] = {0ULL, 0ULL};
    uint64_t neg[2] = {0ULL, 0ULL};
};

// Pure-integer Local-Contrast-Normalized ZCA Patch Whitener + DC Color Ternarizer.
// Fit ONCE offline on the training split (zero val/test leakage); inference is 100% pure integer + AVX2.
struct IntegerZCAWhitener {
    int P = 4;          // Patch size (e.g. 4 -> 4x4x3 = 48 AC dims; 6 -> 6x6x3 = 108 AC dims)
    int C = 3;          // Image channels (3 for RGB, 1 for grayscale)
    int D_ac = 48;      // P * P * C
    int D_dc = 12;      // 12 ternary DC color/luma/saturation features (or 4 for grayscale)
    int D_tot = 60;     // D_ac + D_dc (<= 128)
    int D_pad = 48;     // Padded multiple of 16 for AVX2 _mm256_madd_epi16
    int W64 = 1;        // 1 if D_tot <= 64 else 2
    int var_eps = 100;  // Integer LCN variance floor (std >= 10 in [0..255] units)
    int tau_q8 = 115;   // Ternary dead-zone threshold in Q8 (1.0 sigma = 256 -> ~0.45 sigma)

    std::vector<int16_t> W_q10; // [D_ac * D_pad] quantized ZCA matrix (Q10 fixed-point)

    static inline int reflect_idx(int v, int n) {
        if (n <= 1) return 0;
        while (v < 0 || v >= n) {
            if (v < 0) v = -v;
            if (v >= n) v = 2 * n - 2 - v;
        }
        return v;
    }

    // Exact symmetric Jacobi eigendecomposition (small D_ac <= 108, zero external libs)
    static void jacobi_eigen(int n, std::vector<double>& A, std::vector<double>& V, std::vector<double>& evals) {
        V.assign(static_cast<size_t>(n) * n, 0.0);
        for (int i = 0; i < n; ++i) V[static_cast<size_t>(i) * n + i] = 1.0;

        const int max_sweeps = 60;
        for (int sw = 0; sw < max_sweeps; ++sw) {
            double max_off = 0.0;
            for (int p = 0; p < n; ++p) {
                for (int q = p + 1; q < n; ++q) {
                    double apq = A[static_cast<size_t>(p) * n + q];
                    double aabs = std::abs(apq);
                    if (aabs > max_off) max_off = aabs;
                    if (aabs < 1e-12) continue;

                    double app = A[static_cast<size_t>(p) * n + p];
                    double aqq = A[static_cast<size_t>(q) * n + q];
                    double tau = (aqq - app) / (2.0 * apq);
                    double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    double c = 1.0 / std::sqrt(1.0 + t * t);
                    double s = t * c;

                    A[static_cast<size_t>(p) * n + p] = app - t * apq;
                    A[static_cast<size_t>(q) * n + q] = aqq + t * apq;
                    A[static_cast<size_t>(p) * n + q] = 0.0;
                    A[static_cast<size_t>(q) * n + p] = 0.0;

                    for (int r = 0; r < n; ++r) {
                        if (r == p || r == q) continue;
                        double arp = A[static_cast<size_t>(r) * n + p];
                        double arq = A[static_cast<size_t>(r) * n + q];
                        double nrp = c * arp - s * arq;
                        double nrq = s * arp + c * arq;
                        A[static_cast<size_t>(r) * n + p] = nrp;
                        A[static_cast<size_t>(p) * n + r] = nrp;
                        A[static_cast<size_t>(r) * n + q] = nrq;
                        A[static_cast<size_t>(q) * n + r] = nrq;
                    }
                    for (int r = 0; r < n; ++r) {
                        double vrp = V[static_cast<size_t>(r) * n + p];
                        double vrq = V[static_cast<size_t>(r) * n + q];
                        V[static_cast<size_t>(r) * n + p] = c * vrp - s * vrq;
                        V[static_cast<size_t>(r) * n + q] = s * vrp + c * vrq;
                    }
                }
            }
            if (max_off < 1e-10) break;
        }
        evals.resize(n);
        for (int i = 0; i < n; ++i) evals[i] = A[static_cast<size_t>(i) * n + i];
    }

    // Fit ZCA whitening matrix strictly on training images (indices[0..n_train))
    void fit(const std::vector<Image>& imgs, const std::vector<int>& train_indices,
             int patch_sz, int num_samples, double eps_zca, int tau_q8_val, FastRNG& rng) {
        P = patch_sz;
        C = imgs[train_indices[0]].C;
        D_ac = P * P * C;
        D_dc = (C >= 3) ? 12 : 4;
        D_tot = D_ac + D_dc;
        D_pad = (D_ac + 15) & ~15;
        W64 = (D_tot <= 64) ? 1 : 2;
        tau_q8 = tau_q8_val;

        const int n_tr = static_cast<int>(train_indices.size());
        const int half_p = P / 2;
        std::vector<double> cov(static_cast<size_t>(D_ac) * D_ac, 0.0);
        std::vector<double> zbuf(D_ac);

        for (int s = 0; s < num_samples; ++s) {
            const Image& im = imgs[train_indices[rng.bounded(static_cast<uint32_t>(n_tr))]];
            int cy = static_cast<int>(rng.bounded(static_cast<uint32_t>(im.H)));
            int cx = static_cast<int>(rng.bounded(static_cast<uint32_t>(im.W)));
            bool do_flip = (rng.next_u32() & 1U) != 0;

            double sum = 0.0;
            int idx = 0;
            for (int c = 0; c < C; ++c) {
                for (int dy = 0; dy < P; ++dy) {
                    int y = reflect_idx(cy + dy - half_p, im.H);
                    for (int dx = 0; dx < P; ++dx) {
                        int dxf = do_flip ? (P - 1 - dx) : dx;
                        int x = reflect_idx(cx + dxf - half_p, im.W);
                        double v = static_cast<double>(im.at(c, y, x));
                        zbuf[idx++] = v;
                        sum += v;
                    }
                }
            }
            double mu = sum / D_ac;
            double var = 0.0;
            for (int i = 0; i < D_ac; ++i) {
                double d = zbuf[i] - mu;
                zbuf[i] = d;
                var += d * d;
            }
            double inv_s = 1.0 / std::sqrt(var / D_ac + static_cast<double>(var_eps));
            for (int i = 0; i < D_ac; ++i) zbuf[i] *= inv_s;

            for (int i = 0; i < D_ac; ++i) {
                double zi = zbuf[i];
                double* crow = cov.data() + static_cast<size_t>(i) * D_ac;
                for (int j = i; j < D_ac; ++j) crow[j] += zi * zbuf[j];
            }
        }
        const double inv_n = 1.0 / std::max(1, num_samples);
        for (int i = 0; i < D_ac; ++i) {
            for (int j = i; j < D_ac; ++j) {
                double v = cov[static_cast<size_t>(i) * D_ac + j] * inv_n;
                cov[static_cast<size_t>(i) * D_ac + j] = v;
                cov[static_cast<size_t>(j) * D_ac + i] = v;
            }
        }

        std::vector<double> A = cov, V, evals;
        jacobi_eigen(D_ac, A, V, evals);

        // W_zca = V * diag(1/sqrt(max(eval, 0) + eps_zca)) * V^T
        std::vector<double> Wf(static_cast<size_t>(D_ac) * D_ac, 0.0);
        std::vector<double> inv_e(D_ac);
        for (int k = 0; k < D_ac; ++k) inv_e[k] = 1.0 / std::sqrt(std::max(0.0, evals[k]) + eps_zca);
        for (int i = 0; i < D_ac; ++i) {
            for (int j = 0; j < D_ac; ++j) {
                double s = 0.0;
                for (int k = 0; k < D_ac; ++k) {
                    s += V[static_cast<size_t>(i) * D_ac + k] * inv_e[k] * V[static_cast<size_t>(j) * D_ac + k];
                }
                Wf[static_cast<size_t>(i) * D_ac + j] = s;
            }
        }

        // Normalize each output row to exact unit variance on covariance Sigma: var_i = (W * Sigma * W^T)_ii
        std::vector<double> WS(static_cast<size_t>(D_ac) * D_ac, 0.0);
        for (int i = 0; i < D_ac; ++i) {
            for (int j = 0; j < D_ac; ++j) {
                double s = 0.0;
                for (int k = 0; k < D_ac; ++k) s += Wf[static_cast<size_t>(i) * D_ac + k] * cov[static_cast<size_t>(k) * D_ac + j];
                WS[static_cast<size_t>(i) * D_ac + j] = s;
            }
        }
        W_q10.assign(static_cast<size_t>(D_ac) * D_pad, 0);
        for (int i = 0; i < D_ac; ++i) {
            double row_var = 0.0;
            for (int k = 0; k < D_ac; ++k) row_var += WS[static_cast<size_t>(i) * D_ac + k] * Wf[static_cast<size_t>(i) * D_ac + k];
            double scale = 1024.0 / std::sqrt(std::max(1e-8, row_var));
            for (int j = 0; j < D_ac; ++j) {
                double qv = std::round(Wf[static_cast<size_t>(i) * D_ac + j] * scale);
                W_q10[static_cast<size_t>(i) * D_pad + j] = static_cast<int16_t>(std::clamp(qv, -16384.0, 16384.0));
            }
        }
    }

    // Pure-integer AVX2 encoding of all H*W whitened+DC ternary patches for one image!
    void encode_image(const Image& img, std::vector<TernaryPatch128>& out_patches) const {
        const int H = img.H, W = img.W;
        out_patches.resize(static_cast<size_t>(H) * W);
        const int half_p = P / 2;
        const int area = P * P;
        alignas(32) int16_t z_q8[128];
        for (int i = D_ac; i < D_pad; ++i) z_q8[i] = 0;

        auto set_trit = [](TernaryPatch128& tp, int idx, int val) {
            if (val > 0)      tp.pos[idx >> 6] |= (1ULL << (idx & 63));
            else if (val < 0) tp.neg[idx >> 6] |= (1ULL << (idx & 63));
        };
        auto dual_trit = [](int v, int thr, int band) -> int {
            if (v > thr + band) return 1;
            if (v < thr - band) return -1;
            return 0;
        };

        for (int cy = 0; cy < H; ++cy) {
            int ys[8];
            for (int dy = 0; dy < P; ++dy) ys[dy] = reflect_idx(cy + dy - half_p, H);
            for (int cx = 0; cx < W; ++cx) {
                int xs[8];
                for (int dx = 0; dx < P; ++dx) xs[dx] = reflect_idx(cx + dx - half_p, W);

                int raw[128];
                int sum_all = 0;
                int sum_c[3] = {0, 0, 0};
                int idx = 0;
                for (int c = 0; c < C; ++c) {
                    int sc = 0;
                    const uint8_t* cbase = img.px.data() + static_cast<size_t>(c) * H * W;
                    for (int dy = 0; dy < P; ++dy) {
                        const uint8_t* row = cbase + static_cast<size_t>(ys[dy]) * W;
                        for (int dx = 0; dx < P; ++dx) {
                            int v = static_cast<int>(row[xs[dx]]);
                            raw[idx++] = v;
                            sc += v;
                        }
                    }
                    if (c < 3) sum_c[c] = sc;
                    sum_all += sc;
                }

                // Pure-integer Local Contrast Normalization (Q8)
                const int mu = (sum_all + D_ac / 2) / D_ac;
                uint32_t var_acc = 0;
                for (int i = 0; i < D_ac; ++i) {
                    int d = raw[i] - mu;
                    raw[i] = d;
                    var_acc += static_cast<uint32_t>(d * d);
                }
                const uint32_t std_i = isqrt32(var_acc / static_cast<uint32_t>(D_ac) + static_cast<uint32_t>(var_eps));
                const int inv_std_q16 = static_cast<int>(65536U / std::max<uint32_t>(1U, std_i));
                for (int i = 0; i < D_ac; ++i) {
                    int z = (raw[i] * inv_std_q16) >> 8;
                    z_q8[i] = static_cast<int16_t>(std::clamp(z, -1024, 1024));
                }

                TernaryPatch128 tp;
                // AVX2 int16 dot products: W_q10[j] . z_q8 -> Q8 whitened output -> Kleene trit
                for (int j = 0; j < D_ac; ++j) {
                    const int16_t* wrow = W_q10.data() + static_cast<size_t>(j) * D_pad;
                    __m256i acc = _mm256_setzero_si256();
                    for (int i = 0; i < D_pad; i += 16) {
                        __m256i vz = _mm256_load_si256(reinterpret_cast<const __m256i*>(z_q8 + i));
                        __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wrow + i));
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(vz, vw));
                    }
                    __m128i lo = _mm256_castsi256_si128(acc);
                    __m128i hi = _mm256_extracti128_si256(acc, 1);
                    __m128i s4 = _mm_add_epi32(lo, hi);
                    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
                    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
                    int w_q8 = _mm_cvtsi128_si32(s4) >> 10;
                    if (w_q8 > tau_q8)       tp.pos[j >> 6] |= (1ULL << (j & 63));
                    else if (w_q8 < -tau_q8) tp.neg[j >> 6] |= (1ULL << (j & 63));
                }

                // Append DC color/luma/saturation Kleene trits
                int b = D_ac;
                if (C >= 3) {
                    int mR = sum_c[0] / area;
                    int mG = sum_c[1] / area;
                    int mB = sum_c[2] / area;
                    int L  = (mR + 2 * mG + mB) >> 2;
                    int RG = mR - mG;
                    int BY = ((mR + mG) >> 1) - mB;
                    int mx = std::max({mR, mG, mB}), mn = std::min({mR, mG, mB});
                    int sat = mx - mn;

                    set_trit(tp, b + 0, dual_trit(L, 75, 18));
                    set_trit(tp, b + 1, dual_trit(L, 128, 18));
                    set_trit(tp, b + 2, dual_trit(L, 180, 18));
                    set_trit(tp, b + 3, dual_trit(RG, -24, 12));
                    set_trit(tp, b + 4, dual_trit(RG, 0, 12));
                    set_trit(tp, b + 5, dual_trit(RG, 24, 12));
                    set_trit(tp, b + 6, dual_trit(BY, -28, 14));
                    set_trit(tp, b + 7, dual_trit(BY, 0, 14));
                    set_trit(tp, b + 8, dual_trit(BY, 28, 14));
                    set_trit(tp, b + 9, dual_trit(sat, 28, 10));
                    set_trit(tp, b + 10, dual_trit(sat, 64, 10));
                    set_trit(tp, b + 11, dual_trit(sat, 110, 10));
                } else {
                    int L = sum_c[0] / area;
                    set_trit(tp, b + 0, dual_trit(L, 48, 16));
                    set_trit(tp, b + 1, dual_trit(L, 104, 16));
                    set_trit(tp, b + 2, dual_trit(L, 160, 16));
                    set_trit(tp, b + 3, dual_trit(L, 212, 16));
                }

                out_patches[static_cast<size_t>(cy) * W + cx] = tp;
            }
        }
    }

    void save_bin(std::ostream& os) const {
        int hdr[9] = {P, C, D_ac, D_dc, D_tot, D_pad, W64, var_eps, tau_q8};
        os.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        os.write(reinterpret_cast<const char*>(W_q10.data()), W_q10.size() * sizeof(int16_t));
    }

    void load_bin(std::istream& is) {
        int hdr[9] = {};
        is.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        P = hdr[0]; C = hdr[1]; D_ac = hdr[2]; D_dc = hdr[3];
        D_tot = hdr[4]; D_pad = hdr[5]; W64 = hdr[6]; var_eps = hdr[7]; tau_q8 = hdr[8];
        W_q10.resize(static_cast<size_t>(D_ac) * D_pad);
        is.read(reinterpret_cast<char*>(W_q10.data()), W_q10.size() * sizeof(int16_t));
    }
};

} // namespace utm
