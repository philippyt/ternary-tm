#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace dttm {

// Ternary feature map H x W x C with values in {-1, 0, +1}.
// Stored densely in [y][x][c] layout for fast spatial patch bit-packing and pooling.
struct TernaryMap {
    int H = 0;
    int W = 0;
    int C = 0;
    std::vector<int8_t> data; // Values strictly in {-1, 0, +1}
    // Optional pre-packed 32-bit pixel bit-planes when C % 32 == 0
    mutable std::vector<uint32_t> pix_pos32;
    mutable std::vector<uint32_t> pix_neg32;
    mutable bool words_ready = false;

    TernaryMap() = default;
    TernaryMap(int h, int w, int c) : H(h), W(w), C(c), data(static_cast<size_t>(h) * w * c, 0) {}

    void resize(int h, int w, int c) {
        H = h;
        W = w;
        C = c;
        data.assign(static_cast<size_t>(h) * w * c, 0);
        words_ready = false;
    }

    inline int8_t& at(int y, int x, int c) {
        words_ready = false;
        return data[(static_cast<size_t>(y) * W + x) * C + c];
    }

    inline int8_t at(int y, int x, int c) const {
        return data[(static_cast<size_t>(y) * W + x) * C + c];
    }

    inline const int8_t* pixel_ptr(int y, int x) const {
        return data.data() + (static_cast<size_t>(y) * W + x) * C;
    }

    inline int8_t* pixel_ptr(int y, int x) {
        words_ready = false;
        return data.data() + (static_cast<size_t>(y) * W + x) * C;
    }

    void build_pixel_words() const {
        if (C <= 0 || (C & 31) != 0) {
            words_ready = false;
            return;
        }
        const int w_per_pix = C >> 5;
        const int n_pix = H * W;
        pix_pos32.assign(static_cast<size_t>(n_pix) * w_per_pix, 0U);
        pix_neg32.assign(static_cast<size_t>(n_pix) * w_per_pix, 0U);
        for (int p = 0; p < n_pix; ++p) {
            const int8_t* src = data.data() + static_cast<size_t>(p) * C;
            uint32_t* dp = pix_pos32.data() + static_cast<size_t>(p) * w_per_pix;
            uint32_t* dn = pix_neg32.data() + static_cast<size_t>(p) * w_per_pix;
            for (int w = 0; w < w_per_pix; ++w) {
                uint32_t wp = 0U, wn = 0U;
                const int8_t* s = src + (w << 5);
                for (int b = 0; b < 32; ++b) {
                    int8_t v = s[b];
                    if (v > 0) wp |= (1U << b);
                    else if (v < 0) wn |= (1U << b);
                }
                dp[w] = wp;
                dn[w] = wn;
            }
        }
        words_ready = true;
    }

    // Packs a KxK spatial patch centered at (cy, cx) into pos/neg uint64_t bit-planes.
    // Out-of-bounds pixels are naturally 0 (abstain/unknown!), matching Kleene semantics.
    void pack_patch(int cy, int cx, int K, uint64_t* pos_out, uint64_t* neg_out, int n_words) const {
        for (int w = 0; w < n_words; ++w) {
            pos_out[w] = 0ULL;
            neg_out[w] = 0ULL;
        }
        int half = K / 2;

        // Fast 32-bit word copy path when C is a multiple of 32 (32, 64, 96, 128)
        if (words_ready && (C & 31) == 0) {
            const int w_per_pix = C >> 5;
            uint32_t* p32 = reinterpret_cast<uint32_t*>(pos_out);
            uint32_t* n32 = reinterpret_cast<uint32_t*>(neg_out);
            int dst_w = 0;
            for (int dy = -half; dy <= half; ++dy) {
                int y = cy + dy;
                if (y < 0 || y >= H) {
                    dst_w += K * w_per_pix;
                    continue;
                }
                for (int dx = -half; dx <= half; ++dx) {
                    int x = cx + dx;
                    if (x < 0 || x >= W) {
                        dst_w += w_per_pix;
                        continue;
                    }
                    int p = y * W + x;
                    const uint32_t* sp = pix_pos32.data() + static_cast<size_t>(p) * w_per_pix;
                    const uint32_t* sn = pix_neg32.data() + static_cast<size_t>(p) * w_per_pix;
                    for (int w = 0; w < w_per_pix; ++w) {
                        p32[dst_w + w] = sp[w];
                        n32[dst_w + w] = sn[w];
                    }
                    dst_w += w_per_pix;
                }
            }
            return;
        }

        int bit_idx = 0;
        for (int dy = -half; dy <= half; ++dy) {
            int y = cy + dy;
            if (y < 0 || y >= H) {
                bit_idx += K * C;
                continue;
            }
            for (int dx = -half; dx <= half; ++dx) {
                int x = cx + dx;
                if (x < 0 || x >= W) {
                    bit_idx += C;
                    continue;
                }
                const int8_t* p = pixel_ptr(y, x);
                for (int c = 0; c < C; ++c) {
                    int8_t v = p[c];
                    if (v != 0) {
                        int w = bit_idx >> 6;
                        uint64_t mask = 1ULL << (bit_idx & 63);
                        if (v > 0) pos_out[w] |= mask;
                        else neg_out[w] |= mask;
                    }
                    ++bit_idx;
                }
            }
        }
    }

    // Packs the entire ternary map flat into pos/neg bit-planes (for Global Head).
    void pack_flat(uint64_t* pos_out, uint64_t* neg_out, int n_words) const {
        for (int w = 0; w < n_words; ++w) {
            pos_out[w] = 0ULL;
            neg_out[w] = 0ULL;
        }
        const int total = static_cast<int>(data.size());
        for (int i = 0; i < total; ++i) {
            int8_t v = data[i];
            if (v != 0) {
                int w = i >> 6;
                uint64_t mask = 1ULL << (i & 63);
                if (v > 0) pos_out[w] |= mask;
                else neg_out[w] |= mask;
            }
        }
    }
};

// Pure-integer 2x2 ternary pooling (stride 2):
// Sums the 2x2 block in [-4, +4]. Threshold >= thresh -> +1, <= -thresh -> -1, else 0.
// With thresh = 1, sparse localized signals survive while conflicting +1/-1 cancel to 0!
inline void ternary_pool_2x2(const TernaryMap& in, TernaryMap& out, int thresh = 1) {
    const int oH = in.H / 2;
    const int oW = in.W / 2;
    const int C = in.C;
    out.resize(oH, oW, C);
    for (int y = 0; y < oH; ++y) {
        for (int x = 0; x < oW; ++x) {
            const int8_t* p00 = in.pixel_ptr(2 * y, 2 * x);
            const int8_t* p01 = in.pixel_ptr(2 * y, 2 * x + 1);
            const int8_t* p10 = in.pixel_ptr(2 * y + 1, 2 * x);
            const int8_t* p11 = in.pixel_ptr(2 * y + 1, 2 * x + 1);
            int8_t* dst = out.pixel_ptr(y, x);
            for (int c = 0; c < C; ++c) {
                int s = static_cast<int>(p00[c]) + p01[c] + p10[c] + p11[c];
                if (s >= thresh) dst[c] = 1;
                else if (s <= -thresh) dst[c] = -1;
                else dst[c] = 0;
            }
        }
    }
}

// Ternary Residual Skip Connection:
// For c < skip.C: out[c] = clip[-1, 1](skip[c] + delta[c]) (if delta abstains 0, skip passes untouched!).
// For c >= skip.C: out[c] = delta[c] (purely new higher-order ternary feature channels!).
inline void ternary_residual_add(const TernaryMap& skip, const TernaryMap& delta, TernaryMap& out) {
    out.resize(delta.H, delta.W, delta.C);
    const int n_pix = delta.H * delta.W;
    const int c_skip = std::min(skip.C, delta.C);
    for (int p = 0; p < n_pix; ++p) {
        const int8_t* sp = skip.data.data() + static_cast<size_t>(p) * skip.C;
        const int8_t* dp = delta.data.data() + static_cast<size_t>(p) * delta.C;
        int8_t* op = out.data.data() + static_cast<size_t>(p) * delta.C;
        for (int c = 0; c < c_skip; ++c) {
            int s = static_cast<int>(sp[c]) + static_cast<int>(dp[c]);
            if (s > 1) s = 1;
            else if (s < -1) s = -1;
            op[c] = static_cast<int8_t>(s);
        }
        for (int c = c_skip; c < delta.C; ++c) {
            op[c] = dp[c];
        }
    }
}

// Ternary Dense-Concat Skip: appends newly learned ternary channels `added` onto `base`
// without overwriting/corrupting base channels (DenseNet-style ternary pyramid!).
inline void ternary_concat(const TernaryMap& base, const TernaryMap& added, TernaryMap& out) {
    out.resize(added.H, added.W, base.C + added.C);
    const int n_pix = added.H * added.W;
    const int c_out = base.C + added.C;
    for (int p = 0; p < n_pix; ++p) {
        const int8_t* bp = base.data.data() + static_cast<size_t>(p) * base.C;
        const int8_t* ap = added.data.data() + static_cast<size_t>(p) * added.C;
        int8_t* op = out.data.data() + static_cast<size_t>(p) * c_out;
        for (int c = 0; c < base.C; ++c) op[c] = bp[c];
        for (int c = 0; c < added.C; ++c) op[base.C + c] = ap[c];
    }
}

// Helper: threshold integer value to {-1, 0, +1}.
inline int8_t ternarize(int v, int thresh) {
    if (v > thresh) return 1;
    if (v < -thresh) return -1;
    return 0;
}

} // namespace dttm
