#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include "rng.hpp"
#include "ternary_tensor.hpp"
#include "y_automaton.hpp"

namespace dttm {

// Builds the AVX2 transposed Kleene LUT [2 * D_patch][stride32] directly from TernaryMap in_map!
// Zero bit-packing needed during forward pass!
inline void build_conv_avx2_lut(const TernaryMap& in_map,
                                int K_patch, int stride,
                                int start_y, int start_x,
                                int oH, int oW,
                                std::vector<int8_t>& lut_out,
                                int& stride32_out,
                                int extra_dims = 0) {
    const int n_pos = oH * oW;
    const int D_patch = K_patch * K_patch * in_map.C;
    const int D_total = D_patch + extra_dims;
    stride32_out = (n_pos + 31) & ~31;
    lut_out.assign(static_cast<size_t>(2 * D_total) * stride32_out, 0);

    const int half = K_patch / 2;
    const int C = in_map.C;

    for (int oy = 0; oy < oH; ++oy) {
        int cy = start_y + oy * stride;
        for (int ox = 0; ox < oW; ++ox) {
            int cx = start_x + ox * stride;
            int p = oy * oW + ox;
            int f_base = 0;
            for (int dy = -half; dy <= half; ++dy) {
                int y = cy + dy;
                if (y < 0 || y >= in_map.H) {
                    f_base += K_patch * C;
                    continue;
                }
                for (int dx = -half; dx <= half; ++dx) {
                    int x = cx + dx;
                    if (x < 0 || x >= in_map.W) {
                        f_base += C;
                        continue;
                    }
                    const int8_t* pix = in_map.pixel_ptr(y, x);
                    for (int c = 0; c < C; ++c) {
                        int8_t v = pix[c];
                        if (v != 0) {
                            int f = f_base + c;
                            if (v > 0) {
                                lut_out[static_cast<size_t>(f << 1) * stride32_out + p] = 1;
                                lut_out[static_cast<size_t>((f << 1) | 1) * stride32_out + p] = -2;
                            } else {
                                lut_out[static_cast<size_t>(f << 1) * stride32_out + p] = -2;
                                lut_out[static_cast<size_t>((f << 1) | 1) * stride32_out + p] = 1;
                            }
                        }
                    }
                    f_base += C;
                }
            }
        }
    }
}

// Direct Ternary-Channel Convolutional Tsetlin Machine Layer (AVX2-Accelerated).
//
// Each output channel c in [0, C_out) owns a dedicated mini-TM team of clauses_per_ch clauses
// (half positive polarity +1, half negative polarity -1).
// Uses AVX2 32-patches-at-a-time Kleene evaluation (~20x faster forward pass!) and
// Firing-Priority Spatial Routing + Near-Miss Discrete Clause Target-Prop!
struct ConvTMLayer {
    int C_in = 0;
    int C_out = 0;
    int K_patch = 3;
    int stride = 1;
    int K_clauses = 0;
    int clauses_per_ch = 6;
    int D_patch = 0;
    int n_words = 0;

    int T_margin = 4;
    int act_thresh = 0;
    int spatial_updates = 2;

    TernaryClauseBank bank;
    std::vector<int8_t> B_dtfa;
    // v4 Direct Local Quadrant-Pooled Supervised Probe: W_probe[(c * 4 + q) * 16 + y]
    std::vector<int16_t> W_probe;
    int num_classes = 10;

    void init(int c_in, int c_out, int k_patch, int strd, int k_clauses,
              int n_classes, FastRNG& rng,
              int t_margin = 4, int act_th = 0, int /*w_max*/ = 16,
              uint32_t s_num = 63, uint32_t s_den = 64,
              int max_inc = 12, int abs_num = 1, int abs_den = 4,
              int sp_upd = 2) {
        C_in = c_in;
        C_out = c_out;
        K_patch = k_patch;
        stride = strd;
        clauses_per_ch = std::max(2, (k_clauses / std::max(1, C_out)) & ~1);
        K_clauses = C_out * clauses_per_ch;
        num_classes = n_classes;
        D_patch = K_patch * K_patch * C_in;
        n_words = (D_patch + 63) / 64;
        T_margin = std::max(2, clauses_per_ch / 2);
        if (t_margin > 0) T_margin = std::min(t_margin, clauses_per_ch);
        act_thresh = act_th;
        spatial_updates = sp_upd;

        bank.init(K_clauses, D_patch, rng, s_num, s_den, max_inc, abs_num, abs_den, 0, 10, true);

        B_dtfa.assign(static_cast<size_t>(C_out) * num_classes, 0);
        for (int c = 0; c < C_out; ++c) {
            int primary_y = c % num_classes;
            B_dtfa[c * num_classes + primary_y] = 1;
            int opp_y = (primary_y + 1 + static_cast<int>(rng.bounded(num_classes - 1))) % num_classes;
            B_dtfa[c * num_classes + opp_y] = -1;
            if (num_classes >= 4 && (rng.next_u32() & 1U)) {
                int extra_y = static_cast<int>(rng.bounded(num_classes));
                if (B_dtfa[c * num_classes + extra_y] == 0) {
                    B_dtfa[c * num_classes + extra_y] = (rng.next_u32() & 1U) ? 1 : -1;
                }
            }
        }

        // Initialize local quadrant-pooled probe weights cleanly from B_dtfa
        W_probe.assign(static_cast<size_t>(C_out) * 4 * 16, 0);
        for (int c = 0; c < C_out; ++c) {
            for (int q = 0; q < 4; ++q) {
                int16_t* wr = W_probe.data() + (static_cast<size_t>(c) * 4 + q) * 16;
                for (int y = 0; y < num_classes; ++y) {
                    wr[y] = static_cast<int16_t>(B_dtfa[c * num_classes + y] * 2);
                }
            }
        }
    }

    struct ForwardCache {
        int oH = 0;
        int oW = 0;
        int n_pos = 0;
        int stride32 = 0;
        std::vector<int8_t> lut;          // [2 * D_patch * stride32]
        std::vector<uint8_t> clause_out_t;
        std::vector<int16_t> vote_sums;
        TernaryMap out_map;
        int total_fires = 0;
        int total_evals = 0;
    };

    void forward(const TernaryMap& in_map, ForwardCache& cache) const {
        const int oH = (in_map.H + stride - 1) / stride;
        const int oW = (in_map.W + stride - 1) / stride;
        const int n_pos = oH * oW;

        cache.oH = oH;
        cache.oW = oW;
        cache.n_pos = n_pos;
        build_conv_avx2_lut(in_map, K_patch, stride, 0, 0, oH, oW, cache.lut, cache.stride32, 0);

        cache.clause_out_t.resize(static_cast<size_t>(K_clauses) * n_pos);
        cache.vote_sums.assign(static_cast<size_t>(n_pos) * C_out, 0);
        cache.out_map.resize(oH, oW, C_out);
        cache.total_fires = 0;
        cache.total_evals = n_pos * K_clauses;

        const int half_m = clauses_per_ch / 2;
        std::vector<int16_t> ch_votes(n_pos);

        for (int c = 0; c < C_out; ++c) {
            std::fill(ch_votes.begin(), ch_votes.end(), 0);
            int base_k = c * clauses_per_ch;

            for (int m = 0; m < clauses_per_ch; ++m) {
                int k = base_k + m;
                uint8_t* co_k = cache.clause_out_t.data() + static_cast<size_t>(k) * n_pos;
                int f_cnt = bank.eval_clause_avx2_patches(
                    k, cache.lut.data(), cache.stride32, n_pos, co_k
                );
                cache.total_fires += f_cnt;
                if (f_cnt == 0) continue;

                int16_t delta = (m < half_m) ? 1 : -1;
                for (int p = 0; p < n_pos; ++p) {
                    if (co_k[p]) ch_votes[p] = static_cast<int16_t>(ch_votes[p] + delta);
                }
            }

            for (int p = 0; p < n_pos; ++p) {
                int16_t s = ch_votes[p];
                cache.vote_sums[static_cast<size_t>(p) * C_out + c] = s;
                cache.out_map.data[static_cast<size_t>(p) * C_out + c] = ternarize(s, act_thresh);
            }
        }
    }

    // v4 Direct Local Quadrant-Pooled Supervised Probe:
    // Trains a lightweight pure-integer 4-quadrant classifier directly on this Conv layer's
    // output and injects QUADRANT-LOCALIZED signed target votes (eliminating uniform global DTFA smearing!).
    void add_local_probe_votes(int true_label,
                               const ForwardCache& cache,
                               std::vector<int32_t>& target_votes,
                               int probe_scale) {
        if (probe_scale <= 0) return;
        const int oH = cache.oH;
        const int oW = cache.oW;
        const int halfH = oH / 2;
        const int halfW = oW / 2;

        std::vector<int> qpool(static_cast<size_t>(C_out) * 4, 0);
        for (int y = 0; y < oH; ++y) {
            int qy = (y >= halfH) ? 2 : 0;
            for (int x = 0; x < oW; ++x) {
                int q = qy + ((x >= halfW) ? 1 : 0);
                const int8_t* px = cache.out_map.pixel_ptr(y, x);
                for (int c = 0; c < C_out; ++c) {
                    qpool[static_cast<size_t>(c) * 4 + q] += px[c];
                }
            }
        }
        // Clip pooled quadrant activations to [-4, +4] for bounded integer scoring
        for (int& v : qpool) {
            if (v > 4) v = 4;
            else if (v < -4) v = -4;
        }

        int scores[16] = {0};
        for (int c = 0; c < C_out; ++c) {
            for (int q = 0; q < 4; ++q) {
                int a = qpool[static_cast<size_t>(c) * 4 + q];
                if (a == 0) continue;
                const int16_t* wr = W_probe.data() + (static_cast<size_t>(c) * 4 + q) * 16;
                for (int y = 0; y < num_classes; ++y) scores[y] += a * wr[y];
            }
        }

        int hardest_wrong = (true_label + 1) % num_classes;
        int hardest_s = -1000000000;
        for (int y = 0; y < num_classes; ++y) {
            if (y == true_label) continue;
            if (scores[y] > hardest_s) {
                hardest_s = scores[y];
                hardest_wrong = y;
            }
        }

        const int margin = 64;
        if (hardest_s < scores[true_label] - margin) return;

        // Zero-sum probe weight update + emit quadrant-localized channel votes!
        std::vector<int8_t> cq_vote(static_cast<size_t>(C_out) * 4, 0);
        for (int c = 0; c < C_out; ++c) {
            for (int q = 0; q < 4; ++q) {
                size_t idx = static_cast<size_t>(c) * 4 + q;
                int16_t* wr = W_probe.data() + idx * 16;
                int a = qpool[idx];
                int diff = static_cast<int>(wr[true_label]) - static_cast<int>(wr[hardest_wrong]);
                cq_vote[idx] = static_cast<int8_t>(ternarize(diff, 0) * probe_scale);
                if (a != 0) {
                    int step = (a > 0) ? 1 : -1;
                    wr[true_label] = static_cast<int16_t>(std::clamp(static_cast<int>(wr[true_label]) + step, -64, 64));
                    wr[hardest_wrong] = static_cast<int16_t>(std::clamp(static_cast<int>(wr[hardest_wrong]) - step, -64, 64));
                }
            }
        }

        for (int y = 0; y < oH; ++y) {
            int qy = (y >= halfH) ? 2 : 0;
            for (int x = 0; x < oW; ++x) {
                int q = qy + ((x >= halfW) ? 1 : 0);
                int32_t* tv = target_votes.data() + (static_cast<size_t>(y) * oW + x) * C_out;
                for (int c = 0; c < C_out; ++c) {
                    tv[c] += cq_vote[static_cast<size_t>(c) * 4 + q];
                }
            }
        }
    }

    void add_dtfa_votes(const std::vector<int8_t>& class_err,
                        const ForwardCache& cache,
                        std::vector<int32_t>& target_votes,
                        int dtfa_scale) const {
        if (dtfa_scale == 0) return;
        const int n_pos = cache.n_pos;

        std::vector<int> ch_dtfa(C_out, 0);
        for (int c = 0; c < C_out; ++c) {
            const int8_t* bc = B_dtfa.data() + static_cast<size_t>(c) * num_classes;
            int s = 0;
            for (int y = 0; y < num_classes; ++y) {
                s += static_cast<int>(bc[y]) * static_cast<int>(class_err[y]);
            }
            ch_dtfa[c] = ternarize(s, 0) * dtfa_scale;
        }

        for (int p = 0; p < n_pos; ++p) {
            int32_t* tv = target_votes.data() + static_cast<size_t>(p) * C_out;
            for (int c = 0; c < C_out; ++c) {
                tv[c] += ch_dtfa[c];
            }
        }
    }

    void backward_and_update(const TernaryMap& in_map,
                             const ForwardCache& cache,
                             const std::vector<int32_t>& target_votes,
                             std::vector<int32_t>& back_votes_in,
                             bool compute_back_votes,
                             FastRNG& rng) {
        const int oW = cache.oW;
        const int n_pos = cache.n_pos;
        const int half_m = clauses_per_ch / 2;
        const int half = K_patch / 2;

        if (compute_back_votes) {
            back_votes_in.assign(static_cast<size_t>(in_map.H) * in_map.W * C_in, 0);
        }

        struct Candidate {
            int pos = -1;
            uint32_t seen = 0;
        };
        std::vector<Candidate> cand_t1_fire(K_clauses);
        std::vector<Candidate> cand_t1_miss(K_clauses);
        std::vector<Candidate> cand_t2_fire(K_clauses);

        // Scan up to 16 stratified spatial positions covering the whole feature map
        const int max_scan = std::min(n_pos, 16);
        std::vector<int> sampled_pos(max_scan);
        if (max_scan == n_pos) {
            for (int i = 0; i < n_pos; ++i) sampled_pos[i] = i;
        } else {
            int offset = static_cast<int>(rng.bounded(n_pos));
            int step = std::max(1, n_pos / max_scan);
            for (int i = 0; i < max_scan; ++i) {
                sampled_pos[i] = (offset + i * step) % n_pos;
            }
        }

        // Extract contiguous int8_t patches ONLY for the <=16 sampled positions (zero bit-packing!)
        std::vector<int8_t> sp_i8(static_cast<size_t>(max_scan) * D_patch, 0);
        for (int si = 0; si < max_scan; ++si) {
            int p = sampled_pos[si];
            int cy = (p / oW) * stride;
            int cx = (p % oW) * stride;
            int8_t* dst = sp_i8.data() + static_cast<size_t>(si) * D_patch;
            int off = 0;
            for (int dy = -half; dy <= half; ++dy) {
                int y = cy + dy;
                if (y < 0 || y >= in_map.H) { off += K_patch * C_in; continue; }
                for (int dx = -half; dx <= half; ++dx) {
                    int x = cx + dx;
                    if (x >= 0 && x < in_map.W) {
                        const int8_t* px = in_map.pixel_ptr(y, x);
                        std::copy(px, px + C_in, dst + off);
                    }
                    off += C_in;
                }
            }
        }

        for (int si = 0; si < max_scan; ++si) {
            int p = sampled_pos[si];
            const int32_t* tv = target_votes.data() + static_cast<size_t>(p) * C_out;
            const int16_t* vs = cache.vote_sums.data() + static_cast<size_t>(p) * C_out;
            int iy = (p / oW) * stride;
            int ix = (p % oW) * stride;
            const int8_t* zp = sp_i8.data() + static_cast<size_t>(si) * D_patch;

            for (int c = 0; c < C_out; ++c) {
                int t_c = ternarize(tv[c], 0);
                if (t_c == 0) continue;

                int v = std::clamp(static_cast<int>(vs[c]), -T_margin, T_margin);
                uint32_t num = static_cast<uint32_t>(t_c > 0 ? (T_margin - v) : (T_margin + v));
                uint32_t den = static_cast<uint32_t>(2 * T_margin);
                if (num == 0 || !rng.bernoulli(num, den)) continue;

                int base_k = c * clauses_per_ch;
                for (int m = 0; m < clauses_per_ch; ++m) {
                    int k = base_k + m;
                    int pol = (m < half_m) ? 1 : -1;
                    int want_fire = pol * t_c;
                    uint8_t fired = cache.clause_out_t[static_cast<size_t>(k) * n_pos + p];

                    if (compute_back_votes && bank.inc_count[k] > 0) {
                        const auto& lits = bank.clause_lits[k];
                        for (uint32_t code : lits) {
                            int f = static_cast<int>(code >> 1);
                            if (f >= D_patch) continue;
                            int8_t req = (code & 1U) ? int8_t{-1} : int8_t{1};
                            int8_t zv = zp[f];
                            int delta = 0;
                            if (want_fire > 0 && !fired) {
                                if (zv != req) delta = (zv == -req) ? (2 * req) : req;
                            } else if (want_fire < 0 && fired) {
                                if (zv == req) delta = -req;
                            }
                            if (delta == 0) continue;
                            int pix = f / C_in;
                            int cin = f % C_in;
                            int ny = iy + (pix / K_patch) - half;
                            int nx = ix + (pix % K_patch) - half;
                            if (ny >= 0 && ny < in_map.H && nx >= 0 && nx < in_map.W) {
                                back_votes_in[(static_cast<size_t>(ny) * in_map.W + nx) * C_in + cin] += delta;
                            }
                        }
                    }

                    if (want_fire > 0) {
                        Candidate& cand = fired ? cand_t1_fire[k] : cand_t1_miss[k];
                        ++cand.seen;
                        if (rng.bounded(cand.seen) == 0) cand.pos = si;
                    } else if (want_fire < 0 && fired) {
                        Candidate& cand = cand_t2_fire[k];
                        ++cand.seen;
                        if (rng.bounded(cand.seen) == 0) cand.pos = si;
                    }
                }
            }
        }

        const uint64_t base_seed = rng.next_u64();
        #pragma omp parallel for schedule(static) if(K_clauses >= 64)
        for (int k = 0; k < K_clauses; ++k) {
            FastRNG lrng(base_seed ^ (static_cast<uint64_t>(k + 1) * 0x9E3779B97F4A7C15ULL));
            if (cand_t1_fire[k].pos >= 0) {
                int si = cand_t1_fire[k].pos;
                bank.feedback_type1_avx2(k, 1, sp_i8.data() + static_cast<size_t>(si) * D_patch, lrng);
            } else if (cand_t1_miss[k].pos >= 0) {
                int si = cand_t1_miss[k].pos;
                bank.feedback_type1_avx2(k, 0, sp_i8.data() + static_cast<size_t>(si) * D_patch, lrng);
            }

            if (cand_t2_fire[k].pos >= 0 && spatial_updates >= 2) {
                int si = cand_t2_fire[k].pos;
                bank.feedback_type2_avx2(k, sp_i8.data() + static_cast<size_t>(si) * D_patch, lrng);
            }
        }
    }
};

// Unpool 2x2 ternary target votes from (H/2 x W/2 x C) back to (H x W x C).
inline void unpool_2x2_votes(const std::vector<int32_t>& pooled_votes,
                             int pH, int pW, int C,
                             std::vector<int32_t>& unpooled_votes) {
    const int H = pH * 2;
    const int W = pW * 2;
    unpooled_votes.assign(static_cast<size_t>(H) * W * C, 0);
    for (int py = 0; py < pH; ++py) {
        for (int px = 0; px < pW; ++px) {
            const int32_t* src = pooled_votes.data() + (static_cast<size_t>(py) * pW + px) * C;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    int32_t* dst = unpooled_votes.data() +
                                   (static_cast<size_t>(py * 2 + dy) * W + (px * 2 + dx)) * C;
                    for (int c = 0; c < C; ++c) {
                        dst[c] = src[c];
                    }
                }
            }
        }
    }
}

} // namespace dttm
