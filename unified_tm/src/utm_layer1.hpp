#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <istream>
#include <ostream>
#include <vector>
#include "utm_clause_bank.hpp"
#include "utm_rng.hpp"
#include "utm_tensor.hpp"
#include "utm_zca.hpp"

namespace utm {

// Layer-1 Unsupervised Competitive Ternary Tsetlin Part Bank + Graded 2x2 Ternary Pooling.
// Learns M orthogonal local visual-part clauses over ZCA-whitened+DC ternary patches using
// pure Type I / lateral Type II Tsetlin Automata feedback (zero labels, zero backprop).
struct Layer1PartBank {
    static constexpr int8_t INC_THRESH = 16;
    static constexpr int8_t MIN_STATE  = -64;
    static constexpr int8_t MAX_STATE  =  63;

    IntegerZCAWhitener zca;
    int M = 128;          // Number of Layer-1 ternary part clauses
    int mis_pen = 2;      // Kleene mismatch penalty (2 = exact +1/0/-2 Kleene; 1 = softer shift tolerance)
    int max_inc_l1 = 24;  // Max included literals per Layer-1 part clause
    int S_l1 = 16;        // Specificity for Layer-1 forget probability on Kleene unknown

    std::vector<int8_t> ta;        // [M * D_tot] signed 3-way Y-Automaton states
    std::vector<uint64_t> inc_pos; // [M * 2] packed positive literal masks
    std::vector<uint64_t> inc_neg; // [M * 2] packed negative literal masks
    std::vector<uint8_t> n_inc;    // [M] active included literal count

    // Per-clause calibrated graded 2x2 pooling thresholds -> balanced {+1, 0 (Kleene unknown), -1}
    std::vector<int16_t> thr_lo;   // [M] mx < thr_lo -> -1 (absent)
    std::vector<int16_t> thr_hi;   // [M] mx >= thr_hi -> +1 (strong match); in between -> 0 (Kleene unknown)

    inline void sync_clause_masks(int m) {
        const int D = zca.D_tot;
        const int8_t* st = ta.data() + static_cast<size_t>(m) * D;
        uint64_t p0 = 0, p1 = 0, n0 = 0, n1 = 0;
        int cnt = 0;
        for (int j = 0; j < D; ++j) {
            if (st[j] >= INC_THRESH) {
                if (j < 64) p0 |= (1ULL << j); else p1 |= (1ULL << (j - 64));
                ++cnt;
            } else if (st[j] <= -INC_THRESH) {
                if (j < 64) n0 |= (1ULL << j); else n1 |= (1ULL << (j - 64));
                ++cnt;
            }
        }
        inc_pos[static_cast<size_t>(m) * 2 + 0] = p0;
        inc_pos[static_cast<size_t>(m) * 2 + 1] = p1;
        inc_neg[static_cast<size_t>(m) * 2 + 0] = n0;
        inc_neg[static_cast<size_t>(m) * 2 + 1] = n1;
        n_inc[m] = static_cast<uint8_t>(std::min(255, cnt));
    }

    inline int eval_clause_patch(int m, const TernaryPatch128& tp) const {
        const uint64_t ip0 = inc_pos[static_cast<size_t>(m) * 2 + 0];
        const uint64_t in0 = inc_neg[static_cast<size_t>(m) * 2 + 0];
        int match = popcnt64((ip0 & tp.pos[0]) | (in0 & tp.neg[0]));
        int mis   = popcnt64((ip0 & tp.neg[0]) | (in0 & tp.pos[0]));
        if (zca.W64 > 1) {
            const uint64_t ip1 = inc_pos[static_cast<size_t>(m) * 2 + 1];
            const uint64_t in1 = inc_neg[static_cast<size_t>(m) * 2 + 1];
            match += popcnt64((ip1 & tp.pos[1]) | (in1 & tp.neg[1]));
            mis   += popcnt64((ip1 & tp.neg[1]) | (in1 & tp.pos[1]));
        }
        return match - mis_pen * mis;
    }

    static inline int get_patch_trit(const TernaryPatch128& tp, int j) {
        uint64_t bit = 1ULL << (j & 63);
        int w = j >> 6;
        if (tp.pos[w] & bit) return 1;
        if (tp.neg[w] & bit) return -1;
        return 0;
    }

    void type1_update_clause(int m, const TernaryPatch128& tp, FastRNG& rng) {
        const int D = zca.D_tot;
        int8_t* st = ta.data() + static_cast<size_t>(m) * D;
        int cur_inc = static_cast<int>(n_inc[m]);
        for (int j = 0; j < D; ++j) {
            int x = get_patch_trit(tp, j);
            int s = static_cast<int>(st[j]);
            if (x == 0) {
                // Kleene unknown: gentle forget toward 0 with prob 1/S_l1
                if (s != 0 && rng.bounded(static_cast<uint32_t>(S_l1)) == 0) {
                    st[j] = static_cast<int8_t>(s > 0 ? s - 1 : s + 1);
                }
            } else if (x > 0) {
                if (s >= INC_THRESH) {
                    if (s < MAX_STATE) st[j] = static_cast<int8_t>(s + 1);
                } else if (s <= -INC_THRESH) {
                    st[j] = static_cast<int8_t>(std::min<int>(MAX_STATE, s + 2));
                } else {
                    if (cur_inc < max_inc_l1 && rng.bounded(static_cast<uint32_t>(S_l1)) != 0) {
                        int ns = s + 1;
                        st[j] = static_cast<int8_t>(ns);
                        if (ns >= INC_THRESH) ++cur_inc;
                    }
                }
            } else { // x < 0
                if (s <= -INC_THRESH) {
                    if (s > MIN_STATE) st[j] = static_cast<int8_t>(s - 1);
                } else if (s >= INC_THRESH) {
                    st[j] = static_cast<int8_t>(std::max<int>(MIN_STATE, s - 2));
                } else {
                    if (cur_inc < max_inc_l1 && rng.bounded(static_cast<uint32_t>(S_l1)) != 0) {
                        int ns = s - 1;
                        st[j] = static_cast<int8_t>(ns);
                        if (ns <= -INC_THRESH) ++cur_inc;
                    }
                }
            }
        }
        sync_clause_masks(m);
    }

    // Lateral Type II repulsion: specialize a runner-up clause away from a conflicting patch
    void lateral_type2_repel(int m, const TernaryPatch128& tp, FastRNG& rng) {
        const int D = zca.D_tot;
        int8_t* st = ta.data() + static_cast<size_t>(m) * D;
        int cur_inc = static_cast<int>(n_inc[m]);
        for (int j = 0; j < D; ++j) {
            int x = get_patch_trit(tp, j);
            if (x == 0) continue;
            int s = static_cast<int>(st[j]);
            if (std::abs(s) < INC_THRESH && cur_inc < max_inc_l1 && rng.bounded(8U) == 0) {
                // Push ignored literal in the OPPOSITE direction of patch x so clause stops firing here
                int ns = s - x;
                st[j] = static_cast<int8_t>(std::clamp<int>(ns, MIN_STATE, MAX_STATE));
                if (std::abs(ns) >= INC_THRESH) ++cur_inc;
            }
        }
        sync_clause_masks(m);
    }

    // Unsupervised end-to-end fit strictly on training split: ZCA -> Competitive TA Clauses -> Quantile Pool Calib
    void fit_unsupervised(const std::vector<Image>& imgs, const std::vector<int>& train_indices,
                          int num_parts, int patch_sz, int tau_q8, double eps_zca,
                          int mis_penalty, int max_inc, int n_iters,
                          int pos_pct, int neg_pct, FastRNG& rng) {
        M = num_parts;
        mis_pen = mis_penalty;
        max_inc_l1 = max_inc;

        // 1. Fit ZCA whitener strictly on training split
        zca.fit(imgs, train_indices, patch_sz, 200000, eps_zca, tau_q8, rng);
        const int D = zca.D_tot;

        ta.assign(static_cast<size_t>(M) * D, 0);
        inc_pos.assign(static_cast<size_t>(M) * 2, 0ULL);
        inc_neg.assign(static_cast<size_t>(M) * 2, 0ULL);
        n_inc.assign(M, 0);
        thr_lo.assign(M, 0);
        thr_hi.assign(M, 1);

        // 2. Collect training patch pool from 2,500 random training images (zero labels!)
        const int n_tr = static_cast<int>(train_indices.size());
        const int n_pool_imgs = std::min(n_tr, 2500);
        std::vector<int> img_sel(n_pool_imgs);
        for (int i = 0; i < n_pool_imgs; ++i) {
            img_sel[i] = train_indices[rng.bounded(static_cast<uint32_t>(n_tr))];
        }

        // Encode pool images in parallel and sample patches
        const int patches_per_img = 64;
        std::vector<TernaryPatch128> pool(static_cast<size_t>(n_pool_imgs) * patches_per_img);
        std::vector<uint64_t> iseed(n_pool_imgs);
        for (int i = 0; i < n_pool_imgs; ++i) iseed[i] = rng.next_u64() | 1ULL;

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n_pool_imgs; ++i) {
            FastRNG lrng(iseed[i]);
            Image im = imgs[img_sel[i]];
            if (lrng.next_u32() & 1U) {
                // Horizontal flip augmentation for unbiased orientation bank
                Image fl;
                fl.H = im.H; fl.W = im.W; fl.C = im.C; fl.label = im.label;
                fl.px.resize(im.px.size());
                for (int c = 0; c < im.C; ++c) {
                    for (int y = 0; y < im.H; ++y) {
                        const uint8_t* src = im.px.data() + (static_cast<size_t>(c) * im.H + y) * im.W;
                        uint8_t* dst = fl.px.data() + (static_cast<size_t>(c) * im.H + y) * im.W;
                        for (int x = 0; x < im.W; ++x) dst[x] = src[im.W - 1 - x];
                    }
                }
                im = std::move(fl);
            }
            std::vector<TernaryPatch128> grid;
            zca.encode_image(im, grid);
            const int gsz = static_cast<int>(grid.size());
            for (int k = 0; k < patches_per_img; ++k) {
                pool[static_cast<size_t>(i) * patches_per_img + k] = grid[lrng.bounded(static_cast<uint32_t>(gsz))];
            }
        }

        // 3. Farthest-point seeding over informative high-density patches
        std::vector<int> cands;
        cands.reserve(M * 10);
        const int min_active = std::max(8, zca.D_ac / 4);
        for (size_t i = 0; i < pool.size() && static_cast<int>(cands.size()) < M * 10; ++i) {
            int ac = popcnt64(pool[i].pos[0] | pool[i].neg[0])
                   + (zca.W64 > 1 ? popcnt64(pool[i].pos[1] | pool[i].neg[1]) : 0);
            if (ac >= min_active) cands.push_back(static_cast<int>(i));
        }
        while (static_cast<int>(cands.size()) < M) cands.push_back(static_cast<int>(rng.bounded(static_cast<uint32_t>(pool.size()))));

        std::vector<int> chosen;
        chosen.reserve(M);
        std::vector<int> best_sim(cands.size(), -9999);
        int first = static_cast<int>(rng.bounded(static_cast<uint32_t>(cands.size())));
        chosen.push_back(cands[first]);
        for (int m = 0; m < M; ++m) {
            int pidx = (m == 0) ? chosen[0] : -1;
            if (m > 0) {
                const TernaryPatch128& prev = pool[chosen.back()];
                int best_ci = 0, min_max_sim = 999999;
                for (size_t ci = 0; ci < cands.size(); ++ci) {
                    const TernaryPatch128& cp = pool[cands[ci]];
                    int sim = popcnt64((prev.pos[0] & cp.pos[0]) | (prev.neg[0] & cp.neg[0]))
                            - popcnt64((prev.pos[0] & cp.neg[0]) | (prev.neg[0] & cp.pos[0]));
                    if (zca.W64 > 1) {
                        sim += popcnt64((prev.pos[1] & cp.pos[1]) | (prev.neg[1] & cp.neg[1]))
                             - popcnt64((prev.pos[1] & cp.neg[1]) | (prev.neg[1] & cp.pos[1]));
                    }
                    if (sim > best_sim[ci]) best_sim[ci] = sim;
                    if (best_sim[ci] < min_max_sim) { min_max_sim = best_sim[ci]; best_ci = static_cast<int>(ci); }
                }
                pidx = cands[best_ci];
                best_sim[best_ci] = 999999;
                chosen.push_back(pidx);
            }
            const TernaryPatch128& sp = pool[pidx];
            int8_t* st = ta.data() + static_cast<size_t>(m) * D;
            // Randomly pick up to max_inc_l1 non-zero trits from the seed patch
            std::vector<int> active_j;
            for (int j = 0; j < D; ++j) if (get_patch_trit(sp, j) != 0) active_j.push_back(j);
            for (int i = static_cast<int>(active_j.size()) - 1; i > 0; --i) {
                std::swap(active_j[i], active_j[rng.bounded(static_cast<uint32_t>(i + 1))]);
            }
            int keep = std::min(static_cast<int>(active_j.size()), max_inc_l1);
            for (int i = 0; i < keep; ++i) {
                int j = active_j[i];
                st[j] = static_cast<int8_t>(get_patch_trit(sp, j) * (INC_THRESH + 4));
            }
            sync_clause_masks(m);
        }

        // 4. Unsupervised Competitive Tsetlin Refinement (Winner-Take-All Type I + Lateral Type II)
        std::vector<int> wins(M, 0);
        const int pool_sz = static_cast<int>(pool.size());
        for (int it = 0; it < n_iters; ++it) {
            const TernaryPatch128& tp = pool[rng.bounded(static_cast<uint32_t>(pool_sz))];
            const int target_w = (it * 2) / std::max(1, M);
            int w1 = 0, w2 = 1, w3 = 2;
            int s1 = -999999, s2 = -999999, s3 = -999999;
            int raw1 = -999999, raw3 = -999999;
            for (int m = 0; m < M; ++m) {
                int raw = eval_clause_patch(m, tp);
                // Mild homeostatic bias keeps all M clauses active & balanced
                int excess = wins[m] - target_w;
                int pen = std::clamp(excess / 8, -4, 8);
                int adj = raw - pen;
                if (adj > s1) {
                    s3 = s2; w3 = w2; raw3 = raw1;
                    s2 = s1; w2 = w1;
                    s1 = adj; w1 = m; raw1 = raw;
                } else if (adj > s2) {
                    s3 = s2; w3 = w2; raw3 = raw;
                    s2 = adj; w2 = m;
                } else if (adj > s3) {
                    s3 = adj; w3 = m; raw3 = raw;
                }
            }
            ++wins[w1];
            type1_update_clause(w1, tp, rng);
            if (w2 != w1) {
                ++wins[w2];
                type1_update_clause(w2, tp, rng);
            }
            if (w3 != w1 && w3 != w2 && raw3 >= raw1 - 2) {
                lateral_type2_repel(w3, tp, rng);
            }
        }

        // 5. Calibrate per-clause graded 2x2 ternary pooling thresholds on 1,200 training images
        const int n_cal = std::min(n_tr, 1200);
        std::vector<int> cal_idx(n_cal);
        for (int i = 0; i < n_cal; ++i) cal_idx[i] = train_indices[rng.bounded(static_cast<uint32_t>(n_tr))];

        constexpr int H_OFF = 256;
        constexpr int H_BINS = 513; // scores in [-256..+256]
        std::vector<int64_t> hist(static_cast<size_t>(M) * H_BINS, 0);

        #pragma omp parallel
        {
            std::vector<int64_t> lhist(static_cast<size_t>(M) * H_BINS, 0);
            std::vector<TernaryPatch128> grid;
            #pragma omp for schedule(static)
            for (int ci = 0; ci < n_cal; ++ci) {
                const Image& im = imgs[cal_idx[ci]];
                zca.encode_image(im, grid);
                const int H2 = im.H / 2, W2 = im.W / 2;
                for (int by = 0; by < H2; ++by) {
                    const int y0 = by * 2, y1 = y0 + 1;
                    for (int bx = 0; bx < W2; ++bx) {
                        const int x0 = bx * 2, x1 = x0 + 1;
                        const TernaryPatch128 p00 = grid[static_cast<size_t>(y0) * im.W + x0];
                        const TernaryPatch128 p01 = grid[static_cast<size_t>(y0) * im.W + x1];
                        const TernaryPatch128 p10 = grid[static_cast<size_t>(y1) * im.W + x0];
                        const TernaryPatch128 p11 = grid[static_cast<size_t>(y1) * im.W + x1];
                        for (int m = 0; m < M; ++m) {
                            int mx = std::max({eval_clause_patch(m, p00), eval_clause_patch(m, p01),
                                               eval_clause_patch(m, p10), eval_clause_patch(m, p11)});
                            int b = std::clamp(mx + H_OFF, 0, H_BINS - 1);
                            ++lhist[static_cast<size_t>(m) * H_BINS + b];
                        }
                    }
                }
            }
            #pragma omp critical
            {
                for (size_t i = 0; i < hist.size(); ++i) hist[i] += lhist[i];
            }
        }

        double avg_lits = 0.0;
        for (int m = 0; m < M; ++m) {
            avg_lits += n_inc[m];
            const int64_t* hr = hist.data() + static_cast<size_t>(m) * H_BINS;
            int64_t tot = 0;
            for (int b = 0; b < H_BINS; ++b) tot += hr[b];
            int64_t t_lo = (tot * neg_pct) / 100;
            int64_t t_hi = (tot * (100 - pos_pct)) / 100;
            int64_t acc = 0;
            int vlo = -256, vhi = 256;
            bool got_lo = false, got_hi = false;
            for (int b = 0; b < H_BINS; ++b) {
                acc += hr[b];
                if (!got_lo && acc >= t_lo) { vlo = b - H_OFF; got_lo = true; }
                if (!got_hi && acc >= t_hi) { vhi = b - H_OFF; got_hi = true; break; }
            }
            if (vhi <= vlo) vhi = vlo + 1;
            thr_lo[m] = static_cast<int16_t>(vlo);
            thr_hi[m] = static_cast<int16_t>(vhi);
        }
        std::cout << "  [Layer1 P=" << zca.P << " M=" << M << "] avg_lits=" << (avg_lits / std::max(1, M))
                  << " | tau=" << zca.tau_q8 << " | pos/neg target=" << pos_pct << "%/" << neg_pct << "%\n" << std::flush;
    }

    // Fast pure-integer forward: encode image -> graded 2x2 ternary pool -> write M channels at [ch_off..ch_off+M)
    void encode_to_pooled_map(const Image& img, std::vector<TernaryPatch128>& patch_scratch,
                              TernaryMap& dst_map, int ch_off) const {
        zca.encode_image(img, patch_scratch);
        const int H2 = img.H / 2, W2 = img.W / 2;
        const int W = img.W;
        for (int by = 0; by < H2; ++by) {
            const int y0 = by * 2, y1 = y0 + 1;
            for (int bx = 0; bx < W2; ++bx) {
                const int x0 = bx * 2, x1 = x0 + 1;
                const TernaryPatch128 p00 = patch_scratch[static_cast<size_t>(y0) * W + x0];
                const TernaryPatch128 p01 = patch_scratch[static_cast<size_t>(y0) * W + x1];
                const TernaryPatch128 p10 = patch_scratch[static_cast<size_t>(y1) * W + x0];
                const TernaryPatch128 p11 = patch_scratch[static_cast<size_t>(y1) * W + x1];
                int8_t* dst = dst_map.pixel_ptr(by, bx) + ch_off;
                for (int m = 0; m < M; ++m) {
                    int mx = std::max({eval_clause_patch(m, p00), eval_clause_patch(m, p01),
                                       eval_clause_patch(m, p10), eval_clause_patch(m, p11)});
                    dst[m] = (mx >= thr_hi[m]) ? int8_t{1} : ((mx < thr_lo[m]) ? int8_t{-1} : int8_t{0});
                }
            }
        }
    }

    size_t compact_inference_bytes() const {
        // ZCA int16 matrix + packed clause masks (or literal lists) + int16 thresholds
        return zca.W_q10.size() * sizeof(int16_t)
             + static_cast<size_t>(M) * (zca.W64 * 16 + 4);
    }

    void save_bin(std::ostream& os) const {
        zca.save_bin(os);
        int hdr[4] = {M, mis_pen, max_inc_l1, S_l1};
        os.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        os.write(reinterpret_cast<const char*>(ta.data()), ta.size());
        os.write(reinterpret_cast<const char*>(thr_lo.data()), thr_lo.size() * sizeof(int16_t));
        os.write(reinterpret_cast<const char*>(thr_hi.data()), thr_hi.size() * sizeof(int16_t));
    }

    void load_bin(std::istream& is) {
        zca.load_bin(is);
        int hdr[4] = {};
        is.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        M = hdr[0]; mis_pen = hdr[1]; max_inc_l1 = hdr[2]; S_l1 = hdr[3];
        ta.resize(static_cast<size_t>(M) * zca.D_tot);
        inc_pos.assign(static_cast<size_t>(M) * 2, 0ULL);
        inc_neg.assign(static_cast<size_t>(M) * 2, 0ULL);
        n_inc.assign(M, 0);
        thr_lo.resize(M);
        thr_hi.resize(M);
        is.read(reinterpret_cast<char*>(ta.data()), ta.size());
        is.read(reinterpret_cast<char*>(thr_lo.data()), thr_lo.size() * sizeof(int16_t));
        is.read(reinterpret_cast<char*>(thr_hi.data()), thr_hi.size() * sizeof(int16_t));
        for (int m = 0; m < M; ++m) sync_clause_masks(m);
    }
};

} // namespace utm
