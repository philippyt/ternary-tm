#pragma once
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <string>
#include <vector>
#include "utm_conv_head.hpp"
#include "utm_model.hpp"
#include "utm_pure_l1.hpp"
#include "utm_pure_layered.hpp"
#include "utm_rng.hpp"
#include "utm_tensor.hpp"
#include "utm_vision.hpp"

namespace utm {

struct PureGreedy2Config {
    int num_classes = 10;
    int m_parts = 240;         // Diverse class-balanced L1 part clauses extracted onto 16x16
    int pos_pct = 18;          // Target % of +1 per part channel (train-only quantile calibrated)
    int neg_pct = 45;          // Target % of -1 per part channel (middle ~37% = Kleene unknown 0)
    bool use_cls_map = true;   // Append 2*num_classes calibrated spatial L1 class-evidence channels
    int zca_l1_m = 0;          // If >0, also fuse PureTMCompetitiveL1(P=4, M=zca_l1_m x 2 + 16 DC) ZCA parts into L2!
    int sup_zca_epochs = 0;    // Control C: if >0, refine PureTM-ZCA directly on train class labels before freezing!
    int sup_zca_prob_den = 4;
    int l1_tr_drop_den = 0;    // If >1, apply 1/den stochastic clause dropout on frozen L1 during L2 training ONLY
    bool use_l1_skip = true;   // Include frozen L1 vote during Joint L1+L2 JR
    int l1_skip_num = 1;       // Rational scaling for frozen L1 vote in joint score
    int l1_skip_den = 1;

    // Layer-2 Multi-Scale CSA Clause Budgets (total K_L2 = 14,000 for equal-size 14k+14k=28k!)
    int k_mid   = 3500;
    int k_d2    = 3000;
    int k_k5    = 3000;
    int k_wide  = 2000;
    int k_wide2 = 1500;
    int k_pyr   = 1000;

    int T_margin = 3600;
    int max_inc = 40;
    uint32_t spec_den = 128;
    int grade_cap = 4;
    int quad_cap = 6;
    int global_cap = 8;
    uint32_t drop_num = 1;
    uint32_t drop_den = 4;
    int neg_hard_pct = 75;
    int cutout_size = 3;
    bool use_subspace_routing = false;
    uint64_t seed = 42;
};

struct SelectedL1Part {
    int branch_idx = 0; // Index into L1.branches
    int head_idx   = 0; // 0=hires, 1=hires2, 2=mid, 3=coarse
    int clause_idx = 0;
    int cy_off     = 0; // Center-alignment offset onto 16x16 grid
    int cx_off     = 0;
    int thr_hi_s   = 1; // Train-calibrated shifted CSA threshold for +1
    int thr_lo_s   = 0; // Train-calibrated shifted CSA threshold for >= 0 (unknown)
    std::vector<int16_t> cls_w; // Frozen L1 global class weight W_swa[k, 11, y] (for spatial class map)
};

// Extracts balanced, zero-collapse, center-aligned 16x16 Kleene ternary part maps from ANY frozen UnifiedVisionTM!
struct L1PartExtractor {
    int num_classes = 10;
    int C_out = 0;
    bool use_cls_map = true;
    std::vector<SelectedL1Part> parts;
    // Per-class train-calibrated thresholds for spatial class-evidence map (2 channels/class: moderate & strong)
    std::vector<int32_t> cls_lo1, cls_hi1, cls_lo2, cls_hi2;

    static const ConvPatchHeadTM* get_head(const UnifiedVisionTM& l1, int br, int h) {
        const auto& b = l1.branches[br];
        if (h == 0 && b.has_hires)  return &b.hires_head;
        if (h == 1 && b.has_hires2) return &b.hires2_head;
        if (h == 2 && b.has_mid)    return &b.mid_head;
        if (h == 3 && b.has_coarse) return &b.coarse_head;
        return nullptr;
    }

    static ConvPatchHeadTM* get_head_mut(UnifiedVisionTM& l1, int br, int h) {
        auto& b = l1.branches[br];
        if (h == 0 && b.has_hires)  return &b.hires_head;
        if (h == 1 && b.has_hires2) return &b.hires2_head;
        if (h == 2 && b.has_mid)    return &b.mid_head;
        if (h == 3 && b.has_coarse) return &b.coarse_head;
        return nullptr;
    }

    static const ConvPatchHeadTM::ForwardCache* get_cache(const UnifiedVisionTM::Workspace& ws, int br, int h) {
        const auto& b = ws.br[br];
        if (h == 0) return &b.hires_c;
        if (h == 1) return &b.hires2_c;
        if (h == 2) return &b.mid_c;
        return &b.coarse_c;
    }

    static double lit_jaccard(const TernaryClauseBank& bank, int k1, int k2) {
        const uint16_t* a = bank.clause_lits_ptr(k1);
        const uint16_t* b = bank.clause_lits_ptr(k2);
        const int na = static_cast<int>(bank.inc_count[k1]);
        const int nb = static_cast<int>(bank.inc_count[k2]);
        if (na == 0 || nb == 0) return 0.0;
        int inter = 0;
        for (int i = 0; i < na; ++i) {
            uint16_t v = a[i];
            for (int j = 0; j < nb; ++j) if (b[j] == v) { ++inter; break; }
        }
        return static_cast<double>(inter) / std::max(1, na + nb - inter);
    }

    void fit(const UnifiedVisionTM& l1, const std::vector<Image>& imgs, const std::vector<int>& train_indices,
             int m_parts, int pos_pct, int neg_pct, bool with_cls_map, FastRNG& rng) {
        num_classes = l1.cfg.num_classes;
        use_cls_map = with_cls_map;
        parts.clear();

        // Collect all valid (branch, head) slots (h in 0..3: hires, hires2, mid, coarse — all natively on 16x16 grid!)
        struct HeadSlot { int br; int h; const ConvPatchHeadTM* ptr; int cy_off; int cx_off; };
        std::vector<HeadSlot> slots;
        for (int br = 0; br < static_cast<int>(l1.branches.size()); ++br) {
            for (int h = 0; h < 4; ++h) {
                const ConvPatchHeadTM* hp = get_head(l1, br, h);
                if (!hp || hp->G_grid > 256) continue;
                int off = 0;
                if (h == 0) off = 0;                      // 3x3 s2 d1 on 32x32 -> center (2*oy+1)/2 = oy
                else if (h == 1) off = 1;                 // 3x3 s2 d2 on 32x32 -> center (2*oy+2)/2 = oy+1
                else if (h == 2) off = 1;                 // 3x3 s1 d1 on 16x16 -> center oy+1
                else off = (hp->K_patch >= 5 || hp->dilation >= 2) ? 2 : 1; // coarse 5x5 or d2 -> center oy+2
                slots.push_back({br, h, hp, off, off});
            }
        }
        const int n_slots = static_cast<int>(slots.size());
        if (n_slots == 0) throw std::runtime_error("L1PartExtractor: no valid 16x16 heads in frozen L1!");

        // Select diverse, class-balanced discriminative clauses across all (branch, head) slots
        const int per_slot = std::max(num_classes, (m_parts + n_slots - 1) / n_slots);
        const int per_cls = std::max(1, per_slot / num_classes);

        for (const auto& sl : slots) {
            const ConvPatchHeadTM& H = *sl.ptr;
            const bool use_swa = (H.swa_count > 0 && H.W_swa.size() == H.W.size());
            const int16_t* Wp = use_swa ? H.W_swa.data() : H.W.data();

            // Rank clauses per preferred class by discriminative margin (top1 - top2 across all 12 bins)
            struct Cand { int k; int64_t score; };
            std::vector<std::vector<Cand>> by_cls(num_classes);
            for (int k = 0; k < H.K; ++k) {
                if (H.bank.inc_count[k] < 6) continue;
                std::vector<int64_t> cw(num_classes, 0);
                for (int q = 0; q < ConvPatchHeadTM::Q_BINS; ++q) {
                    const int16_t* wr = Wp + (static_cast<size_t>(k) * ConvPatchHeadTM::Q_BINS + q) * H.C_PAD;
                    int mult = (q == 11) ? 2 : 1;
                    for (int y = 0; y < num_classes; ++y) cw[y] += static_cast<int64_t>(mult) * wr[y];
                }
                int b1 = 0;
                int64_t s1 = cw[0], s2 = -9000000000LL;
                for (int y = 1; y < num_classes; ++y) {
                    if (cw[y] > s1) { s2 = s1; s1 = cw[y]; b1 = y; }
                    else if (cw[y] > s2) s2 = cw[y];
                }
                if (s1 > s2) by_cls[b1].push_back({k, s1 - s2});
            }

            std::vector<int> picked_in_slot;
            for (int y = 0; y < num_classes; ++y) {
                auto& vec = by_cls[y];
                std::sort(vec.begin(), vec.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
                int got = 0;
                for (const auto& cd : vec) {
                    if (got >= per_cls || static_cast<int>(parts.size()) >= m_parts) break;
                    bool dup = false;
                    for (int pk : picked_in_slot) {
                        if (lit_jaccard(H.bank, cd.k, pk) > 0.50) { dup = true; break; }
                    }
                    if (dup) continue;
                    picked_in_slot.push_back(cd.k);
                    SelectedL1Part sp;
                    sp.branch_idx = sl.br;
                    sp.head_idx   = sl.h;
                    sp.clause_idx = cd.k;
                    sp.cy_off     = sl.cy_off;
                    sp.cx_off     = sl.cx_off;
                    sp.cls_w.resize(num_classes, 0);
                    // Sum across all spatial bins (translation-invariant semantic affinity of this part!)
                    for (int q = 0; q < ConvPatchHeadTM::Q_BINS; ++q) {
                        const int16_t* wr = Wp + (static_cast<size_t>(cd.k) * ConvPatchHeadTM::Q_BINS + q) * H.C_PAD;
                        for (int c = 0; c < num_classes; ++c) sp.cls_w[c] = static_cast<int16_t>(std::clamp<int>(sp.cls_w[c] + wr[c] / 4, -2048, 2048));
                    }
                    parts.push_back(std::move(sp));
                    ++got;
                }
            }
        }

        const int M = static_cast<int>(parts.size());
        C_out = M + (use_cls_map ? (2 * num_classes) : 0);

        // Step 1: Calibrate exact shifted CSA score thresholds (thr_lo_s, thr_hi_s) strictly on 1,200 train images!
        const int n_tr = static_cast<int>(train_indices.size());
        const int n_cal = std::min(n_tr, 1200);
        std::vector<int> cal_idx(n_cal);
        for (int i = 0; i < n_cal; ++i) cal_idx[i] = train_indices[rng.bounded(static_cast<uint32_t>(n_tr))];

        constexpr int H_BINS = 256; // Shifted CSA scores S in [0..255]
        std::vector<int64_t> hist(static_cast<size_t>(M) * H_BINS, 0);
        #pragma omp parallel
        {
            UnifiedVisionTM::Workspace lws;
            std::vector<int64_t> lhist(static_cast<size_t>(M) * H_BINS, 0);
            int16_t sbuf[256];
            #pragma omp for schedule(static)
            for (int ci = 0; ci < n_cal; ++ci) {
                l1.forward(imgs[cal_idx[ci]], lws, 0ULL, true, 0, 0ULL);
                for (int m = 0; m < M; ++m) {
                    const auto& sp = parts[m];
                    const ConvPatchHeadTM* H = get_head(l1, sp.branch_idx, sp.head_idx);
                    const auto* C = get_cache(lws, sp.branch_idx, sp.head_idx);
                    H->bank.eval_clause_csa_shifted_scores_256(sp.clause_idx, C->bit_pair.data(), sbuf);
                    int64_t* hr = lhist.data() + static_cast<size_t>(m) * H_BINS;
                    for (int g = 0; g < H->G_grid; ++g) {
                        if ((H->valid_masks64[g >> 6] >> (g & 63)) & 1ULL) {
                            ++hr[std::clamp<int>(sbuf[g], 0, H_BINS - 1)];
                        }
                    }
                }
            }
            #pragma omp critical
            {
                for (size_t i = 0; i < hist.size(); ++i) hist[i] += lhist[i];
            }
        }

        for (int m = 0; m < M; ++m) {
            const int64_t* hr = hist.data() + static_cast<size_t>(m) * H_BINS;
            int64_t tot = 0;
            int min_b = H_BINS - 1, max_b = 0;
            for (int b = 0; b < H_BINS; ++b) {
                tot += hr[b];
                if (hr[b] > 0) { if (b < min_b) min_b = b; if (b > max_b) max_b = b; }
            }
            int64_t ql = (tot * neg_pct) / 100, qh = (tot * (100 - pos_pct)) / 100, acc = 0;
            int vlo = min_b, vhi = max_b;
            bool gl = false, gh = false;
            for (int b = min_b; b <= max_b; ++b) {
                acc += hr[b];
                if (!gl && acc >= ql) { vlo = b; gl = true; }
                if (!gh && acc >= qh) { vhi = b; gh = true; break; }
            }
            if (max_b > min_b) {
                if (vhi <= min_b) vhi = min_b + 1;
                if (vhi <= vlo) {
                    if (vlo > min_b) vlo = vhi - 1;
                    else vhi = std::min(max_b, vlo + 1);
                }
            }
            parts[m].thr_lo_s = vlo;
            parts[m].thr_hi_s = vhi;
        }

        // Step 2: Calibrate spatial class-evidence map thresholds strictly on 600 train images!
        if (use_cls_map) {
            cls_lo1.assign(num_classes, 0); cls_hi1.assign(num_classes, 1);
            cls_lo2.assign(num_classes, 1); cls_hi2.assign(num_classes, 2);
            const int n_c2 = std::min(n_cal, 600);
            std::vector<std::vector<int32_t>> samples(num_classes);
            for (int y = 0; y < num_classes; ++y) samples[y].reserve(static_cast<size_t>(n_c2) * 256);

            #pragma omp parallel
            {
                UnifiedVisionTM::Workspace lws;
                std::vector<std::vector<int32_t>> lsam(num_classes);
                TernaryMap tmp_m;
                std::vector<int32_t> ev_buf;
                #pragma omp for schedule(static)
                for (int ci = 0; ci < n_c2; ++ci) {
                    l1.forward(imgs[cal_idx[ci]], lws, 0ULL, true, 0, 0ULL);
                    eval_parts_and_evidence(l1, lws, tmp_m, ev_buf, false);
                    for (int idx = 0; idx < 256; ++idx) {
                        for (int y = 0; y < num_classes; ++y)
                            lsam[y].push_back(ev_buf[static_cast<size_t>(idx) * num_classes + y]);
                    }
                }
                #pragma omp critical
                {
                    for (int y = 0; y < num_classes; ++y)
                        samples[y].insert(samples[y].end(), lsam[y].begin(), lsam[y].end());
                }
            }
            for (int y = 0; y < num_classes; ++y) {
                auto& v = samples[y];
                std::sort(v.begin(), v.end());
                const size_t n = v.size();
                if (n < 10) continue;
                // Channel 1 (moderate): ~45% -1 / 35% 0 / 20% +1
                cls_lo1[y] = v[(n * 45) / 100];
                cls_hi1[y] = std::max(cls_lo1[y] + 1, v[(n * 80) / 100]);
                // Channel 2 (strong):   ~60% -1 / 30% 0 / 10% +1
                cls_lo2[y] = v[(n * 60) / 100];
                cls_hi2[y] = std::max(cls_lo2[y] + 1, v[(n * 90) / 100]);
            }
        }

        std::cout << "  [L1PartExtractor] selected M=" << M << " diverse L1 clauses"
                  << (use_cls_map ? (" + " + std::to_string(2 * num_classes) + " spatial class-evidence ch") : "")
                  << " -> C_l2_in=" << C_out << "\n" << std::flush;
    }

    // Ultra-fast AVX2 bit-parallel CSA extraction onto 16x16 x C_out (reuses L1's already-built bit_pair!)
    void eval_parts_and_evidence(const UnifiedVisionTM& l1, const UnifiedVisionTM::Workspace& lws,
                                 TernaryMap& out16, std::vector<int32_t>& ev_buf, bool emit_cls_trits = true) const {
        const int M = static_cast<int>(parts.size());
        out16.resize(16, 16, C_out);
        // Default border cells to 0 (Kleene unknown!)
        std::fill(out16.data.begin(), out16.data.end(), int8_t{0});
        if (use_cls_map) ev_buf.assign(static_cast<size_t>(256) * num_classes, 0);

        alignas(32) uint64_t pos_m[4], ge_lo_m[4];
        for (int m = 0; m < M; ++m) {
            const auto& sp = parts[m];
            const ConvPatchHeadTM* H = get_head(l1, sp.branch_idx, sp.head_idx);
            const auto* C = get_cache(lws, sp.branch_idx, sp.head_idx);
            H->bank.eval_clause_csa_trit_masks_custom(sp.clause_idx, C->bit_pair.data(),
                                                      H->valid_masks64, sp.thr_hi_s, sp.thr_lo_s,
                                                      pos_m, ge_lo_m);
            const int sW = H->sW;
            const int16_t* cw = sp.cls_w.data();
            for (int w = 0; w < 4; ++w) {
                uint64_t vm = H->valid_masks64[w];
                uint64_t pm = pos_m[w];
                uint64_t lm = ge_lo_m[w];
                const int g_base = w * 64;
                while (vm) {
                    int bit = ctz64(vm);
                    vm &= vm - 1ULL;
                    int g = g_base + bit;
                    int oy = g / sW, ox = g % sW;
                    int by = oy + sp.cy_off, bx = ox + sp.cx_off;
                    if (by < 0 || by >= 16 || bx < 0 || bx >= 16) continue;
                    uint64_t bmask = 1ULL << bit;
                    int8_t tr = (pm & bmask) ? int8_t{1} : ((lm & bmask) ? int8_t{0} : int8_t{-1});
                    out16.pixel_ptr(by, bx)[m] = tr;
                    if (use_cls_map && tr != 0) {
                        int32_t* er = ev_buf.data() + static_cast<size_t>(by * 16 + bx) * num_classes;
                        if (tr > 0) {
                            for (int y = 0; y < num_classes; ++y) er[y] += static_cast<int32_t>(cw[y]) * 2;
                        } else {
                            for (int y = 0; y < num_classes; ++y) er[y] -= static_cast<int32_t>(cw[y]);
                        }
                    }
                }
            }
        }
        if (use_cls_map && emit_cls_trits) {
            for (int by = 0; by < 16; ++by) {
                for (int bx = 0; bx < 16; ++bx) {
                    const int32_t* er = ev_buf.data() + static_cast<size_t>(by * 16 + bx) * num_classes;
                    int8_t* dst = out16.pixel_ptr(by, bx) + M;
                    for (int y = 0; y < num_classes; ++y) {
                        int32_t v = er[y];
                        dst[2 * y + 0] = (v >= cls_hi1[y]) ? int8_t{1} : ((v < cls_lo1[y]) ? int8_t{-1} : int8_t{0});
                        dst[2 * y + 1] = (v >= cls_hi2[y]) ? int8_t{1} : ((v < cls_lo2[y]) ? int8_t{-1} : int8_t{0});
                    }
                }
            }
        }
    }

    size_t compact_bytes() const {
        return parts.size() * 6 + (use_cls_map ? (parts.size() * num_classes * 2 + num_classes * 16) : 0);
    }

    // Re-calibrate shifted CSA thresholds strictly on 1,200 train images after top-down L1 updates (Arm B)
    void recalibrate_thresholds(const UnifiedVisionTM& l1, const std::vector<Image>& imgs,
                                const std::vector<int>& train_indices, int pos_pct, int neg_pct, FastRNG& rng) {
        const int M = static_cast<int>(parts.size());
        const int n_tr = static_cast<int>(train_indices.size());
        const int n_cal = std::min(n_tr, 1200);
        std::vector<int> cal_idx(n_cal);
        for (int i = 0; i < n_cal; ++i) cal_idx[i] = train_indices[rng.bounded(static_cast<uint32_t>(n_tr))];
        constexpr int H_BINS = 256;
        std::vector<int64_t> hist(static_cast<size_t>(M) * H_BINS, 0);
        #pragma omp parallel
        {
            UnifiedVisionTM::Workspace lws;
            std::vector<int64_t> lhist(static_cast<size_t>(M) * H_BINS, 0);
            int16_t sbuf[256];
            #pragma omp for schedule(static)
            for (int ci = 0; ci < n_cal; ++ci) {
                l1.forward(imgs[cal_idx[ci]], lws, 0ULL, true, 0, 0ULL);
                for (int m = 0; m < M; ++m) {
                    const auto& sp = parts[m];
                    const ConvPatchHeadTM* H = get_head(l1, sp.branch_idx, sp.head_idx);
                    const auto* C = get_cache(lws, sp.branch_idx, sp.head_idx);
                    H->bank.eval_clause_csa_shifted_scores_256(sp.clause_idx, C->bit_pair.data(), sbuf);
                    int64_t* hr = lhist.data() + static_cast<size_t>(m) * H_BINS;
                    for (int g = 0; g < H->G_grid; ++g)
                        if ((H->valid_masks64[g >> 6] >> (g & 63)) & 1ULL)
                            ++hr[std::clamp<int>(sbuf[g], 0, H_BINS - 1)];
                }
            }
            #pragma omp critical
            {
                for (size_t i = 0; i < hist.size(); ++i) hist[i] += lhist[i];
            }
        }
        for (int m = 0; m < M; ++m) {
            const int64_t* hr = hist.data() + static_cast<size_t>(m) * H_BINS;
            int64_t tot = 0; int min_b = H_BINS - 1, max_b = 0;
            for (int b = 0; b < H_BINS; ++b) { tot += hr[b]; if (hr[b] > 0) { if (b < min_b) min_b = b; if (b > max_b) max_b = b; } }
            int64_t ql = (tot * neg_pct) / 100, qh = (tot * (100 - pos_pct)) / 100, acc = 0;
            int vlo = min_b, vhi = max_b; bool gl = false, gh = false;
            for (int b = min_b; b <= max_b; ++b) {
                acc += hr[b];
                if (!gl && acc >= ql) { vlo = b; gl = true; }
                if (!gh && acc >= qh) { vhi = b; gh = true; break; }
            }
            if (max_b > min_b) {
                if (vhi <= min_b) vhi = min_b + 1;
                if (vhi <= vlo) { if (vlo > min_b) vlo = vhi - 1; else vhi = std::min(max_b, vlo + 1); }
            }
            parts[m].thr_lo_s = vlo;
            parts[m].thr_hi_s = vhi;
        }
    }
};

// Goal 2 Engine: Frozen Pure-Tsetlin Layer 1 (UnifiedVisionTM) + Pure-Tsetlin Layer 2 (CSA heads)
// Beats Layer 1 alone at EXACT EQUAL total clause budget & stripped MB!
struct PureGreedy2TM {
    PureGreedy2Config cfg;
    UnifiedVisionTM l1;
    L1PartExtractor extractor;
    PureTMCompetitiveL1 zca_l1;
    bool has_zca_l1 = false;
    int C_l2 = 0;
    bool pyr_use_m4 = false;

    ConvPatchHeadTM l2_mid;
    ConvPatchHeadTM l2_d2;
    ConvPatchHeadTM l2_k5;
    ConvPatchHeadTM l2_wide;
    ConvPatchHeadTM l2_wide2;
    FlatPyrHeadTM   l2_pyr;
    bool has_mid = false, has_d2 = false, has_k5 = false;
    bool has_wide = false, has_wide2 = false, has_pyr = false;

    std::vector<int32_t> joint_bias;
    std::vector<int64_t> joint_bias_acc;
    int joint_swa_count = 0;
    bool joint_swa_equal_mode = false;

    std::vector<int32_t> train_mean_offset;
    bool has_train_centring = false;

    struct Workspace {
        UnifiedVisionTM::Workspace l1_ws;
        std::vector<int32_t> ev_buf;
        std::vector<TernaryPatch128> zca_pbuf;
        TernaryMap m1_ext, m1_zca, m1, m2, m4;
        ChannelPlane p1, p2;
        BitChannelPlane bp1;
        ConvPatchHeadTM::ForwardCache mid_c, d2_c, k5_c, wide_c, wide2_c;
        FlatPyrHeadTM::ForwardCache pyr_c;
        std::vector<int> l1_scores;
        std::vector<int> l2_scores;
        std::vector<int> joint_scores;
    };

    void build_l2_input_map(const Image& img, const UnifiedVisionTM::Workspace& l1_ws,
                            std::vector<int32_t>& ev_buf, std::vector<TernaryPatch128>& zca_pbuf,
                            TernaryMap& m1_ext, TernaryMap& m1_zca, TernaryMap& out16) const {
        if (!has_zca_l1) {
            extractor.eval_parts_and_evidence(l1, l1_ws, out16, ev_buf, true);
            return;
        }
        extractor.eval_parts_and_evidence(l1, l1_ws, m1_ext, ev_buf, true);
        zca_l1.encode_to_16x16(img, zca_pbuf, m1_zca);
        out16.resize(16, 16, C_l2);
        const int c1 = m1_ext.C, c2 = m1_zca.C;
        for (int y = 0; y < 16; ++y) {
            for (int x = 0; x < 16; ++x) {
                int8_t* dst = out16.pixel_ptr(y, x);
                std::copy_n(m1_ext.pixel_ptr(y, x), c1, dst);
                std::copy_n(m1_zca.pixel_ptr(y, x), c2, dst + c1);
            }
        }
    }

    void freeze_l1_and_init_l2(const PureGreedy2Config& c,
                               const std::vector<Image>& tr_imgs, const std::vector<int>& train_indices,
                               const std::vector<Image>& val_imgs) {
        cfg = c;
        l1.prepare_swa_weights();
        if (cfg.l1_tr_drop_den > 1) l1.set_drop(1U, static_cast<uint32_t>(cfg.l1_tr_drop_den));
        else l1.set_drop(0, 0);
        FastRNG rng(cfg.seed + 7777ULL);

        extractor.fit(l1, tr_imgs, train_indices, cfg.m_parts, cfg.pos_pct, cfg.neg_pct, cfg.use_cls_map, rng);
        C_l2 = extractor.C_out;
        has_zca_l1 = (cfg.zca_l1_m > 0);
        if (has_zca_l1) {
            zca_l1.fit_unsupervised(tr_imgs, train_indices, cfg.zca_l1_m, 4, true, 45, 0.1,
                                    1, 72, 400000, 15, 47, true, rng, true, 175, true);
            if (cfg.sup_zca_epochs > 0) {
                std::cout << "  [Control C] Refining PureTM-ZCA directly on class labels (" << cfg.sup_zca_epochs << " ep)...\n" << std::flush;
                zca_l1.fit_supervised_refine(tr_imgs, train_indices, cfg.num_classes,
                                             cfg.sup_zca_epochs, cfg.sup_zca_prob_den, rng);
            }
            C_l2 += zca_l1.C_out;
        }

        // MANDATORY PRE-L2 SANITY GATE: Verify balanced trits (ZERO 98% -1 collapse) + informative linear probe!
        run_l1_trit_and_linear_probe(has_zca_l1 ? "Frozen-L1+PureTM-ZCA" : "Frozen-L1-PartMaps",
                                     tr_imgs, train_indices, val_imgs,
                                     cfg.num_classes, C_l2,
                                     [&](const Image& im, TernaryMap& out) {
                                         UnifiedVisionTM::Workspace lws;
                                         std::vector<int32_t> ev;
                                         std::vector<TernaryPatch128> zp;
                                         TernaryMap me, mz;
                                         l1.forward(im, lws, 0ULL, true, 0, 0ULL);
                                         build_l2_input_map(im, lws, ev, zp, me, mz, out);
                                     }, 12);

        const int h1 = 16, w1 = 16, h2 = 8, w2 = 8, h4 = 4, w4 = 4;
        pyr_use_m4 = ((h2 * w2 + 21) * C_l2 >= 32000);
        has_mid   = (cfg.k_mid > 0);
        has_d2    = (cfg.k_d2 > 0);
        has_k5    = (cfg.k_k5 > 0);
        has_wide  = (cfg.k_wide > 0);
        has_wide2 = (cfg.k_wide2 > 0);
        has_pyr   = (cfg.k_pyr > 0);

        if (has_mid)   l2_mid.init(cfg.num_classes, cfg.k_mid, h1, w1, C_l2, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 1);
        if (has_d2)    l2_d2.init(cfg.num_classes, cfg.k_d2, h1, w1, C_l2, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 2);
        if (has_k5)    l2_k5.init(cfg.num_classes, cfg.k_k5, h1, w1, C_l2, 5, 1, rng, cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 1);
        if (has_wide)  l2_wide.init(cfg.num_classes, cfg.k_wide, h2, w2, C_l2, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 1);
        if (has_wide2) l2_wide2.init(cfg.num_classes, cfg.k_wide2, h2, w2, C_l2, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 2);
        if (has_pyr) {
            l2_pyr.init(cfg.num_classes, cfg.k_pyr, pyr_use_m4 ? h4 : h2, pyr_use_m4 ? w4 : w2, C_l2, rng,
                        std::max(300, cfg.T_margin / 3), 128, cfg.spec_den, 128, 1, 4, 16,
                        cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing);
        }
        joint_bias.assign(cfg.num_classes, 0);
        joint_bias_acc.assign(cfg.num_classes, 0);
        joint_swa_count = 0;
        joint_swa_equal_mode = false;
        train_mean_offset.assign(cfg.num_classes, 0);
        has_train_centring = false;
    }

    int total_l2_clauses() const {
        return (has_mid ? l2_mid.K : 0) + (has_d2 ? l2_d2.K : 0) + (has_k5 ? l2_k5.K : 0)
             + (has_wide ? l2_wide.K : 0) + (has_wide2 ? l2_wide2.K : 0) + (has_pyr ? l2_pyr.K : 0);
    }

    size_t l2_compact_bytes() const {
        size_t b = extractor.compact_bytes() + (has_zca_l1 ? zca_l1.compact_inference_bytes() : 0);
        if (has_mid) b += l2_mid.compact_inference_bytes();
        if (has_d2) b += l2_d2.compact_inference_bytes();
        if (has_k5) b += l2_k5.compact_inference_bytes();
        if (has_wide) b += l2_wide.compact_inference_bytes();
        if (has_wide2) b += l2_wide2.compact_inference_bytes();
        if (has_pyr) b += l2_pyr.compact_inference_bytes();
        return b;
    }

    size_t total_compact_bytes() const { return l1.compact_inference_bytes() + l2_compact_bytes(); }

    int forward_l2(const Image& img, Workspace& ws, uint64_t l2_drop_seed, bool l2_use_swa,
                   bool include_l1_skip, int cutout_sz = 0, uint64_t cut_seed = 0,
                   bool apply_centring = false) const {
        // Frozen Layer 1 forward (uses frozen SWA weights; optional stochastic L1 dropout during L2 training ONLY!)
        uint64_t l1_dseed = (l2_drop_seed != 0 && cfg.l1_tr_drop_den > 1) ? (l2_drop_seed ^ 0xA5A5A5A5ULL) : 0ULL;
        l1.forward(img, ws.l1_ws, l1_dseed, true, 0, 0ULL);
        ws.l1_scores = ws.l1_ws.scores;

        // Extract balanced 16x16 Kleene ternary part maps from frozen Layer 1 (+ optional PureTM-ZCA!)
        build_l2_input_map(img, ws.l1_ws, ws.ev_buf, ws.zca_pbuf, ws.m1_ext, ws.m1_zca, ws.m1);
        if (cutout_sz > 0 && cut_seed != 0) {
            FastRNG crng(cut_seed);
            if (crng.next_u32() & 1U) apply_kleene_cutout(ws.m1, crng, cutout_sz);
        }

        PureTMLayeredModel::pool_2x2_nonsat(ws.m1, ws.m2);
        if (has_pyr && pyr_use_m4) PureTMLayeredModel::pool_2x2_nonsat(ws.m2, ws.m4);

        const bool is_tr = (l2_drop_seed != 0);
        if (has_mid || has_d2 || has_k5) {
            ws.bp1.build_stride1(ws.m1);
            if (has_mid) l2_mid.forward_csa(ws.m1, ws.bp1, ws.mid_c, is_tr ? (l2_drop_seed ^ 0x1111ULL) : 0ULL, l2_use_swa);
            if (has_d2)  l2_d2.forward_csa(ws.m1, ws.bp1, ws.d2_c,  is_tr ? (l2_drop_seed ^ 0x2222ULL) : 0ULL, l2_use_swa);
            if (has_k5)  l2_k5.forward_csa(ws.m1, ws.bp1, ws.k5_c,  is_tr ? (l2_drop_seed ^ 0x3333ULL) : 0ULL, l2_use_swa);
        }
        if (has_wide || has_wide2) {
            ws.p2.build_stride1(ws.m2);
            if (has_wide)  l2_wide.forward(ws.m2, ws.p2, ws.wide_c,   is_tr ? (l2_drop_seed ^ 0x4444ULL) : 0ULL, l2_use_swa);
            if (has_wide2) l2_wide2.forward(ws.m2, ws.p2, ws.wide2_c, is_tr ? (l2_drop_seed ^ 0x5555ULL) : 0ULL, l2_use_swa);
        }
        if (has_pyr) l2_pyr.forward(pyr_use_m4 ? ws.m4 : ws.m2, ws.pyr_c, is_tr ? (l2_drop_seed ^ 0x6666ULL) : 0ULL, l2_use_swa);

        ws.l2_scores.assign(cfg.num_classes, 0);
        ws.joint_scores.assign(cfg.num_classes, 0);
        for (int y = 0; y < cfg.num_classes; ++y) {
            int jb = (l2_use_swa && joint_swa_count > 0)
                   ? (joint_swa_equal_mode ? static_cast<int>(joint_bias_acc[y] / joint_swa_count)
                                           : static_cast<int>((joint_bias_acc[y] + 8) >> 4))
                   : joint_bias[y];
            int s2 = 0;
            if (has_mid)   s2 += ws.mid_c.class_scores[y];
            if (has_d2)    s2 += ws.d2_c.class_scores[y];
            if (has_k5)    s2 += ws.k5_c.class_scores[y];
            if (has_wide)  s2 += ws.wide_c.class_scores[y];
            if (has_wide2) s2 += ws.wide2_c.class_scores[y];
            if (has_pyr)   s2 += ws.pyr_c.class_scores[y] * 3;
            ws.l2_scores[y] = s2;

            int sj = s2 + jb;
            if (include_l1_skip && cfg.use_l1_skip) {
                sj += static_cast<int>((static_cast<int64_t>(ws.l1_scores[y]) * cfg.l1_skip_num) / std::max(1, cfg.l1_skip_den));
            }
            if (apply_centring && has_train_centring) sj -= train_mean_offset[y];
            ws.joint_scores[y] = sj;
        }
        int best_y = 0;
        for (int y = 1; y < cfg.num_classes; ++y) if (ws.joint_scores[y] > ws.joint_scores[best_y]) best_y = y;
        return best_y;
    }

    int forward_tta(const Image& img, Workspace& ws, bool l2_use_swa, bool include_l1_skip,
                    int num_views, bool allow_flip, bool zero_border, bool apply_centring = false,
                    std::vector<int32_t>* out_joint = nullptr,
                    std::vector<int32_t>* out_l2_solo = nullptr,
                    std::vector<int32_t>* out_l1_solo = nullptr) const {
        std::vector<int64_t> tot_j(cfg.num_classes, 0), tot_l2(cfg.num_classes, 0), tot_l1(cfg.num_classes, 0);
        auto add_v = [&](const Image& v, int w) {
            forward_l2(v, ws, 0ULL, l2_use_swa, include_l1_skip, 0, 0ULL, apply_centring);
            for (int y = 0; y < cfg.num_classes; ++y) {
                tot_j[y]  += static_cast<int64_t>(w) * ws.joint_scores[y];
                tot_l2[y] += static_cast<int64_t>(w) * ws.l2_scores[y];
                tot_l1[y] += static_cast<int64_t>(w) * ws.l1_scores[y];
            }
        };
        int base_w = (num_views >= 5) ? 2 : 1;
        add_v(img, base_w);
        if (num_views >= 2 && allow_flip) {
            Image fl = flip_horizontal(img);
            add_v(fl, base_w);
            if (num_views >= 6) {
                add_v(shift_image(img, -2, 0), 1); add_v(shift_image(img, +2, 0), 1);
                add_v(shift_image(fl, -2, 0), 1);  add_v(shift_image(fl, +2, 0), 1);
            }
            if (num_views >= 10) {
                add_v(shift_image(img, 0, -2), 1); add_v(shift_image(img, 0, +2), 1);
                add_v(shift_image(fl, 0, -2), 1);  add_v(shift_image(fl, 0, +2), 1);
            }
            if (num_views >= 14) {
                add_v(shift_image(img, +1, +1), 1); add_v(shift_image(fl, +1, +1), 1);
                add_v(affine_image_int(img, -5, 1060, 0, 0, 0, zero_border), 1);
                add_v(affine_image_int(img, +5, 1060, 0, 0, 0, zero_border), 1);
            }
        }
        auto copy_vec = [&](const std::vector<int64_t>& src, std::vector<int32_t>* dst) {
            if (!dst) return;
            dst->resize(cfg.num_classes);
            for (int y = 0; y < cfg.num_classes; ++y) (*dst)[y] = static_cast<int32_t>(src[y]);
        };
        copy_vec(tot_j, out_joint);
        copy_vec(tot_l2, out_l2_solo);
        copy_vec(tot_l1, out_l1_solo);
        int best_y = 0;
        for (int y = 1; y < cfg.num_classes; ++y) if (tot_j[y] > tot_j[best_y]) best_y = y;
        return best_y;
    }

    void compute_train_centring(const std::vector<Image>& imgs, const std::vector<int>& train_indices,
                                bool l2_use_swa, bool include_l1_skip, int max_samples = 5000) {
        if (l2_use_swa) prepare_l2_swa();
        const int n_tr = static_cast<int>(train_indices.size());
        const int n_sub = std::min(n_tr, max_samples);
        const int stride = std::max(1, n_tr / n_sub);
        std::vector<int64_t> sum(cfg.num_classes, 0);
        int cnt = 0;
        #pragma omp parallel
        {
            Workspace lws;
            std::vector<int64_t> lsum(cfg.num_classes, 0);
            int lcnt = 0;
            #pragma omp for schedule(static)
            for (int k = 0; k < n_sub; ++k) {
                int idx = train_indices[(k * stride) % n_tr];
                forward_l2(imgs[idx], lws, 0ULL, l2_use_swa, include_l1_skip, 0, 0ULL, false);
                for (int y = 0; y < cfg.num_classes; ++y) lsum[y] += lws.joint_scores[y];
                ++lcnt;
            }
            #pragma omp critical
            {
                for (int y = 0; y < cfg.num_classes; ++y) sum[y] += lsum[y];
                cnt += lcnt;
            }
        }
        int64_t grand = 0;
        for (int y = 0; y < cfg.num_classes; ++y) grand += sum[y];
        int64_t gmean = grand / std::max<int64_t>(1, static_cast<int64_t>(cnt) * cfg.num_classes);
        train_mean_offset.assign(cfg.num_classes, 0);
        for (int y = 0; y < cfg.num_classes; ++y)
            train_mean_offset[y] = static_cast<int32_t>(sum[y] / std::max(1, cnt) - gmean);
        has_train_centring = true;
    }

    // Solo Layer-2 TR (frozen L1 untouched!)
    void backward_batch_l2_tr(const Image* imgs, const Workspace* ws_arr, int B, FastRNG& rng,
                              int comb_T = 0, int comb_pct = 0) {
        std::vector<uint64_t> h_seeds(6);
        for (int h = 0; h < 6; ++h) h_seeds[h] = rng.next_u64() | 1ULL;
        const int nth = std::min(omp_get_max_threads(), 6);
        #pragma omp parallel num_threads(nth)
        {
            std::vector<int8_t> tmp_p;
            #pragma omp for schedule(dynamic, 1)
            for (int h = 0; h < 6; ++h) {
                FastRNG hr(h_seeds[h]);
                for (int b = 0; b < B; ++b) {
                    const int* cs = (comb_pct > 0 && comb_T > 0) ? ws_arr[b].l2_scores.data() : nullptr;
                    if (h == 0 && has_mid)        l2_mid.backward_and_update(imgs[b].label, ws_arr[b].mid_c, hr, cs, comb_T, comb_pct, &tmp_p);
                    else if (h == 1 && has_d2)    l2_d2.backward_and_update(imgs[b].label, ws_arr[b].d2_c, hr, cs, comb_T, comb_pct, &tmp_p);
                    else if (h == 2 && has_k5)    l2_k5.backward_and_update(imgs[b].label, ws_arr[b].k5_c, hr, cs, comb_T, comb_pct, &tmp_p);
                    else if (h == 3 && has_wide)  l2_wide.backward_and_update(imgs[b].label, ws_arr[b].wide_c, hr, cs, comb_T, comb_pct, &tmp_p);
                    else if (h == 4 && has_wide2) l2_wide2.backward_and_update(imgs[b].label, ws_arr[b].wide2_c, hr, cs, comb_T, comb_pct, &tmp_p);
                    else if (h == 5 && has_pyr)   l2_pyr.backward_and_update(imgs[b].label, ws_arr[b].pyr_c, hr, cs, comb_T, comb_pct);
                }
            }
        }
    }

    // Pure Tsetlin ±1 Stochastic JR on Layer 2 weights (+ joint_bias) using either L2-solo or Joint (Frozen-L1 + L2) score!
    void backward_batch_l2_tm_jr(const Image* imgs, const Workspace* ws_arr, int B, FastRNG& rng,
                                 int T_jr, int w_max_lim, bool use_joint_score) {
        const uint32_t p_den = static_cast<uint32_t>(std::max(2, 2 * T_jr));
        std::vector<uint32_t> p_pos(B, 0), p_neg(B, 0);
        std::vector<int> neg_cls(B, 0);
        const int blim = T_jr * 8;
        for (int b = 0; b < B; ++b) {
            const int tl = imgs[b].label;
            const auto& sc = use_joint_score ? ws_arr[b].joint_scores : ws_arr[b].l2_scores;
            int hw = (tl + 1) % cfg.num_classes, hs = -2000000000;
            for (int y = 0; y < cfg.num_classes; ++y)
                if (y != tl && sc[y] > hs) { hs = sc[y]; hw = y; }
            int ny = hw;
            if (static_cast<int>(rng.bounded(100U)) >= cfg.neg_hard_pct) {
                int r = static_cast<int>(rng.bounded(static_cast<uint32_t>(cfg.num_classes - 1)));
                ny = (r >= tl) ? (r + 1) : r;
            }
            neg_cls[b] = ny;
            p_pos[b] = static_cast<uint32_t>(T_jr - std::clamp(sc[tl], -T_jr, T_jr));
            p_neg[b] = static_cast<uint32_t>(T_jr + std::clamp(sc[ny], -T_jr, T_jr));
            if (use_joint_score) {
                if (p_pos[b] > 0 && rng.bernoulli(p_pos[b], p_den)) joint_bias[tl] = std::clamp(joint_bias[tl] + 1, -blim, blim);
                if (p_neg[b] > 0 && rng.bernoulli(p_neg[b], p_den)) joint_bias[ny] = std::clamp(joint_bias[ny] - 1, -blim, blim);
            }
        }
        std::vector<uint64_t> h_seeds(6);
        for (int h = 0; h < 6; ++h) h_seeds[h] = rng.next_u64() | 1ULL;
        const int nth = std::min(omp_get_max_threads(), 6);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
        for (int h = 0; h < 6; ++h) {
            FastRNG hr(h_seeds[h]);
            for (int b = 0; b < B; ++b) {
                auto step = [&](int y, bool is_pos, uint32_t pn) {
                    if (pn == 0) return;
                    if (h == 0 && has_mid)        l2_mid.update_tm_weights(y, is_pos, ws_arr[b].mid_c, pn, p_den, w_max_lim, hr);
                    else if (h == 1 && has_d2)    l2_d2.update_tm_weights(y, is_pos, ws_arr[b].d2_c, pn, p_den, w_max_lim, hr);
                    else if (h == 2 && has_k5)    l2_k5.update_tm_weights(y, is_pos, ws_arr[b].k5_c, pn, p_den, w_max_lim, hr);
                    else if (h == 3 && has_wide)  l2_wide.update_tm_weights(y, is_pos, ws_arr[b].wide_c, pn, p_den, w_max_lim, hr);
                    else if (h == 4 && has_wide2) l2_wide2.update_tm_weights(y, is_pos, ws_arr[b].wide2_c, pn, p_den, w_max_lim, hr);
                    else if (h == 5 && has_pyr)   l2_pyr.update_tm_weights(y, is_pos, ws_arr[b].pyr_c, pn, p_den, w_max_lim, hr);
                };
                step(imgs[b].label, true,  p_pos[b]);
                step(neg_cls[b],    false, p_neg[b]);
            }
        }
    }

    void set_l2_drop(uint32_t num, uint32_t den) {
        if (has_mid)   { l2_mid.drop_num = num;   l2_mid.drop_den = den; }
        if (has_d2)    { l2_d2.drop_num = num;    l2_d2.drop_den = den; }
        if (has_k5)    { l2_k5.drop_num = num;    l2_k5.drop_den = den; }
        if (has_wide)  { l2_wide.drop_num = num;  l2_wide.drop_den = den; }
        if (has_wide2) { l2_wide2.drop_num = num; l2_wide2.drop_den = den; }
        if (has_pyr)   { l2_pyr.drop_num = num;   l2_pyr.drop_den = den; }
    }

    void reset_l2_swa(bool equal_weight) {
        if (has_mid)   l2_mid.reset_swa(equal_weight);
        if (has_d2)    l2_d2.reset_swa(equal_weight);
        if (has_k5)    l2_k5.reset_swa(equal_weight);
        if (has_wide)  l2_wide.reset_swa(equal_weight);
        if (has_wide2) l2_wide2.reset_swa(equal_weight);
        if (has_pyr)   l2_pyr.reset_swa(equal_weight);
        std::fill(joint_bias_acc.begin(), joint_bias_acc.end(), 0);
        joint_swa_count = 0;
        joint_swa_equal_mode = equal_weight;
    }

    void accumulate_l2_swa() {
        if (has_mid)   l2_mid.accumulate_swa();
        if (has_d2)    l2_d2.accumulate_swa();
        if (has_k5)    l2_k5.accumulate_swa();
        if (has_wide)  l2_wide.accumulate_swa();
        if (has_wide2) l2_wide2.accumulate_swa();
        if (has_pyr)   l2_pyr.accumulate_swa();
        if (joint_swa_equal_mode) {
            for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] += joint_bias[y];
        } else if (joint_swa_count == 0) {
            for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] = static_cast<int64_t>(joint_bias[y]) << 4;
        } else {
            for (int y = 0; y < cfg.num_classes; ++y)
                joint_bias_acc[y] += (((static_cast<int64_t>(joint_bias[y]) << 4) - joint_bias_acc[y]) >> 3);
        }
        ++joint_swa_count;
    }

    void prepare_l2_swa() {
        if (has_mid)   l2_mid.prepare_swa_weights();
        if (has_d2)    l2_d2.prepare_swa_weights();
        if (has_k5)    l2_k5.prepare_swa_weights();
        if (has_wide)  l2_wide.prepare_swa_weights();
        if (has_wide2) l2_wide2.prepare_swa_weights();
        if (has_pyr)   l2_pyr.prepare_swa_weights();
    }

    void decay_l2_weights(int div) {
        if (has_mid)   l2_mid.decay_weights(div);
        if (has_d2)    l2_d2.decay_weights(div);
        if (has_k5)    l2_k5.decay_weights(div);
        if (has_wide)  l2_wide.decay_weights(div);
        if (has_wide2) l2_wide2.decay_weights(div);
        if (has_pyr)   l2_pyr.decay_weights(div);
    }

    struct TopDownStats {
        int64_t zca_t1 = 0, zca_t2 = 0, l1_t1 = 0, l1_t2 = 0;
    };

    // Symbolic Top-Down Tsetlin Credit Assignment (Arm A: ZCA only; Arm B: ZCA + L1's M extracted clauses).
    // Uses consensus per-(channel, 16x16 cell) votes, prefers Kleene 0 (unknown) for Type II single-literal repair,
    // exact sign inversion for negated L2 literals, and exact 2x2 max-pool + polarity-twin routing!
    void topdown_l1_batch(const Image* imgs, const Workspace* ws_arr, int B, FastRNG& rng,
                          int T_jr, bool update_zca, bool update_l1_parts, int td_prob_den,
                          TopDownStats& stats) {
        const uint32_t p_den = static_cast<uint32_t>(std::max(2, 2 * T_jr));
        const int M_l1 = static_cast<int>(extractor.parts.size());
        const int zca_off = extractor.C_out;
        const int zca_ch_end = has_zca_l1 ? (zca_off + (zca_l1.twin_pol ? 2 * zca_l1.M : zca_l1.M)) : zca_off;
        const bool fast_sym = has_zca_l1 && zca_l1.ac_only_mode && (zca_l1.mis_pen == 1);

        std::vector<int16_t> td_vote(static_cast<size_t>(C_l2) * 256);
        std::vector<int> unk_idx, mat_idx;
        std::vector<int8_t> tmp_l1_patch;
        unk_idx.reserve(64); mat_idx.reserve(64);

        auto scan_l2_head = [&](const ConvPatchHeadTM& H, const ConvPatchHeadTM::ForwardCache& C,
                                const TernaryMap& m1, int tl, int ny, uint32_t pp, uint32_t pn) {
            const bool use_swa = (H.swa_count > 0 && H.W_swa.size() == H.W.size());
            const int16_t* Wp = use_swa ? H.W_swa.data() : H.W.data();
            const int C_half = H.C_in / 2;
            const int H_dim = H.K_patch * H.K_patch * C_half;
            const int half_k = H.K_patch / 2;

            auto decode_lit = [&](uint16_t lit, int oy, int ox, int& ch, int& by, int& bx, bool& want_pos) -> bool {
                int f = static_cast<int>(lit >> 1);
                if (f >= H_dim && f < H_dim + 6) return false; // location tag
                want_pos = ((lit & 1U) == 0);
                int hi = (f < H_dim) ? 0 : 1;
                int loc = (hi == 0) ? f : (f - H_dim - 6);
                int pidx = loc / C_half;
                ch = hi * C_half + (loc % C_half);
                if (!((update_l1_parts && ch < M_l1) || (update_zca && ch >= zca_off && ch < zca_ch_end))) return false;
                int dy = (pidx / H.K_patch) - half_k;
                int dx = (pidx % H.K_patch) - half_k;
                by = H.sy + oy + dy * H.dilation;
                bx = H.sx + ox + dx * H.dilation;
                return (by >= 0 && by < 16 && bx >= 0 && bx < 16);
            };

            // Case 1: Missed positive L2 clauses supporting tl (sample ~1/4 of tl's clauses for speed)
            if (pp > 0) {
                for (int k = tl; k < H.K; k += cfg.num_classes) {
                    if (C.clause_fired[k]) continue;
                    const int16_t* wb = Wp + (static_cast<size_t>(k) * ConvPatchHeadTM::Q_BINS + 11) * H.C_PAD;
                    if (wb[tl] < 8) continue;
                    if (rng.bounded(4U) != 0 || rng.bounded(p_den) >= pp) continue;
                    const uint16_t* lits = H.bank.clause_lits_ptr(k);
                    const int inc = static_cast<int>(H.bank.inc_count[k]);
                    if (inc == 0) continue;
                    // Pick best-matching cell among 4 random valid cells ("closest to firing")
                    int best_oy = 0, best_ox = 0, best_sc = -99999;
                    for (int t = 0; t < 4; ++t) {
                        int oy = static_cast<int>(rng.bounded(static_cast<uint32_t>(H.oH)));
                        int ox = static_cast<int>(rng.bounded(static_cast<uint32_t>(H.oW)));
                        int sc = 0;
                        for (int i = 0; i < inc; ++i) {
                            int ch, by, bx; bool wp;
                            if (!decode_lit(lits[i], oy, ox, ch, by, bx, wp)) continue;
                            int8_t v = m1.pixel_ptr(by, bx)[ch];
                            if (v == 0) continue;
                            if (wp ? (v > 0) : (v < 0)) sc += 1; else sc -= 2;
                        }
                        if (sc > best_sc) { best_sc = sc; best_oy = oy; best_ox = ox; }
                    }
                    for (int i = 0; i < inc; ++i) {
                        int ch, by, bx; bool wp;
                        if (!decode_lit(lits[i], best_oy, best_ox, ch, by, bx, wp)) continue;
                        int8_t v = m1.pixel_ptr(by, bx)[ch];
                        if (wp ? (v <= 0) : (v >= 0)) {
                            td_vote[static_cast<size_t>(ch) * 256 + by * 16 + bx] += static_cast<int16_t>(wp ? 1 : -1);
                        }
                    }
                }
            }

            // Case 2: False positive L2 clauses supporting wrong class ny (fired wrongly -> flip ONE Kleene-0 part!)
            if (pn > 0) {
                for (int k : C.active_clauses) {
                    const int16_t* wb = Wp + (static_cast<size_t>(k) * ConvPatchHeadTM::Q_BINS + 11) * H.C_PAD;
                    if (wb[ny] < 8) continue;
                    if (rng.bounded(2U) != 0 || rng.bounded(p_den) >= pn) continue;
                    int g = static_cast<int>(C.best_g[k]);
                    if (g < 0 || g >= H.G_grid) continue;
                    int oy = H.grid_oy[g], ox = H.grid_ox[g];
                    const uint16_t* lits = H.bank.clause_lits_ptr(k);
                    const int inc = static_cast<int>(H.bank.inc_count[k]);
                    unk_idx.clear(); mat_idx.clear();
                    for (int i = 0; i < inc; ++i) {
                        int ch, by, bx; bool wp;
                        if (!decode_lit(lits[i], oy, ox, ch, by, bx, wp)) continue;
                        int8_t v = m1.pixel_ptr(by, bx)[ch];
                        if (v == 0) unk_idx.push_back(i);
                        else if (wp ? (v > 0) : (v < 0)) mat_idx.push_back(i);
                    }
                    const auto& pool = !unk_idx.empty() ? unk_idx : mat_idx;
                    if (pool.empty()) continue;
                    int pick_i = pool[rng.bounded(static_cast<uint32_t>(pool.size()))];
                    int ch, by, bx; bool wp;
                    if (decode_lit(lits[pick_i], oy, ox, ch, by, bx, wp)) {
                        // Invert sign: if +ch -> send Type II (-1) to drop 0 -> -1; if ~ch -> send Type I (+1) to push 0 -> +1!
                        td_vote[static_cast<size_t>(ch) * 256 + by * 16 + bx] += static_cast<int16_t>(wp ? -1 : 1);
                    }
                }
            }
        };

        for (int b = 0; b < B; ++b) {
            const int tl = imgs[b].label;
            const auto& sc = ws_arr[b].joint_scores;
            int ny = (tl + 1) % cfg.num_classes, hs = -2000000000;
            for (int y = 0; y < cfg.num_classes; ++y)
                if (y != tl && sc[y] > hs) { hs = sc[y]; ny = y; }
            uint32_t pp = static_cast<uint32_t>(T_jr - std::clamp(sc[tl], -T_jr, T_jr));
            uint32_t pn = static_cast<uint32_t>(T_jr + std::clamp(sc[ny], -T_jr, T_jr));
            if (pp == 0 && pn == 0) continue;

            std::fill(td_vote.begin(), td_vote.end(), int16_t{0});
            if (has_mid) scan_l2_head(l2_mid, ws_arr[b].mid_c, ws_arr[b].m1, tl, ny, pp, pn);
            if (has_d2)  scan_l2_head(l2_d2,  ws_arr[b].d2_c,  ws_arr[b].m1, tl, ny, pp, pn);
            if (has_k5)  scan_l2_head(l2_k5,  ws_arr[b].k5_c,  ws_arr[b].m1, tl, ny, pp, pn);

            // Apply consensus top-down updates into PureTM-ZCA (Arm A & Arm B)
            if (update_zca && has_zca_l1) {
                const int W_im = imgs[b].W;
                for (int m = 0; m < zca_l1.M; ++m) {
                    int best_v = 0, best_abs = 0, best_cell = 0;
                    bool best_neg_twin = false;
                    const int cp = zca_off + (zca_l1.twin_pol ? 2 * m : m);
                    const int16_t* vp = td_vote.data() + static_cast<size_t>(cp) * 256;
                    for (int c = 0; c < 256; ++c) {
                        int av = vp[c] < 0 ? -vp[c] : vp[c];
                        if (av > best_abs) { best_abs = av; best_v = vp[c]; best_cell = c; best_neg_twin = false; }
                    }
                    if (zca_l1.twin_pol) {
                        const int16_t* vn = td_vote.data() + static_cast<size_t>(cp + 1) * 256;
                        for (int c = 0; c < 256; ++c) {
                            int av = vn[c] < 0 ? -vn[c] : vn[c];
                            if (av > best_abs) { best_abs = av; best_v = vn[c]; best_cell = c; best_neg_twin = true; }
                        }
                    }
                    if (best_abs < 2 || rng.bounded(static_cast<uint32_t>(std::max(1, td_prob_den))) != 0) continue;
                    int by = best_cell >> 4, bx = best_cell & 15;
                    int y0 = by * 2, x0 = bx * 2;
                    int pix[4] = {y0 * W_im + x0, y0 * W_im + x0 + 1, (y0 + 1) * W_im + x0, (y0 + 1) * W_im + x0 + 1};
                    int ap = 0, best_ps = -999999;
                    for (int q = 0; q < 4; ++q) {
                        int sv = best_neg_twin ? (fast_sym ? -zca_l1.eval_pos(m, ws_arr[b].zca_pbuf[pix[q]])
                                                           : zca_l1.eval_neg_twin(m, ws_arr[b].zca_pbuf[pix[q]]))
                                               : zca_l1.eval_pos(m, ws_arr[b].zca_pbuf[pix[q]]);
                        if (sv > best_ps) { best_ps = sv; ap = q; }
                    }
                    if (best_v > 0) { zca_l1.type1_update(m, ws_arr[b].zca_pbuf[pix[ap]], best_neg_twin, rng); ++stats.zca_t1; }
                    else            { zca_l1.type2_update(m, ws_arr[b].zca_pbuf[pix[ap]], best_neg_twin, rng); ++stats.zca_t2; }
                }
            }

            // Apply gentle consensus top-down updates into L1's M extracted clauses (Arm B ONLY)
            if (update_l1_parts) {
                for (int m = 0; m < M_l1; ++m) {
                    const int16_t* vm = td_vote.data() + static_cast<size_t>(m) * 256;
                    int best_v = 0, best_abs = 0, best_cell = 0;
                    for (int c = 0; c < 256; ++c) {
                        int av = vm[c] < 0 ? -vm[c] : vm[c];
                        if (av > best_abs) { best_abs = av; best_v = vm[c]; best_cell = c; }
                    }
                    if (best_abs < 2 || rng.bounded(static_cast<uint32_t>(std::max(1, td_prob_den * 2))) != 0) continue;
                    const auto& sp = extractor.parts[m];
                    ConvPatchHeadTM* H = L1PartExtractor::get_head_mut(l1, sp.branch_idx, sp.head_idx);
                    const auto* C = L1PartExtractor::get_cache(ws_arr[b].l1_ws, sp.branch_idx, sp.head_idx);
                    if (!H || !C || !C->in_map_ptr) continue;
                    int oy = (best_cell >> 4) - sp.cy_off;
                    int ox = (best_cell & 15) - sp.cx_off;
                    if (oy < 0 || oy >= H->oH || ox < 0 || ox >= H->oW) continue;
                    tmp_l1_patch.resize(H->D_total);
                    extract_halfmajor_patch_i8(*C->in_map_ptr, H->K_patch, H->dilation,
                                               H->sy + oy * H->stride, H->sx + ox * H->stride,
                                               oy, ox, H->oH, H->oW, tmp_l1_patch.data());
                    if (best_v > 0) { H->bank.feedback_type1_avx2(sp.clause_idx, 1, tmp_l1_patch.data(), rng); ++stats.l1_t1; }
                    else            { H->bank.feedback_type2_avx2(sp.clause_idx, tmp_l1_patch.data(), rng);    ++stats.l1_t2; }
                }
            }
        }
    }
};

} // namespace utm
