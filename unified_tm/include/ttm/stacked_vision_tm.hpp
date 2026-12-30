#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>
#include "ttm/conv_head.hpp"
#include "ttm/patch_encoder.hpp"
#include "ttm/rng.hpp"
#include "ttm/tensor.hpp"
#include "ttm/vision_tm.hpp"

namespace ttm {

struct StackedVisionConfig {
    int num_classes = 10;
    int m_parts = 240;
    int pos_pct = 18;
    int neg_pct = 45;
    bool use_cls_map = true;
    int patch_filters = 128;
    int stage1_drop_den = 4;
    bool use_stage1_skip = true;
    int skip_num = 1;
    int skip_den = 1;

    int k_mid   = 10500;
    int k_d2    = 9000;
    int k_k5    = 9000;
    int k_wide  = 6000;
    int k_wide2 = 4500;
    int k_pyr   = 3000;

    int T_margin = 7600;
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

struct SelectedPart {
    int branch_idx = 0;
    int head_idx   = 0;
    int clause_idx = 0;
    int cy_off     = 0;
    int cx_off     = 0;
    int thr_hi_s   = 1;
    int thr_lo_s   = 0;
    std::vector<int16_t> cls_w;
};

struct PartExtractor {
    int num_classes = 10;
    int C_out = 0;
    bool use_cls_map = true;
    std::vector<SelectedPart> parts;
    std::vector<int32_t> cls_lo1, cls_hi1, cls_lo2, cls_hi2;

    static const ConvHead* get_head(const VisionTM& l1, int br, int h) {
        const auto& b = l1.branches[br];
        if (h == 0 && b.has_hires)  return &b.hires_head;
        if (h == 1 && b.has_hires2) return &b.hires2_head;
        if (h == 2 && b.has_mid)    return &b.mid_head;
        if (h == 3 && b.has_coarse) return &b.coarse_head;
        return nullptr;
    }

    static const ConvHead::ForwardCache* get_cache(const VisionTM::Workspace& ws, int br, int h) {
        const auto& b = ws.br[br];
        if (h == 0) return &b.hires_c;
        if (h == 1) return &b.hires2_c;
        if (h == 2) return &b.mid_c;
        return &b.coarse_c;
    }

    static double lit_jaccard(const ClauseBank& bank, int k1, int k2) {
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

    void fit(const VisionTM& l1, const std::vector<Image>& imgs, const std::vector<int>& train_indices,
             int m_parts, int pos_pct, int neg_pct, bool with_cls_map, FastRNG& rng) {
        num_classes = l1.cfg.num_classes;
        use_cls_map = with_cls_map;
        parts.clear();

        struct HeadSlot { int br; int h; const ConvHead* ptr; int cy_off; int cx_off; };
        std::vector<HeadSlot> slots;
        for (int br = 0; br < static_cast<int>(l1.branches.size()); ++br) {
            for (int h = 0; h < 4; ++h) {
                const ConvHead* hp = get_head(l1, br, h);
                if (!hp || hp->G_grid > 256) continue;
                int off = 0;
                if (h == 0) off = 0;
                else if (h == 1) off = 1;
                else if (h == 2) off = 1;
                else off = (hp->K_patch >= 5 || hp->dilation >= 2) ? 2 : 1;
                slots.push_back({br, h, hp, off, off});
            }
        }
        const int n_slots = static_cast<int>(slots.size());
        if (n_slots == 0) throw std::runtime_error("PartExtractor: no valid 16x16 heads in Stage 1");

        const int per_slot = std::max(num_classes, (m_parts + n_slots - 1) / n_slots);
        const int per_cls = std::max(1, per_slot / num_classes);

        for (const auto& sl : slots) {
            const ConvHead& H = *sl.ptr;
            const bool use_swa = (H.swa_count > 0 && H.W_swa.size() == H.W.size());
            const int16_t* Wp = use_swa ? H.W_swa.data() : H.W.data();

            struct Cand { int k; int64_t score; };
            std::vector<std::vector<Cand>> by_cls(num_classes);
            for (int k = 0; k < H.K; ++k) {
                if (H.bank.inc_count[k] < 6) continue;
                std::vector<int64_t> cw(num_classes, 0);
                for (int q = 0; q < ConvHead::Q_BINS; ++q) {
                    const int16_t* wr = Wp + (static_cast<size_t>(k) * ConvHead::Q_BINS + q) * H.C_PAD;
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
                    SelectedPart sp;
                    sp.branch_idx = sl.br;
                    sp.head_idx   = sl.h;
                    sp.clause_idx = cd.k;
                    sp.cy_off     = sl.cy_off;
                    sp.cx_off     = sl.cx_off;
                    sp.cls_w.resize(num_classes, 0);
                    for (int q = 0; q < ConvHead::Q_BINS; ++q) {
                        const int16_t* wr = Wp + (static_cast<size_t>(cd.k) * ConvHead::Q_BINS + q) * H.C_PAD;
                        for (int c = 0; c < num_classes; ++c) sp.cls_w[c] = static_cast<int16_t>(std::clamp<int>(sp.cls_w[c] + wr[c] / 4, -2048, 2048));
                    }
                    parts.push_back(std::move(sp));
                    ++got;
                }
            }
        }

        if (parts.size() & 1) parts.pop_back();
        const int M = static_cast<int>(parts.size());
        C_out = M + (use_cls_map ? (2 * num_classes) : 0);

        const int n_tr = static_cast<int>(train_indices.size());
        const int n_cal = std::min(n_tr, 1200);
        std::vector<int> cal_idx(n_cal);
        for (int i = 0; i < n_cal; ++i) cal_idx[i] = train_indices[rng.bounded(static_cast<uint32_t>(n_tr))];

        constexpr int H_BINS = 256;
        std::vector<int64_t> hist(static_cast<size_t>(M) * H_BINS, 0);
        #pragma omp parallel
        {
            VisionTM::Workspace lws;
            std::vector<int64_t> lhist(static_cast<size_t>(M) * H_BINS, 0);
            int16_t sbuf[256];
            #pragma omp for schedule(static)
            for (int ci = 0; ci < n_cal; ++ci) {
                l1.forward_l1_bit_pairs_only(imgs[cal_idx[ci]], lws);
                for (int m = 0; m < M; ++m) {
                    const auto& sp = parts[m];
                    const ConvHead* H = get_head(l1, sp.branch_idx, sp.head_idx);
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

        if (use_cls_map) {
            cls_lo1.assign(num_classes, 0); cls_hi1.assign(num_classes, 1);
            cls_lo2.assign(num_classes, 1); cls_hi2.assign(num_classes, 2);
            const int n_c2 = std::min(n_cal, 600);
            std::vector<std::vector<int32_t>> samples(num_classes);
            for (int y = 0; y < num_classes; ++y) samples[y].reserve(static_cast<size_t>(n_c2) * 256);

            #pragma omp parallel
            {
                VisionTM::Workspace lws;
                std::vector<std::vector<int32_t>> lsam(num_classes);
                TernaryMap tmp_m;
                std::vector<int32_t> ev_buf;
                #pragma omp for schedule(static)
                for (int ci = 0; ci < n_c2; ++ci) {
                    l1.forward_l1_bit_pairs_only(imgs[cal_idx[ci]], lws);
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
                cls_lo1[y] = v[(n * 45) / 100];
                cls_hi1[y] = std::max(cls_lo1[y] + 1, v[(n * 80) / 100]);
                cls_lo2[y] = v[(n * 60) / 100];
                cls_hi2[y] = std::max(cls_lo2[y] + 1, v[(n * 90) / 100]);
            }
        }

        std::cout << "  [PartExtractor] parts=" << M
                  << (use_cls_map ? (" class_maps=" + std::to_string(2 * num_classes)) : "")
                  << " channels=" << C_out << "\n" << std::flush;
    }

    void eval_parts_and_evidence(const VisionTM& l1, const VisionTM::Workspace& lws,
                                 TernaryMap& out16, std::vector<int32_t>& ev_buf, bool emit_cls_trits = true) const {
        const int M = static_cast<int>(parts.size());
        out16.resize(16, 16, C_out);
        std::fill(out16.data.begin(), out16.data.end(), int8_t{0});
        if (use_cls_map) ev_buf.assign(static_cast<size_t>(256) * num_classes, 0);

        alignas(32) uint64_t pos_m[4], ge_lo_m[4];
        for (int m = 0; m < M; ++m) {
            const auto& sp = parts[m];
            const ConvHead* H = get_head(l1, sp.branch_idx, sp.head_idx);
            const auto* C = get_cache(lws, sp.branch_idx, sp.head_idx);
            H->bank.eval_clause_csa_trit_masks_custom(sp.clause_idx, C->bit_pair.data(),
                                                      H->valid_masks64, sp.thr_hi_s, sp.thr_lo_s,
                                                      pos_m, ge_lo_m);
            const int sW = H->sW;
            const int16_t* cw = sp.cls_w.data();
            const int cy_off = sp.cy_off, cx_off = sp.cx_off;
            const bool fast_c10 = use_cls_map && (num_classes == 10);
            alignas(32) int32_t cw2[8], cw1[8];
            int32_t cw2_8 = 0, cw2_9 = 0, cw1_8 = 0, cw1_9 = 0;
            if (fast_c10) {
                for (int y = 0; y < 8; ++y) { cw2[y] = static_cast<int32_t>(cw[y]) * 2; cw1[y] = static_cast<int32_t>(cw[y]); }
                cw2_8 = static_cast<int32_t>(cw[8]) * 2; cw2_9 = static_cast<int32_t>(cw[9]) * 2;
                cw1_8 = static_cast<int32_t>(cw[8]);     cw1_9 = static_cast<int32_t>(cw[9]);
            }
            const __m256i v_cw2 = fast_c10 ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw2)) : _mm256_setzero_si256();
            const __m256i v_cw1 = fast_c10 ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw1)) : _mm256_setzero_si256();
            const int16_t* g_oy = H->grid_oy.data();
            const int16_t* g_ox = H->grid_ox.data();
            const int g_lim = static_cast<int>(H->grid_oy.size());
            const int s_stride = H->stride;
            const int sx_off = H->sx;
            for (int w = 0; w < 4; ++w) {
                uint64_t vm = H->valid_masks64[w];
                uint64_t pm = pos_m[w];
                uint64_t lm = ge_lo_m[w];
                const int g_base = w * 64;
                while (vm) {
                    int bit = ctz64(vm);
                    vm &= vm - 1ULL;
                    int g = g_base + bit;
                    int oy = (g < g_lim) ? static_cast<int>(g_oy[g]) : (g / sW);
                    int ox = (g < g_lim) ? (s_stride == 1 ? (static_cast<int>(g_ox[g]) + sx_off) : static_cast<int>(g_ox[g])) : (g % sW);
                    int by = oy + cy_off, bx = ox + cx_off;
                    if (by < 0 || by >= 16 || bx < 0 || bx >= 16) continue;
                    uint64_t bmask = 1ULL << bit;
                    int8_t tr = (pm & bmask) ? int8_t{1} : ((lm & bmask) ? int8_t{0} : int8_t{-1});
                    out16.pixel_ptr(by, bx)[m] = tr;
                    if (use_cls_map && tr != 0) {
                        int32_t* er = ev_buf.data() + static_cast<size_t>(by * 16 + bx) * num_classes;
                        if (fast_c10) {
                            __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(er));
                            if (tr > 0) {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(er), _mm256_add_epi32(cur, v_cw2));
                                er[8] += cw2_8; er[9] += cw2_9;
                            } else {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(er), _mm256_sub_epi32(cur, v_cw1));
                                er[8] -= cw1_8; er[9] -= cw1_9;
                            }
                        } else if (tr > 0) {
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

    void save_bin(std::ostream& os) const {
        int hdr[4] = {num_classes, C_out, use_cls_map ? 1 : 0, static_cast<int>(parts.size())};
        os.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        for (const auto& sp : parts) {
            int ph[7] = {sp.branch_idx, sp.head_idx, sp.clause_idx, sp.cy_off, sp.cx_off, sp.thr_hi_s, sp.thr_lo_s};
            os.write(reinterpret_cast<const char*>(ph), sizeof(ph));
            os.write(reinterpret_cast<const char*>(sp.cls_w.data()), static_cast<size_t>(num_classes) * sizeof(int16_t));
        }
        if (use_cls_map) {
            os.write(reinterpret_cast<const char*>(cls_lo1.data()), static_cast<size_t>(num_classes) * sizeof(int32_t));
            os.write(reinterpret_cast<const char*>(cls_hi1.data()), static_cast<size_t>(num_classes) * sizeof(int32_t));
            os.write(reinterpret_cast<const char*>(cls_lo2.data()), static_cast<size_t>(num_classes) * sizeof(int32_t));
            os.write(reinterpret_cast<const char*>(cls_hi2.data()), static_cast<size_t>(num_classes) * sizeof(int32_t));
        }
    }

    void load_bin(std::istream& is) {
        int hdr[4] = {};
        is.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        num_classes = hdr[0]; C_out = hdr[1]; use_cls_map = (hdr[2] != 0);
        const int M = hdr[3];
        parts.resize(M);
        for (int m = 0; m < M; ++m) {
            int ph[7] = {};
            is.read(reinterpret_cast<char*>(ph), sizeof(ph));
            parts[m].branch_idx = ph[0]; parts[m].head_idx = ph[1]; parts[m].clause_idx = ph[2];
            parts[m].cy_off = ph[3]; parts[m].cx_off = ph[4];
            parts[m].thr_hi_s = ph[5]; parts[m].thr_lo_s = ph[6];
            parts[m].cls_w.resize(num_classes);
            is.read(reinterpret_cast<char*>(parts[m].cls_w.data()), static_cast<size_t>(num_classes) * sizeof(int16_t));
        }
        if (use_cls_map) {
            cls_lo1.resize(num_classes); cls_hi1.resize(num_classes);
            cls_lo2.resize(num_classes); cls_hi2.resize(num_classes);
            is.read(reinterpret_cast<char*>(cls_lo1.data()), static_cast<size_t>(num_classes) * sizeof(int32_t));
            is.read(reinterpret_cast<char*>(cls_hi1.data()), static_cast<size_t>(num_classes) * sizeof(int32_t));
            is.read(reinterpret_cast<char*>(cls_lo2.data()), static_cast<size_t>(num_classes) * sizeof(int32_t));
            is.read(reinterpret_cast<char*>(cls_hi2.data()), static_cast<size_t>(num_classes) * sizeof(int32_t));
        } else {
            cls_lo1.clear(); cls_hi1.clear(); cls_lo2.clear(); cls_hi2.clear();
        }
    }
};

struct StackedVisionTM {
    StackedVisionConfig cfg;
    VisionTM stage1;
    PartExtractor extractor;
    WhitenedPatchEncoder patch_enc;
    bool has_patch_enc = false;
    int C_stage2 = 0;
    bool pyr_use_m4 = false;

    ConvHead    s2_mid;
    ConvHead    s2_d2;
    ConvHead    s2_k5;
    ConvHead    s2_wide;
    ConvHead    s2_wide2;
    PyramidHead s2_pyr;
    bool has_mid = false, has_d2 = false, has_k5 = false;
    bool has_wide = false, has_wide2 = false, has_pyr = false;

    std::vector<int32_t> joint_bias;
    std::vector<int64_t> joint_bias_acc;
    int joint_swa_count = 0;
    bool joint_swa_equal_mode = false;

    std::vector<int32_t> train_mean_offset;
    bool has_train_centring = false;

    struct ThreadScratch {
        VisionTM::Workspace s1_ws;
        std::vector<int32_t> ev_buf;
        std::vector<TernaryPatch128> zca_pbuf;
        TernaryMap m1_ext, m1_zca;
        BitChannelPlane bp1;
        ChannelPlane p2;
        std::vector<uint64_t> ext_bp;
    };

    struct Workspace {
        VisionTM::Workspace s1_ws;
        std::vector<int32_t> ev_buf;
        std::vector<TernaryPatch128> zca_pbuf;
        TernaryMap m1_ext, m1_zca, m1, m2, m4;
        ChannelPlane p1, p2;
        BitChannelPlane bp1;
        std::vector<uint64_t> ext_bp;
        ConvHead::ForwardCache mid_c, d2_c, k5_c, wide_c, wide2_c;
        PyramidHead::ForwardCache pyr_c;
        std::vector<int> s1_scores;
        std::vector<int> s2_scores;
        std::vector<int> joint_scores;
    };

    void build_stage2_input(const Image& img, const VisionTM::Workspace& s1_ws,
                            std::vector<int32_t>& ev_buf, std::vector<TernaryPatch128>& zca_pbuf,
                            TernaryMap& m1_ext, TernaryMap& m1_zca, TernaryMap& out16) const {
        if (!has_patch_enc) {
            extractor.eval_parts_and_evidence(stage1, s1_ws, out16, ev_buf, true);
            return;
        }
        extractor.eval_parts_and_evidence(stage1, s1_ws, m1_ext, ev_buf, true);
        patch_enc.encode_to_16x16(img, zca_pbuf, m1_zca);
        out16.resize(16, 16, C_stage2);
        const int c1 = m1_ext.C, c2 = m1_zca.C;
        const int zy0 = (16 - m1_zca.H) / 2;
        const int zx0 = (16 - m1_zca.W) / 2;
        for (int y = 0; y < 16; ++y) {
            int zy = y - zy0;
            bool y_ok = (zy >= 0 && zy < m1_zca.H);
            for (int x = 0; x < 16; ++x) {
                int8_t* dst = out16.pixel_ptr(y, x);
                std::copy_n(m1_ext.pixel_ptr(y, x), c1, dst);
                int zx = x - zx0;
                if (y_ok && zx >= 0 && zx < m1_zca.W) {
                    std::copy_n(m1_zca.pixel_ptr(zy, zx), c2, dst + c1);
                }
            }
        }
    }

    void freeze_stage1_and_init_stage2(const StackedVisionConfig& c,
                                       const std::vector<Image>& tr_imgs, const std::vector<int>& train_indices,
                                       const std::vector<Image>& val_imgs, bool run_linear_probe = true) {
        cfg = c;
        stage1.prepare_swa_weights();
        if (cfg.stage1_drop_den > 1) stage1.set_drop(1U, static_cast<uint32_t>(cfg.stage1_drop_den));
        else stage1.set_drop(0, 0);
        FastRNG rng(cfg.seed + 7777ULL);

        extractor.fit(stage1, tr_imgs, train_indices, cfg.m_parts, cfg.pos_pct, cfg.neg_pct, cfg.use_cls_map, rng);
        C_stage2 = extractor.C_out;
        has_patch_enc = (cfg.patch_filters > 0);
        if (has_patch_enc) {
            patch_enc.fit_unsupervised(tr_imgs, train_indices, cfg.patch_filters, 4, true, 45, 0.1,
                                       1, 72, 400000, 15, 47, true, rng, true, 175, true);
            C_stage2 += patch_enc.C_out;
        }

        if (run_linear_probe && !val_imgs.empty()) {
            run_probe("stage2_input", tr_imgs, train_indices, val_imgs,
                      cfg.num_classes, C_stage2,
                      [&](const Image& im, TernaryMap& out) {
                          VisionTM::Workspace lws;
                          std::vector<int32_t> ev;
                          std::vector<TernaryPatch128> zp;
                          TernaryMap me, mz;
                          stage1.forward_l1_bit_pairs_only(im, lws);
                          build_stage2_input(im, lws, ev, zp, me, mz, out);
                      }, 12);
        }

        init_stage2_heads(rng);
    }

    void init_stage2_heads(FastRNG& rng) {
        const int h1 = 16, w1 = 16, h2 = 8, w2 = 8, h4 = 4, w4 = 4;
        pyr_use_m4 = ((h2 * w2 + 21) * C_stage2 >= 32000);
        has_mid   = (cfg.k_mid > 0);
        has_d2    = (cfg.k_d2 > 0);
        has_k5    = (cfg.k_k5 > 0);
        has_wide  = (cfg.k_wide > 0);
        has_wide2 = (cfg.k_wide2 > 0);
        has_pyr   = (cfg.k_pyr > 0);

        if (has_mid)   s2_mid.init(cfg.num_classes, cfg.k_mid, h1, w1, C_stage2, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 1);
        if (has_d2)    s2_d2.init(cfg.num_classes, cfg.k_d2, h1, w1, C_stage2, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 2);
        if (has_k5)    s2_k5.init(cfg.num_classes, cfg.k_k5, h1, w1, C_stage2, 5, 1, rng, cfg.T_margin, 128, cfg.spec_den, cfg.max_inc, 1, 2, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 1);
        if (has_wide)  s2_wide.init(cfg.num_classes, cfg.k_wide, h2, w2, C_stage2, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 1);
        if (has_wide2) s2_wide2.init(cfg.num_classes, cfg.k_wide2, h2, w2, C_stage2, 3, 1, rng, cfg.T_margin, 128, cfg.spec_den, std::min(48, cfg.max_inc + 4), 2, 5, cfg.grade_cap, cfg.quad_cap, cfg.global_cap, cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct, cfg.use_subspace_routing, 2);
        if (has_pyr) {
            s2_pyr.init(cfg.num_classes, cfg.k_pyr, pyr_use_m4 ? h4 : h2, pyr_use_m4 ? w4 : w2, C_stage2, rng,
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

    int total_stage2_clauses() const {
        return (has_mid ? s2_mid.K : 0) + (has_d2 ? s2_d2.K : 0) + (has_k5 ? s2_k5.K : 0)
             + (has_wide ? s2_wide.K : 0) + (has_wide2 ? s2_wide2.K : 0) + (has_pyr ? s2_pyr.K : 0);
    }

    int total_clauses() const { return stage1.total_clauses() + total_stage2_clauses(); }

    size_t stage2_compact_bytes() const {
        size_t b = extractor.compact_bytes() + (has_patch_enc ? patch_enc.compact_inference_bytes() : 0);
        if (has_mid) b += s2_mid.compact_inference_bytes();
        if (has_d2) b += s2_d2.compact_inference_bytes();
        if (has_k5) b += s2_k5.compact_inference_bytes();
        if (has_wide) b += s2_wide.compact_inference_bytes();
        if (has_wide2) b += s2_wide2.compact_inference_bytes();
        if (has_pyr) b += s2_pyr.compact_inference_bytes();
        return b;
    }

    size_t total_compact_bytes() const { return stage1.compact_inference_bytes() + stage2_compact_bytes(); }

    int forward(const Image& img, Workspace& ws, uint64_t drop_seed, bool use_swa,
                bool include_stage1_skip, int cutout_sz = 0, uint64_t cut_seed = 0,
                bool apply_centring = false, ThreadScratch* tscr = nullptr) const {
        VisionTM::Workspace& s1_ws       = tscr ? tscr->s1_ws : ws.s1_ws;
        std::vector<int32_t>& ev_buf     = tscr ? tscr->ev_buf : ws.ev_buf;
        std::vector<TernaryPatch128>& zp = tscr ? tscr->zca_pbuf : ws.zca_pbuf;
        TernaryMap& m1_ext               = tscr ? tscr->m1_ext : ws.m1_ext;
        TernaryMap& m1_zca               = tscr ? tscr->m1_zca : ws.m1_zca;
        BitChannelPlane& bp1             = tscr ? tscr->bp1 : ws.bp1;
        ChannelPlane& p2                 = tscr ? tscr->p2 : ws.p2;
        std::vector<uint64_t>& ext_bp    = tscr ? tscr->ext_bp : ws.ext_bp;

        if (include_stage1_skip && cfg.use_stage1_skip) {
            uint64_t s1_dseed = (drop_seed != 0 && cfg.stage1_drop_den > 1) ? (drop_seed ^ 0xA5A5A5A5ULL) : 0ULL;
            stage1.forward(img, s1_ws, s1_dseed, true, 0, 0ULL);
            ws.s1_scores = s1_ws.scores;
        } else {
            stage1.forward_l1_bit_pairs_only(img, s1_ws);
            ws.s1_scores.assign(cfg.num_classes, 0);
        }

        build_stage2_input(img, s1_ws, ev_buf, zp, m1_ext, m1_zca, ws.m1);
        if (cutout_sz > 0 && cut_seed != 0) {
            FastRNG crng(cut_seed);
            if (crng.next_u32() & 1U) apply_kleene_cutout(ws.m1, crng, cutout_sz);
        }

        pool_2x2_nonsat(ws.m1, ws.m2);
        if (has_pyr && pyr_use_m4) pool_2x2_nonsat(ws.m2, ws.m4);

        const bool is_tr = (drop_seed != 0);
        if (has_mid || has_d2 || has_k5) {
            bp1.build_stride1(ws.m1);
            if (has_mid) s2_mid.forward_csa(ws.m1, bp1, ws.mid_c, is_tr ? (drop_seed ^ 0x1111ULL) : 0ULL, use_swa, &ext_bp);
            if (has_d2)  s2_d2.forward_csa(ws.m1, bp1, ws.d2_c,  is_tr ? (drop_seed ^ 0x2222ULL) : 0ULL, use_swa, &ext_bp);
            if (has_k5)  s2_k5.forward_csa(ws.m1, bp1, ws.k5_c,  is_tr ? (drop_seed ^ 0x3333ULL) : 0ULL, use_swa, &ext_bp);
        }
        if (has_wide || has_wide2) {
            p2.build_stride1(ws.m2);
            if (has_wide)  s2_wide.forward(ws.m2, p2, ws.wide_c,   is_tr ? (drop_seed ^ 0x4444ULL) : 0ULL, use_swa);
            if (has_wide2) s2_wide2.forward(ws.m2, p2, ws.wide2_c, is_tr ? (drop_seed ^ 0x5555ULL) : 0ULL, use_swa);
        }
        if (has_pyr) s2_pyr.forward(pyr_use_m4 ? ws.m4 : ws.m2, ws.pyr_c, is_tr ? (drop_seed ^ 0x6666ULL) : 0ULL, use_swa);

        ws.s2_scores.assign(cfg.num_classes, 0);
        ws.joint_scores.assign(cfg.num_classes, 0);
        for (int y = 0; y < cfg.num_classes; ++y) {
            int jb = (use_swa && joint_swa_count > 0)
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
            ws.s2_scores[y] = s2;

            int sj = s2 + jb;
            if (include_stage1_skip && cfg.use_stage1_skip) {
                sj += static_cast<int>((static_cast<int64_t>(ws.s1_scores[y]) * cfg.skip_num) / std::max(1, cfg.skip_den));
            }
            if (apply_centring && has_train_centring) sj -= train_mean_offset[y];
            ws.joint_scores[y] = sj;
        }
        int best_y = 0;
        for (int y = 1; y < cfg.num_classes; ++y) if (ws.joint_scores[y] > ws.joint_scores[best_y]) best_y = y;
        return best_y;
    }

    int forward_tta(const Image& img, Workspace& ws, bool use_swa, bool include_stage1_skip,
                    int num_views, bool allow_flip, bool zero_border, bool apply_centring = false,
                    std::vector<int32_t>* out_joint = nullptr,
                    std::vector<int32_t>* out_stage2 = nullptr,
                    std::vector<int32_t>* out_stage1 = nullptr,
                    int* out_sum_w = nullptr) const {
        std::vector<int64_t> tot_j(cfg.num_classes, 0), tot_s2(cfg.num_classes, 0), tot_s1(cfg.num_classes, 0);
        int sum_w = 0;
        auto add_v = [&](const Image& v, int w) {
            sum_w += w;
            forward(v, ws, 0ULL, use_swa, include_stage1_skip, 0, 0ULL, apply_centring);
            for (int y = 0; y < cfg.num_classes; ++y) {
                tot_j[y]  += static_cast<int64_t>(w) * ws.joint_scores[y];
                tot_s2[y] += static_cast<int64_t>(w) * ws.s2_scores[y];
                tot_s1[y] += static_cast<int64_t>(w) * ws.s1_scores[y];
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
        } else if (num_views >= 5) {
            add_v(shift_image(img, -1, 0), 1);
            add_v(shift_image(img, +1, 0), 1);
            add_v(shift_image(img, 0, -1), 1);
            add_v(shift_image(img, 0, +1), 1);
            if (num_views >= 9) {
                add_v(affine_image_int(img, -5, 1024, 0, 0, 0, zero_border), 1);
                add_v(affine_image_int(img, +5, 1024, 0, 0, 0, zero_border), 1);
                add_v(affine_image_int(img,  0, 1080, 0, 0, 0, zero_border), 1);
                add_v(affine_image_int(img,  0,  968, 0, 0, 0, zero_border), 1);
            }
        }
        auto copy_vec = [&](const std::vector<int64_t>& src, std::vector<int32_t>* dst) {
            if (!dst) return;
            dst->resize(cfg.num_classes);
            for (int y = 0; y < cfg.num_classes; ++y) (*dst)[y] = static_cast<int32_t>(src[y]);
        };
        copy_vec(tot_j, out_joint);
        copy_vec(tot_s2, out_stage2);
        copy_vec(tot_s1, out_stage1);
        if (out_sum_w) *out_sum_w = sum_w;
        int best_y = 0;
        for (int y = 1; y < cfg.num_classes; ++y) if (tot_j[y] > tot_j[best_y]) best_y = y;
        return best_y;
    }

    void compute_train_centring(const std::vector<Image>& imgs, const std::vector<int>& train_indices,
                                bool use_swa, bool include_stage1_skip, int max_samples = 5000) {
        if (use_swa) prepare_stage2_swa();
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
                forward(imgs[idx], lws, 0ULL, use_swa, include_stage1_skip, 0, 0ULL, false);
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

    void backward_batch_clauses(const Image* imgs, const Workspace* ws_arr, int B, FastRNG& rng,
                                int comb_T = 0, int comb_pct = 0) {
        struct ShardJob { int head; int sid; int nsh; uint64_t seed; };
        std::vector<ShardJob> jobs;
        jobs.reserve(21);
        auto add_h = [&](int h, bool en, int nsh) {
            if (!en) return;
            for (int s = 0; s < nsh; ++s) jobs.push_back({h, s, nsh, rng.next_u64() | 1ULL});
        };
        add_h(2, has_k5,    8);
        add_h(0, has_mid,   4);
        add_h(1, has_d2,    4);
        add_h(3, has_wide,  2);
        add_h(4, has_wide2, 2);
        add_h(5, has_pyr,   1);

        const bool use_comb = (comb_pct > 0 && comb_T > 0);
        std::vector<int> fneg(static_cast<size_t>(5) * B, -1);
        for (int h = 0; h < 5; ++h) {
            for (int b = 0; b < B; ++b) {
                int tl = imgs[b].label;
                const int* rsc = use_comb ? ws_arr[b].s2_scores.data()
                               : (h == 0 ? ws_arr[b].mid_c.class_scores.data()
                                : h == 1 ? ws_arr[b].d2_c.class_scores.data()
                                : h == 2 ? ws_arr[b].k5_c.class_scores.data()
                                : h == 3 ? ws_arr[b].wide_c.class_scores.data()
                                         : ws_arr[b].wide2_c.class_scores.data());
                int hw = (tl + 1) % cfg.num_classes, hs = -2000000000;
                for (int y = 0; y < cfg.num_classes; ++y)
                    if (y != tl && rsc[y] > hs) { hs = rsc[y]; hw = y; }
                int ny = hw;
                if (static_cast<int>(rng.bounded(100U)) >= cfg.neg_hard_pct) {
                    int r = static_cast<int>(rng.bounded(static_cast<uint32_t>(cfg.num_classes - 1)));
                    ny = (r >= tl) ? (r + 1) : r;
                }
                fneg[static_cast<size_t>(h) * B + b] = ny;
            }
        }

        std::vector<int> labels(B);
        std::vector<const int*> cs_ptrs(B, nullptr);
        std::vector<const ConvHead::ForwardCache*> hc[5];
        for (int h = 0; h < 5; ++h) hc[h].resize(B);
        for (int b = 0; b < B; ++b) {
            labels[b] = imgs[b].label;
            if (use_comb) cs_ptrs[b] = ws_arr[b].s2_scores.data();
            hc[0][b] = &ws_arr[b].mid_c;
            hc[1][b] = &ws_arr[b].d2_c;
            hc[2][b] = &ws_arr[b].k5_c;
            hc[3][b] = &ws_arr[b].wide_c;
            hc[4][b] = &ws_arr[b].wide2_c;
        }

        const int nj = static_cast<int>(jobs.size());
        const int nth = std::min(omp_get_max_threads(), nj);
        #pragma omp parallel num_threads(nth)
        {
            std::vector<int8_t> tmp_p;
            #pragma omp for schedule(dynamic, 1)
            for (int ji = 0; ji < nj; ++ji) {
                const auto& jb = jobs[ji];
                FastRNG hr(jb.seed);
                const int* const* cs = use_comb ? cs_ptrs.data() : nullptr;
                if (jb.head == 0)      s2_mid.backward_batch_shard(labels.data(), hc[0].data(), B, hr, cs, comb_T, comb_pct, &tmp_p, jb.sid, jb.nsh, fneg.data() + 0 * B);
                else if (jb.head == 1) s2_d2.backward_batch_shard(labels.data(), hc[1].data(), B, hr, cs, comb_T, comb_pct, &tmp_p, jb.sid, jb.nsh, fneg.data() + 1 * B);
                else if (jb.head == 2) s2_k5.backward_batch_shard(labels.data(), hc[2].data(), B, hr, cs, comb_T, comb_pct, &tmp_p, jb.sid, jb.nsh, fneg.data() + 2 * B);
                else if (jb.head == 3) s2_wide.backward_batch_shard(labels.data(), hc[3].data(), B, hr, cs, comb_T, comb_pct, &tmp_p, jb.sid, jb.nsh, fneg.data() + 3 * B);
                else if (jb.head == 4) s2_wide2.backward_batch_shard(labels.data(), hc[4].data(), B, hr, cs, comb_T, comb_pct, &tmp_p, jb.sid, jb.nsh, fneg.data() + 4 * B);
                else if (jb.head == 5) {
                    for (int b = 0; b < B; ++b)
                        s2_pyr.backward_and_update(imgs[b].label, ws_arr[b].pyr_c, hr, use_comb ? ws_arr[b].s2_scores.data() : nullptr, comb_T, comb_pct);
                }
            }
        }
    }

    void backward_batch_weights(const Image* imgs, const Workspace* ws_arr, int B, FastRNG& rng,
                                int T_jr, int w_max_lim, bool use_joint_score) {
        const uint32_t p_den = static_cast<uint32_t>(std::max(2, 2 * T_jr));
        std::vector<uint32_t> p_pos(B, 0), p_neg(B, 0);
        std::vector<int> neg_cls(B, 0);
        const int blim = T_jr * 8;
        for (int b = 0; b < B; ++b) {
            const int tl = imgs[b].label;
            const auto& sc = use_joint_score ? ws_arr[b].joint_scores : ws_arr[b].s2_scores;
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
        struct ShardJob { int head; int sid; int nsh; uint64_t seed; };
        std::vector<ShardJob> jobs;
        jobs.reserve(9);
        auto add_h = [&](int h, bool en, int nsh) {
            if (!en) return;
            for (int s = 0; s < nsh; ++s) jobs.push_back({h, s, nsh, rng.next_u64() | 1ULL});
        };
        add_h(0, has_mid,   2);
        add_h(1, has_d2,    2);
        add_h(2, has_k5,    2);
        add_h(3, has_wide,  1);
        add_h(4, has_wide2, 1);
        add_h(5, has_pyr,   1);

        const int nj = static_cast<int>(jobs.size());
        const int nth = std::min(omp_get_max_threads(), nj);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
        for (int ji = 0; ji < nj; ++ji) {
            const auto& jb = jobs[ji];
            FastRNG hr(jb.seed);
            for (int b = 0; b < B; ++b) {
                auto step = [&](int y, bool is_pos, uint32_t pn) {
                    if (pn == 0) return;
                    if (jb.head == 0)      s2_mid.update_tm_weights_shard(y, is_pos, ws_arr[b].mid_c, pn, p_den, w_max_lim, hr, jb.sid, jb.nsh);
                    else if (jb.head == 1) s2_d2.update_tm_weights_shard(y, is_pos, ws_arr[b].d2_c, pn, p_den, w_max_lim, hr, jb.sid, jb.nsh);
                    else if (jb.head == 2) s2_k5.update_tm_weights_shard(y, is_pos, ws_arr[b].k5_c, pn, p_den, w_max_lim, hr, jb.sid, jb.nsh);
                    else if (jb.head == 3) s2_wide.update_tm_weights_shard(y, is_pos, ws_arr[b].wide_c, pn, p_den, w_max_lim, hr, jb.sid, jb.nsh);
                    else if (jb.head == 4) s2_wide2.update_tm_weights_shard(y, is_pos, ws_arr[b].wide2_c, pn, p_den, w_max_lim, hr, jb.sid, jb.nsh);
                    else if (jb.head == 5) s2_pyr.update_tm_weights(y, is_pos, ws_arr[b].pyr_c, pn, p_den, w_max_lim, hr);
                };
                step(imgs[b].label, true,  p_pos[b]);
                step(neg_cls[b],    false, p_neg[b]);
            }
        }
    }

    void set_stage2_drop(uint32_t num, uint32_t den) {
        if (has_mid)   { s2_mid.drop_num = num;   s2_mid.drop_den = den; }
        if (has_d2)    { s2_d2.drop_num = num;    s2_d2.drop_den = den; }
        if (has_k5)    { s2_k5.drop_num = num;    s2_k5.drop_den = den; }
        if (has_wide)  { s2_wide.drop_num = num;  s2_wide.drop_den = den; }
        if (has_wide2) { s2_wide2.drop_num = num; s2_wide2.drop_den = den; }
        if (has_pyr)   { s2_pyr.drop_num = num;   s2_pyr.drop_den = den; }
    }

    void reset_stage2_swa(bool equal_weight) {
        if (has_mid)   s2_mid.reset_swa(equal_weight);
        if (has_d2)    s2_d2.reset_swa(equal_weight);
        if (has_k5)    s2_k5.reset_swa(equal_weight);
        if (has_wide)  s2_wide.reset_swa(equal_weight);
        if (has_wide2) s2_wide2.reset_swa(equal_weight);
        if (has_pyr)   s2_pyr.reset_swa(equal_weight);
        std::fill(joint_bias_acc.begin(), joint_bias_acc.end(), 0);
        joint_swa_count = 0;
        joint_swa_equal_mode = equal_weight;
    }

    void accumulate_stage2_swa() {
        if (has_mid)   s2_mid.accumulate_swa();
        if (has_d2)    s2_d2.accumulate_swa();
        if (has_k5)    s2_k5.accumulate_swa();
        if (has_wide)  s2_wide.accumulate_swa();
        if (has_wide2) s2_wide2.accumulate_swa();
        if (has_pyr)   s2_pyr.accumulate_swa();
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

    void prepare_stage2_swa() {
        if (has_mid)   s2_mid.prepare_swa_weights();
        if (has_d2)    s2_d2.prepare_swa_weights();
        if (has_k5)    s2_k5.prepare_swa_weights();
        if (has_wide)  s2_wide.prepare_swa_weights();
        if (has_wide2) s2_wide2.prepare_swa_weights();
        if (has_pyr)   s2_pyr.prepare_swa_weights();
    }

    void decay_stage2_weights(int div) {
        if (has_mid)   s2_mid.decay_weights(div);
        if (has_d2)    s2_d2.decay_weights(div);
        if (has_k5)    s2_k5.decay_weights(div);
        if (has_wide)  s2_wide.decay_weights(div);
        if (has_wide2) s2_wide2.decay_weights(div);
        if (has_pyr)   s2_pyr.decay_weights(div);
    }

    void save_checkpoint(const std::string& path) const {
        std::ofstream os(path, std::ios::binary);
        if (!os) throw std::runtime_error("Cannot open checkpoint for writing: " + path);
        const char magic[4] = {'S', 'T', 'T', 'M'};
        const int32_t ver = 1;
        os.write(magic, 4);
        os.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
        os.write(reinterpret_cast<const char*>(&stage1.cfg), sizeof(VisionConfig));
        os.write(reinterpret_cast<const char*>(&cfg), sizeof(StackedVisionConfig));
        int meta[3] = {has_patch_enc ? 1 : 0, C_stage2, has_train_centring ? 1 : 0};
        os.write(reinterpret_cast<const char*>(meta), sizeof(meta));
        stage1.save_bin(os);
        extractor.save_bin(os);
        if (has_patch_enc) patch_enc.save_bin(os);
        if (has_mid)   s2_mid.save_bin(os);
        if (has_d2)    s2_d2.save_bin(os);
        if (has_k5)    s2_k5.save_bin(os);
        if (has_wide)  s2_wide.save_bin(os);
        if (has_wide2) s2_wide2.save_bin(os);
        if (has_pyr)   s2_pyr.save_bin(os);
        os.write(reinterpret_cast<const char*>(joint_bias.data()), joint_bias.size() * sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(joint_bias_acc.data()), joint_bias_acc.size() * sizeof(int64_t));
        int jtag = (joint_swa_equal_mode && joint_swa_count > 0) ? -joint_swa_count : joint_swa_count;
        os.write(reinterpret_cast<const char*>(&jtag), sizeof(int));
        os.write(reinterpret_cast<const char*>(train_mean_offset.data()), train_mean_offset.size() * sizeof(int32_t));
        if (!os) throw std::runtime_error("Failed writing checkpoint: " + path);
    }

    void load_checkpoint(const std::string& path) {
        std::ifstream is(path, std::ios::binary);
        if (!is) throw std::runtime_error("Cannot open checkpoint for reading: " + path);
        char magic[4] = {};
        int32_t ver = 0;
        is.read(magic, 4);
        is.read(reinterpret_cast<char*>(&ver), sizeof(ver));
        if (std::memcmp(magic, "STTM", 4) != 0 || ver != 1)
            throw std::runtime_error("Invalid StackedVisionTM checkpoint: " + path);
        VisionConfig vcfg;
        is.read(reinterpret_cast<char*>(&vcfg), sizeof(VisionConfig));
        is.read(reinterpret_cast<char*>(&cfg), sizeof(StackedVisionConfig));
        int meta[3] = {};
        is.read(reinterpret_cast<char*>(meta), sizeof(meta));
        has_patch_enc = (meta[0] != 0);
        C_stage2 = meta[1];
        const bool had_cen = (meta[2] != 0);

        stage1.init(vcfg);
        stage1.load_bin(is);
        stage1.prepare_swa_weights();
        extractor.load_bin(is);
        if (has_patch_enc) patch_enc.load_bin(is);

        FastRNG rng(cfg.seed + 7777ULL);
        init_stage2_heads(rng);
        if (has_mid)   s2_mid.load_bin(is);
        if (has_d2)    s2_d2.load_bin(is);
        if (has_k5)    s2_k5.load_bin(is);
        if (has_wide)  s2_wide.load_bin(is);
        if (has_wide2) s2_wide2.load_bin(is);
        if (has_pyr)   s2_pyr.load_bin(is);

        is.read(reinterpret_cast<char*>(joint_bias.data()), joint_bias.size() * sizeof(int32_t));
        is.read(reinterpret_cast<char*>(joint_bias_acc.data()), joint_bias_acc.size() * sizeof(int64_t));
        int jtag = 0;
        is.read(reinterpret_cast<char*>(&jtag), sizeof(int));
        joint_swa_equal_mode = (jtag < 0);
        joint_swa_count = joint_swa_equal_mode ? -jtag : jtag;
        train_mean_offset.resize(cfg.num_classes);
        is.read(reinterpret_cast<char*>(train_mean_offset.data()), train_mean_offset.size() * sizeof(int32_t));
        has_train_centring = had_cen;
        if (!is) throw std::runtime_error("Truncated StackedVisionTM checkpoint: " + path);
        prepare_stage2_swa();
    }
};

}
