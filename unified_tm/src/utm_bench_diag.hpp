#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <omp.h>
#include <string>
#include <vector>
#include "utm_model.hpp"
#include "utm_sparse_tm.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

namespace utm {

inline double get_peak_rss_mb() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<double>(pmc.PeakWorkingSetSize) / 1048576.0;
    }
#endif
    return 0.0;
}

inline double vision_avg_lits(const UnifiedVisionTM& model) {
    size_t tot_lits = 0, tot_k = 0;
    auto add_b = [&](const TernaryClauseBank& bk) {
        tot_k += static_cast<size_t>(bk.K);
        for (int k = 0; k < bk.K; ++k) tot_lits += bk.inc_count[k];
    };
    for (const auto& br : model.branches) {
        if (br.has_hires)  add_b(br.hires_head.bank);
        if (br.has_hires2) add_b(br.hires2_head.bank);
        if (br.has_mid)    add_b(br.mid_head.bank);
        if (br.has_coarse) add_b(br.coarse_head.bank);
        if (br.has_wide)   add_b(br.wide_head.bank);
        if (br.has_pyr)    add_b(br.pyr_head.bank);
    }
    return tot_k > 0 ? (static_cast<double>(tot_lits) / static_cast<double>(tot_k)) : 0.0;
}

// Single-pass exact interior diagnostics: active clauses/img, Kleene-0 unknown rate,
// per-view & per-head solo accuracy and leave-one-out (LOO) contribution.
inline void write_vision_diagnostics_json(const std::string& path,
                                          const UnifiedVisionTM& model,
                                          const std::vector<Image>& items,
                                          bool use_swa,
                                          int threads) {
    if (path.empty() || items.empty()) return;
    const int N = static_cast<int>(items.size());
    const int C = model.cfg.num_classes;
    const int n_br = static_cast<int>(model.branches.size());
    std::vector<UnifiedVisionTM::Workspace> ws_arr(threads);

    // Accumulators (reduced across threads)
    long long act_tot = 0;
    long long kz_cnt[2] = {0, 0}, kz_tot[2] = {0, 0};
    int full_ok = 0;
    int view_solo_ok[2] = {0, 0}, view_loo_ok[2] = {0, 0};
    int head_solo_ok[6] = {}, head_loo_ok[6] = {};

    #pragma omp parallel num_threads(threads)
    {
        int tid = omp_get_thread_num();
        auto& ws = ws_arr[tid];
        long long l_act = 0;
        long long l_kzc[2] = {0, 0}, l_kzt[2] = {0, 0};
        int l_full = 0;
        int l_vs[2] = {0, 0}, l_vl[2] = {0, 0};
        int l_hs[6] = {}, l_hl[6] = {};
        std::vector<int> sc_v0(C), sc_v1(C), sc_h(6 * C), tmp(C);

        auto argmax_vec = [&](const int* v) -> int {
            int by = 0;
            for (int y = 1; y < C; ++y) if (v[y] > v[by]) by = y;
            return by;
        };

        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            int pred = model.forward(items[i], ws, 0ULL, use_swa);
            int lbl = items[i].label;
            if (pred == lbl) ++l_full;

            std::fill(sc_v0.begin(), sc_v0.end(), 0);
            std::fill(sc_v1.begin(), sc_v1.end(), 0);
            std::fill(sc_h.begin(), sc_h.end(), 0);

            for (int b = 0; b < n_br; ++b) {
                const auto& br = model.branches[b];
                const auto& bws = ws.br[b];
                if (br.has_hires)  l_act += static_cast<long long>(bws.hires_c.active_clauses.size());
                if (br.has_hires2) l_act += static_cast<long long>(bws.hires2_c.active_clauses.size());
                if (br.has_mid)    l_act += static_cast<long long>(bws.mid_c.active_clauses.size());
                if (br.has_coarse) l_act += static_cast<long long>(bws.coarse_c.active_clauses.size());
                if (br.has_wide)   l_act += static_cast<long long>(bws.wide_c.active_clauses.size());
                if (br.has_pyr)    l_act += static_cast<long long>(bws.pyr_c.active_clauses.size());

                // Kleene-0 unknown rate on encoded L0 map (m1)
                const auto& m1d = bws.m1.data;
                long long zc = 0;
                for (int8_t v : m1d) if (v == 0) ++zc;
                int slot = (b < 2) ? b : 1;
                l_kzc[slot] += zc;
                l_kzt[slot] += static_cast<long long>(m1d.size());

                for (int y = 0; y < C; ++y) {
                    int h0 = br.has_hires  ? bws.hires_c.class_scores[y]  : 0;
                    int h1 = br.has_hires2 ? bws.hires2_c.class_scores[y] : 0;
                    int h2 = br.has_mid    ? bws.mid_c.class_scores[y]    : 0;
                    int h3 = br.has_coarse ? bws.coarse_c.class_scores[y] : 0;
                    int h4 = br.has_wide   ? bws.wide_c.class_scores[y]   : 0;
                    int h5 = br.has_pyr    ? (bws.pyr_c.class_scores[y] * 3) : 0;
                    sc_h[0 * C + y] += h0; sc_h[1 * C + y] += h1; sc_h[2 * C + y] += h2;
                    sc_h[3 * C + y] += h3; sc_h[4 * C + y] += h4; sc_h[5 * C + y] += h5;
                    int bs = h0 + h1 + h2 + h3 + h4 + h5;
                    if (b == 0) sc_v0[y] = bs;
                    else if (b == 1) sc_v1[y] = bs;
                }
            }

            if (argmax_vec(sc_v0.data()) == lbl) ++l_vs[0];
            if (n_br >= 2 && argmax_vec(sc_v1.data()) == lbl) ++l_vs[1];
            for (int y = 0; y < C; ++y) tmp[y] = ws.scores[y] - sc_v0[y];
            if (argmax_vec(tmp.data()) == lbl) ++l_vl[0];
            if (n_br >= 2) {
                for (int y = 0; y < C; ++y) tmp[y] = ws.scores[y] - sc_v1[y];
                if (argmax_vec(tmp.data()) == lbl) ++l_vl[1];
            }
            for (int h = 0; h < 6; ++h) {
                if (argmax_vec(sc_h.data() + h * C) == lbl) ++l_hs[h];
                for (int y = 0; y < C; ++y) tmp[y] = ws.scores[y] - sc_h[h * C + y];
                if (argmax_vec(tmp.data()) == lbl) ++l_hl[h];
            }
        }
        #pragma omp critical
        {
            act_tot += l_act;
            full_ok += l_full;
            for (int b = 0; b < 2; ++b) {
                kz_cnt[b] += l_kzc[b]; kz_tot[b] += l_kzt[b];
                view_solo_ok[b] += l_vs[b]; view_loo_ok[b] += l_vl[b];
            }
            for (int h = 0; h < 6; ++h) {
                head_solo_ok[h] += l_hs[h]; head_loo_ok[h] += l_hl[h];
            }
        }
    }

    const int K = model.total_clauses();
    const double act_mean = static_cast<double>(act_tot) / N;
    const double act_pct = 100.0 * act_mean / std::max(1, K);
    const double kz_v0 = kz_tot[0] > 0 ? (100.0 * kz_cnt[0] / kz_tot[0]) : 0.0;
    const double kz_v1 = kz_tot[1] > 0 ? (100.0 * kz_cnt[1] / kz_tot[1]) : 0.0;
    const double kz_all = (kz_tot[0] + kz_tot[1]) > 0 ? (100.0 * (kz_cnt[0] + kz_cnt[1]) / (kz_tot[0] + kz_tot[1])) : 0.0;
    const double full_acc = 100.0 * full_ok / N;
    const char* hnames[6] = {"hires", "hires2", "mid", "coarse", "wide", "pyr"};

    std::ofstream os(path);
    os << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"n_samples\": " << N << ",\n"
       << "  \"total_clauses\": " << K << ",\n"
       << "  \"avg_lits_per_clause\": " << vision_avg_lits(model) << ",\n"
       << "  \"train_ta_bytes\": " << model.train_state_bytes() << ",\n"
       << "  \"stripped_bytes\": " << model.compact_inference_bytes() << ",\n"
       << "  \"stripped_bits\": " << (model.compact_inference_bytes() * 8ULL) << ",\n"
       << "  \"active_clauses_mean\": " << act_mean << ",\n"
       << "  \"active_clauses_pct\": " << act_pct << ",\n"
       << "  \"kleene_zero_pct\": " << kz_all << ",\n"
       << "  \"kleene_zero_v0_pct\": " << kz_v0 << ",\n"
       << "  \"kleene_zero_v1_pct\": " << kz_v1 << ",\n"
       << "  \"full_1x_acc\": " << full_acc << ",\n"
       << "  \"views\": {\n"
       << "    \"v0\": {\"solo_acc\": " << (100.0 * view_solo_ok[0] / N)
       << ", \"loo_acc\": " << (100.0 * view_loo_ok[0] / N)
       << ", \"loo_drop\": " << (full_acc - 100.0 * view_loo_ok[0] / N) << "}";
    if (n_br >= 2) {
        os << ",\n    \"v1\": {\"solo_acc\": " << (100.0 * view_solo_ok[1] / N)
           << ", \"loo_acc\": " << (100.0 * view_loo_ok[1] / N)
           << ", \"loo_drop\": " << (full_acc - 100.0 * view_loo_ok[1] / N) << "}";
    }
    os << "\n  },\n  \"heads\": {\n";
    for (int h = 0; h < 6; ++h) {
        double sa = 100.0 * head_solo_ok[h] / N;
        double la = 100.0 * head_loo_ok[h] / N;
        os << "    \"" << hnames[h] << "\": {\"solo_acc\": " << sa
           << ", \"loo_acc\": " << la << ", \"loo_drop\": " << (full_acc - la) << "}"
           << (h < 5 ? "," : "") << "\n";
    }
    os << "  }\n}\n";
}

// Export top positive clauses per class for Vision Rule Gallery (Plot 8):
//   - Picks top-weight clauses from V0 hires_head (3x3 micro-parts) and mid_head (6x6 meso-parts).
//   - Finds the test image of that class where the clause fires strongest, exporting the pixel crop
//     + exact (dy, dx, channel, polarity) included literal pattern!
inline void dump_vision_rules_json(const std::string& path,
                                   const UnifiedVisionTM& model,
                                   const std::vector<Image>& items,
                                   bool use_swa,
                                   int max_classes = 10,
                                   int top_per_class = 2) {
    if (path.empty() || items.empty() || model.branches.empty()) return;
    const auto& br = model.branches[0];
    if (!br.has_mid) return;
    const auto& head = br.mid_head; // 3x3 on H/2 x W/2 (covers crisp 6x6 pixel receptive field!)
    const int C = std::min(max_classes, model.cfg.num_classes);
    const int C_half = head.C_in / 2;
    const int H_dim = head.K_patch * head.K_patch * C_half;
    const int half_k = head.K_patch / 2;
    const int16_t* w_base = (use_swa && head.W_swa.size() == head.W.size()) ? head.W_swa.data() : head.W.data();

    struct RulePick { int cls, k, score_w; };
    std::vector<RulePick> picks;
    for (int y = 0; y < C; ++y) {
        std::vector<std::pair<int, int>> cands;
        for (int k = 0; k < head.K; ++k) {
            if (head.bank.inc_count[k] == 0) continue;
            int wsum = 0;
            const int16_t* wb = w_base + static_cast<size_t>(k) * ConvPatchHeadTM::Q_BINS * head.C_PAD;
            for (int q = 0; q < ConvPatchHeadTM::Q_BINS; ++q) wsum += wb[static_cast<size_t>(q) * head.C_PAD + y];
            if (wsum > 0) cands.push_back({wsum, k});
        }
        std::sort(cands.begin(), cands.end(), [](auto& a, auto& b) { return a.first > b.first; });
        for (int i = 0; i < std::min<int>(top_per_class, static_cast<int>(cands.size())); ++i) {
            picks.push_back({y, cands[i].second, cands[i].first});
        }
    }

    // Find best matching test image & patch center for each picked clause (scan up to 50 images per class)
    std::vector<int> best_img(picks.size(), -1), best_oy(picks.size(), 0), best_ox(picks.size(), 0), best_gr(picks.size(), 0);
    VisionScratch vsc;
    TernaryMap m0, m1, m2;
    std::vector<int8_t> patch(head.D_total);
    std::vector<int> cls_seen(C, 0);

    for (size_t idx = 0; idx < items.size(); ++idx) {
        int y = items[idx].label;
        if (y < 0 || y >= C || cls_seen[y] >= 40) continue;
        ++cls_seen[y];
        if (model.extra_down) {
            encode_vision_universal(items[idx], m0, vsc);
            ternary_pool_2x2(m0, m1, 1);
        } else {
            encode_vision_universal(items[idx], m1, vsc);
        }
        ternary_pool_2x2(m1, m2, 1);

        for (size_t pi = 0; pi < picks.size(); ++pi) {
            if (picks[pi].cls != y) continue;
            int k = picks[pi].k;
            for (int oy = 0; oy < head.oH; ++oy) {
                for (int ox = 0; ox < head.oW; ++ox) {
                    extract_halfmajor_patch_i8(m2, head.K_patch, head.dilation,
                                               head.sy + oy * head.stride, head.sx + ox * head.stride,
                                               oy, ox, head.oH, head.oW, patch.data());
                    int gr = head.bank.eval_clause_vec_graded(k, patch.data(), head.grade_cap);
                    if (gr > best_gr[pi]) {
                        best_gr[pi] = gr;
                        best_img[pi] = static_cast<int>(idx);
                        best_oy[pi] = oy;
                        best_ox[pi] = ox;
                    }
                }
            }
        }
    }

    std::ofstream os(path);
    os << "{\n  \"head\": \"v0_mid_3x3\",\n  \"H\": " << model.cfg.H << ", \"W\": " << model.cfg.W
       << ", \"C\": " << model.cfg.C << ", \"K_patch\": " << head.K_patch << ",\n  \"rules\": [\n";
    for (size_t pi = 0; pi < picks.size(); ++pi) {
        int k = picks[pi].k;
        const uint16_t* lits = head.bank.clause_lits_ptr(k);
        int inc = head.bank.inc_count[k];
        int im = best_img[pi];
        os << "    {\"class\": " << picks[pi].cls << ", \"clause\": " << k
           << ", \"weight_sum\": " << picks[pi].score_w << ", \"inc\": " << inc
           << ", \"best_grade\": " << best_gr[pi]
           << ", \"best_oy\": " << best_oy[pi] << ", \"best_ox\": " << best_ox[pi]
           << ", \"img_idx\": " << im << ", \"lits\": [";
        for (int i = 0; i < inc; ++i) {
            int gf = static_cast<int>(lits[i] >> 1);
            int pol = (lits[i] & 1U) ? -1 : 1;
            int dy = 0, dx = 0, ch = -1;
            if (gf >= H_dim && gf < H_dim + 6) {
                ch = -(gf - H_dim + 1); // Location tag
            } else {
                int half_idx = (gf < H_dim) ? 0 : 1;
                int local = (half_idx == 0) ? gf : (gf - H_dim - 6);
                int pix_idx = local / C_half;
                ch = half_idx * C_half + (local % C_half);
                dy = (pix_idx / head.K_patch) - half_k;
                dx = (pix_idx % head.K_patch) - half_k;
            }
            os << "[" << dy << "," << dx << "," << ch << "," << pol << "]" << (i + 1 < inc ? "," : "");
        }
        os << "], \"img_px\": [";
        if (im >= 0) {
            const auto& px = items[im].px;
            for (size_t j = 0; j < px.size(); ++j) os << static_cast<int>(px[j]) << (j + 1 < px.size() ? "," : "");
        }
        os << "]}" << (pi + 1 < picks.size() ? "," : "") << "\n";
    }
    os << "  ]\n}\n";
}

inline void write_sparse_diagnostics_and_rules(const std::string& diag_path,
                                               const std::string& rules_path,
                                               const SparseFuzzyTM& model,
                                               const SparseDataset& ds,
                                               int start_idx, int count,
                                               bool use_swa) {
    if (count <= 0) return;
    SparseFuzzyTM::Workspace ws;
    long long act_tot = 0, nnz_tot = 0;
    for (int i = 0; i < count; ++i) {
        int idx = start_idx + i;
        int64_t p0 = ds.indptr[idx], p1 = ds.indptr[idx + 1];
        int n_f = static_cast<int>(p1 - p0);
        nnz_tot += n_f;
        model.forward(ds.indices.data() + p0, n_f, ws, 0ULL, use_swa);
        for (int k : ws.touched) {
            if (ws.act[k] > 0) ++act_tot;
            ws.act[k] = 0;
        }
    }
    const double act_mean = static_cast<double>(act_tot) / count;
    const double avg_nnz = static_cast<double>(nnz_tot) / count;
    const double kz_pct = 100.0 * (1.0 - avg_nnz / std::max(1, model.D));
    const double avg_lits = static_cast<double>(model.active_literals()) / std::max(1, model.K);

    if (!diag_path.empty()) {
        std::ofstream os(diag_path);
        os << std::fixed << std::setprecision(4)
           << "{\n"
           << "  \"n_samples\": " << count << ",\n"
           << "  \"total_clauses\": " << model.K << ",\n"
           << "  \"avg_lits_per_clause\": " << avg_lits << ",\n"
           << "  \"train_ta_bytes\": " << model.train_state_bytes() << ",\n"
           << "  \"stripped_bytes\": " << model.compact_inference_bytes() << ",\n"
           << "  \"stripped_bits\": " << (model.compact_inference_bytes() * 8ULL) << ",\n"
           << "  \"active_clauses_mean\": " << act_mean << ",\n"
           << "  \"active_clauses_pct\": " << (100.0 * act_mean / std::max(1, model.K)) << ",\n"
           << "  \"kleene_zero_pct\": " << kz_pct << ",\n"
           << "  \"avg_active_features\": " << avg_nnz << "\n"
           << "}\n";
    }
    if (!rules_path.empty()) {
        std::ofstream os(rules_path);
        const bool swa_on = use_swa && (model.swa_count > 0);
        os << "{\n  \"num_classes\": " << model.num_classes << ", \"D\": " << model.D << ",\n  \"rules\": [\n";
        bool first_rule = true;
        for (int y = 0; y < model.num_classes; ++y) {
            std::vector<std::pair<int, int>> cands;
            for (int k = 0; k < model.K; ++k) {
                if (model.cl_pos[k].empty()) continue;
                int wv = swa_on ? static_cast<int>(model.W_acc[static_cast<size_t>(k) * model.num_classes + y] / model.swa_count)
                                : static_cast<int>(model.W[static_cast<size_t>(k) * model.num_classes + y]);
                if (wv > 0) cands.push_back({wv, k});
            }
            std::sort(cands.begin(), cands.end(), [](auto& a, auto& b) { return a.first > b.first; });
            for (int i = 0; i < std::min<int>(5, static_cast<int>(cands.size())); ++i) {
                int k = cands[i].second;
                std::vector<std::pair<int, uint32_t>> lits;
                for (uint32_t f : model.cl_pos[k]) {
                    lits.push_back({static_cast<int>(model.states[static_cast<size_t>(k) * model.D + f]), f});
                }
                std::sort(lits.begin(), lits.end(), [](auto& a, auto& b) { return a.first > b.first; });
                if (!first_rule) os << ",\n";
                first_rule = false;
                os << "    {\"class\": " << y << ", \"clause\": " << k << ", \"weight\": " << cands[i].first
                   << ", \"total_lits\": " << lits.size() << ", \"top_feats\": [";
                int lim = std::min<int>(15, static_cast<int>(lits.size()));
                for (int j = 0; j < lim; ++j) {
                    os << "[" << lits[j].second << "," << lits[j].first << "]" << (j + 1 < lim ? "," : "");
                }
                os << "]}";
            }
        }
        os << "\n  ]\n}\n";
    }
}

} // namespace utm
