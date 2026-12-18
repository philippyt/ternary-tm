#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "utm_datasets.hpp"
#include "utm_rng.hpp"

namespace utm {

// Unified Pure-Integer Sparse Fuzzy-Kleene TM (O(nnz) Inverted-Index!).
//
// Design principles for ultra-sparse high-D inputs (IMDb D=65k, Amazon Sales D=2.7k):
//   - Absent sparse features are Kleene-0 (unmentioned / not observed), never killing clauses
//     on missing words or 20% corrupted categories.
//   - Each clause k has an explicit class polarity (+1 or -1) and per-feature int8_t automata
//     in [0, 120] with inclusion threshold INC_THRESH = 24.
//   - Symmetric evidence updates (+1 on target-class presence, -1 on opposing-class false-fire
//     presence) cause neutral stop-words to cancel to ~0 naturally while true sentiment/entity
//     indicators cross INC_THRESH cleanly without stop-word bloat!
//   - Native Kleene-0 word/feature dropout, Drop-Clause, probabilistic margin scaling, L1 decay,
//     and exact sum-then-divide integer SWA.
struct SparseFuzzyTM {
    static constexpr int8_t INC_THRESH = 20;
    static constexpr int8_t MAX_STATE  = 120;

    int num_classes = 2;
    int K = 0;
    int D = 0;
    int T_margin = 4000;
    int W_max = 128;
    int max_inc = 1500;
    int grade_cap = 64;
    int min_match = 1;
    uint32_t spec_den = 32;
    uint32_t drop_num = 1;
    uint32_t drop_den = 4;
    uint32_t feat_drop_num = 1;
    uint32_t feat_drop_den = 4;
    uint32_t sub_mask = 0; // If >0 (e.g. 3 for 1/4 subspace), clause k only owns features hashing to its slice!

    static inline bool in_clause_subspace(int k, uint32_t f, uint32_t mask) {
        if (mask == 0) return true;
        uint32_t h = (f * 2654435761U) ^ (static_cast<uint32_t>(k) * 2246822519U);
        return ((h >> 16) & mask) == 0U;
    }

    std::vector<int8_t> states;                  // [K * D] in [0 .. MAX_STATE]
    std::vector<uint16_t> inc_count;             // [K]
    std::vector<std::vector<uint32_t>> cl_pos;   // [K]
    std::vector<std::vector<int>> pos_inv;       // [D] inverted index: feature f -> clauses k

    std::vector<int16_t> W;                      // [K * num_classes]
    std::vector<int32_t> bias;
    std::vector<int32_t> W_acc;
    std::vector<int64_t> bias_acc;
    int swa_count = 0;

    std::vector<int> owner_class;
    std::vector<int8_t> owner_pol;
    std::vector<std::vector<int>> class_clauses;

    void init(int n_cls, int num_clauses, int num_features, FastRNG& rng,
              int t_margin = 4000, int w_max = 128, int max_lits = 1500,
              int gr_cap = 128, int m_match = 1, uint32_t s_den = 32,
              uint32_t d_num = 1, uint32_t d_den = 4,
              uint32_t fd_num = 1, uint32_t fd_den = 4) {
        num_classes = n_cls;
        K = num_clauses;
        D = num_features;
        T_margin = t_margin;
        W_max = w_max;
        max_inc = max_lits;
        grade_cap = gr_cap;
        min_match = m_match;
        spec_den = s_den;
        drop_num = d_num;
        drop_den = d_den;
        feat_drop_num = fd_num;
        feat_drop_den = fd_den;
        // Automatically enable 1/4 deterministic hash-subspace bagging for high-D text vocabularies (D > 8192)
        // so clauses specialize on genuinely distinct feature subsets (like Random Forest max_features)!
        sub_mask = (D > 8192 && K >= 16) ? 3U : 0U;

        states.resize(static_cast<size_t>(K) * D);
        for (size_t i = 0; i < states.size(); ++i) {
            states[i] = static_cast<int8_t>(rng.bounded(12));
        }
        inc_count.assign(K, 0);
        cl_pos.assign(K, {});
        pos_inv.assign(D, {});

        W.assign(static_cast<size_t>(K) * num_classes, 0);
        bias.assign(num_classes, 0);
        W_acc.assign(static_cast<size_t>(K) * num_classes, 0);
        bias_acc.assign(num_classes, 0);
        swa_count = 0;

        owner_class.resize(K);
        owner_pol.resize(K);
        class_clauses.assign(num_classes, {});
        for (int k = 0; k < K; ++k) {
            int y = k % num_classes;
            int8_t pol = ((k / num_classes) & 1) ? -1 : 1;
            owner_class[k] = y;
            owner_pol[k] = pol;
            class_clauses[y].push_back(k);
            W[static_cast<size_t>(k) * num_classes + y] = static_cast<int16_t>(pol * 4);
        }
    }

    inline void add_lit(int k, uint32_t f) {
        cl_pos[k].push_back(f);
        pos_inv[f].push_back(k);
        ++inc_count[k];
    }

    inline void remove_lit(int k, uint32_t f) {
        auto& cv = cl_pos[k];
        for (size_t i = 0; i < cv.size(); ++i) {
            if (cv[i] == f) { cv[i] = cv.back(); cv.pop_back(); break; }
        }
        auto& iv = pos_inv[f];
        for (size_t i = 0; i < iv.size(); ++i) {
            if (iv[i] == k) { iv[i] = iv.back(); iv.pop_back(); break; }
        }
        if (inc_count[k] > 0) --inc_count[k];
    }

    inline void set_state_pos(int k, uint32_t f, int8_t ns) {
        int8_t& ref = states[static_cast<size_t>(k) * D + f];
        bool was_in = (ref >= INC_THRESH);
        bool now_in = (ns >= INC_THRESH);
        ref = ns;
        if (!was_in && now_in) add_lit(k, f);
        else if (was_in && !now_in) remove_lit(k, f);
    }

    void accumulate_swa() {
        for (size_t i = 0; i < W.size(); ++i) W_acc[i] += W[i];
        for (int y = 0; y < num_classes; ++y) bias_acc[y] += bias[y];
        ++swa_count;
    }

    void reset_swa() {
        std::fill(W_acc.begin(), W_acc.end(), 0);
        std::fill(bias_acc.begin(), bias_acc.end(), 0);
        swa_count = 0;
    }

    void decay_weights(int div) {
        if (div <= 1) return;
        for (int16_t& w : W) {
            if (w > 0) w = static_cast<int16_t>(w - std::max(1, w / div));
            else if (w < 0) w = static_cast<int16_t>(w + std::max(1, (-w) / div));
        }
    }

    struct Workspace {
        std::vector<uint16_t> match_cnt;
        std::vector<int> touched;
        std::vector<uint16_t> act;
        std::vector<int> scores;
        std::vector<uint32_t> active_doc;
        std::vector<uint8_t> doc_mask;
    };

    int forward(const uint32_t* feats, int n_feats, Workspace& ws,
                uint64_t train_seed = 0, bool use_swa = false) const {
        if (static_cast<int>(ws.match_cnt.size()) != K) {
            ws.match_cnt.assign(K, 0);
            ws.act.assign(K, 0);
        }
        ws.touched.clear();
        ws.active_doc.clear();
        ws.scores.assign(num_classes, 0);

        const bool is_train = (train_seed != 0);
        const bool do_fdrop = is_train && (feat_drop_num > 0 && feat_drop_den > 1 && n_feats > 3);
        const bool do_cdrop = is_train && (drop_num > 0 && drop_den > 1);

        if (do_fdrop) {
            for (int i = 0; i < n_feats; ++i) {
                if (!drop_clause_skip(train_seed ^ 0x517CC1B727220A95ULL, i, feat_drop_num, feat_drop_den)) {
                    ws.active_doc.push_back(feats[i]);
                }
            }
            if (ws.active_doc.empty() && n_feats > 0) ws.active_doc.push_back(feats[0]);
        } else {
            ws.active_doc.assign(feats, feats + n_feats);
        }

        for (uint32_t f : ws.active_doc) {
            if (f >= static_cast<uint32_t>(D)) continue;
            for (int k : pos_inv[f]) {
                if (ws.match_cnt[k] == 0) ws.touched.push_back(k);
                int s = static_cast<int>(states[static_cast<size_t>(k) * D + f]);
                int depth = 1 + ((s - INC_THRESH) >> 4); // Pure-integer 3-bit automaton confidence [1..7]!
                ws.match_cnt[k] = static_cast<uint16_t>(ws.match_cnt[k] + depth);
            }
        }

        const bool swa_on = use_swa && (swa_count > 0);
        for (int y = 0; y < num_classes; ++y) {
            ws.scores[y] = swa_on ? static_cast<int>(bias_acc[y] / swa_count) : bias[y];
        }

        for (int k : ws.touched) {
            uint16_t m = ws.match_cnt[k];
            ws.match_cnt[k] = 0;
            if (do_cdrop && drop_clause_skip(train_seed, k, drop_num, drop_den)) {
                ws.act[k] = 0;
                continue;
            }
            if (static_cast<int>(m) < min_match) {
                ws.act[k] = 0;
                continue;
            }
            int g = static_cast<int>(m) - min_match + 1;
            if (g > grade_cap) g = grade_cap;
            ws.act[k] = static_cast<uint16_t>(g);

            const size_t base = static_cast<size_t>(k) * num_classes;
            if (swa_on) {
                for (int y = 0; y < num_classes; ++y)
                    ws.scores[y] += g * static_cast<int>(W_acc[base + y] / swa_count);
            } else {
                const int16_t* wr = W.data() + base;
                for (int y = 0; y < num_classes; ++y) ws.scores[y] += g * wr[y];
            }
        }

        int best_y = 0;
        for (int y = 1; y < num_classes; ++y) {
            if (ws.scores[y] > ws.scores[best_y]) best_y = y;
        }
        return best_y;
    }

    void train_sample(const uint32_t* feats, int n_feats, int true_label,
                      Workspace& ws, FastRNG& rng, uint64_t train_seed,
                      bool update_automata = true) {
        forward(feats, n_feats, ws, train_seed, false);

        int hardest_wrong = (true_label + 1) % num_classes;
        int hardest_s = -2000000000;
        for (int y = 0; y < num_classes; ++y) {
            if (y != true_label && ws.scores[y] > hardest_s) {
                hardest_s = ws.scores[y]; hardest_wrong = y;
            }
        }
        int s_true = ws.scores[true_label];
        int margin = s_true - hardest_s;
        if (margin >= T_margin) {
            for (int k : ws.touched) ws.act[k] = 0;
            return;
        }

        if (margin > 0) {
            if (!rng.bernoulli(static_cast<uint32_t>(T_margin - margin), static_cast<uint32_t>(T_margin))) {
                for (int k : ws.touched) ws.act[k] = 0;
                return;
            }
        }

        uint32_t eff_den = update_automata ? 2U : 4U;
        if (rng.bernoulli(1U, eff_den)) {
            bias[true_label]    = std::clamp(bias[true_label] + 1, -T_margin * 4, T_margin * 4);
            bias[hardest_wrong] = std::clamp(bias[hardest_wrong] - 1, -T_margin * 4, T_margin * 4);
        }

        for (int k : ws.touched) {
            uint16_t a = ws.act[k];
            if (a == 0) continue;
            if (!rng.bernoulli(1U, eff_den)) continue;
            int16_t* wr = W.data() + static_cast<size_t>(k) * num_classes;
            wr[true_label]    = static_cast<int16_t>(std::clamp(static_cast<int>(wr[true_label]) + 1, -W_max, W_max));
            wr[hardest_wrong] = static_cast<int16_t>(std::clamp(static_cast<int>(wr[hardest_wrong]) - 1, -W_max, W_max));
        }

        if (update_automata) {
            if (static_cast<int>(ws.doc_mask.size()) != D) ws.doc_mask.assign(D, 0);
            for (uint32_t f : ws.active_doc) if (f < static_cast<uint32_t>(D)) ws.doc_mask[f] = 1;

            const bool do_cdrop = (drop_num > 0 && drop_den > 1);
            const uint32_t f_den = std::max<uint32_t>(2, spec_den);

            auto update_class_clauses = [&](int cls, bool is_pos_target) {
                for (int k : class_clauses[cls]) {
                    if (do_cdrop && drop_clause_skip(train_seed, k, drop_num, drop_den)) continue;
                    int8_t pol = owner_pol[k];
                    bool want_fire = is_pos_target ? (pol > 0) : (pol < 0);
                    uint16_t a = ws.act[k];

                    if (want_fire) {
                        // Memorize active words in clause k's subspace (prob 1/4 vs 1/1 erosion -> auto >80% precision!)
                        for (uint32_t f : ws.active_doc) {
                            if (f >= static_cast<uint32_t>(D)) continue;
                            if (!in_clause_subspace(k, f, sub_mask)) continue;
                            int8_t s = states[static_cast<size_t>(k) * D + f];
                            if (s < INC_THRESH) {
                                if (max_inc > 0 && inc_count[k] >= max_inc) continue;
                                if ((rng.next_u32() & 3U) == 0U) set_state_pos(k, f, static_cast<int8_t>(s + 1));
                            } else if (s < MAX_STATE) {
                                if ((rng.next_u32() & 1U) == 0U) states[static_cast<size_t>(k) * D + f] = static_cast<int8_t>(s + 1);
                            }
                        }
                        if (!cl_pos[k].empty() && rng.bounded(f_den) == 0) {
                            uint32_t f = cl_pos[k][rng.bounded(static_cast<uint32_t>(cl_pos[k].size()))];
                            if (!ws.doc_mask[f]) {
                                int8_t s = states[static_cast<size_t>(k) * D + f];
                                if (s > 0) set_state_pos(k, f, static_cast<int8_t>(s - 1));
                            }
                        }
                    } else if (a > 0) {
                        // Deterministic 100% erosion on wrong-class active words -> stop-words & noise auto-rejected!
                        for (uint32_t f : ws.active_doc) {
                            if (f >= static_cast<uint32_t>(D)) continue;
                            if (!in_clause_subspace(k, f, sub_mask)) continue;
                            int8_t s = states[static_cast<size_t>(k) * D + f];
                            if (s > 0) set_state_pos(k, f, static_cast<int8_t>(s - 1));
                        }
                    }
                }
            };

            update_class_clauses(true_label, true);
            update_class_clauses(hardest_wrong, false);

            for (uint32_t f : ws.active_doc) if (f < static_cast<uint32_t>(D)) ws.doc_mask[f] = 0;
        }

        for (int k : ws.touched) ws.act[k] = 0;
    }

    size_t active_literals() const {
        size_t tot = 0;
        for (int k = 0; k < K; ++k) tot += cl_pos[k].size();
        return tot;
    }

    size_t train_state_bytes() const {
        return states.size() + W.size() * sizeof(int16_t);
    }

    size_t compact_inference_bytes() const {
        // Honest byte count: (uint16_t feat + uint8_t depth) = 3B per active lit for D<=65535
        size_t lit_b = active_literals() * (D <= 65535 ? 3ULL : 5ULL) + static_cast<size_t>(K) * 2ULL;
        size_t w_b   = static_cast<size_t>(K) * num_classes;
        return lit_b + w_b;
    }

    void save_checkpoint(const std::string& path) const {
        std::ofstream os(path, std::ios::binary);
        if (!os) throw std::runtime_error("Cannot open sparse checkpoint: " + path);
        int32_t hdr[4] = {num_classes, K, D, swa_count};
        os.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        os.write(reinterpret_cast<const char*>(states.data()), states.size());
        os.write(reinterpret_cast<const char*>(W.data()), W.size() * sizeof(int16_t));
        os.write(reinterpret_cast<const char*>(bias.data()), bias.size() * sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(W_acc.data()), W_acc.size() * sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(bias_acc.data()), bias_acc.size() * sizeof(int64_t));
    }
};

} // namespace utm
