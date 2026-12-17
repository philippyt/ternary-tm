#include <cassert>
#include <iostream>
#include <vector>
#include "y_automaton.hpp"
#include "head_tm_layer.hpp"
#include "conv_tm_layer.hpp"

using namespace dttm;

// Test 1: Verify Kleene 3-valued logic (contradiction veto vs abstain tolerance vs blank reject)
void test_kleene_logic() {
    FastRNG rng(123);
    TernaryClauseBank bank;
    bank.init(1, 8, rng, 3, 4, 8, /*abs_num=*/1, /*abs_den=*/3, /*max_c=*/0, 0, false);

    // Manually set clause 0: +1 on features 0,1,2,3; -1 on features 4,5 (6 included literals)
    for (int f = 0; f < 4; ++f) bank.set_arm_hub(0, f, TernaryClauseBank::ARM_IGN, TernaryClauseBank::ARM_POS);
    for (int f = 4; f < 6; ++f) bank.set_arm_hub(0, f, TernaryClauseBank::ARM_IGN, TernaryClauseBank::ARM_NEG);
    assert(bank.inc_count[0] == 6);

    // Exact match: 0..3 = +1, 4..5 = -1
    uint64_t zp = 0b00001111ULL;
    uint64_t zn = 0b00110000ULL;
    assert(bank.eval_clause(0, &zp, &zn) == 1);

    // 2 abstains (features 2,3 = 0): 2/6 <= 1/3 -> Kleene FORGIVES -> fires!
    uint64_t zp_abs2 = 0b00000011ULL;
    uint64_t zn_abs2 = 0b00110000ULL;
    assert(bank.eval_clause(0, &zp_abs2, &zn_abs2) == 1);

    // 3 abstains (features 1,2,3 = 0): 3/6 > 1/3 -> does NOT fire
    uint64_t zp_abs3 = 0b00000001ULL;
    uint64_t zn_abs3 = 0b00110000ULL;
    assert(bank.eval_clause(0, &zp_abs3, &zn_abs3) == 0);

    // 1 hard contradiction (feature 0 = -1 instead of +1) -> VETOED immediately!
    uint64_t zp_con = 0b00001110ULL;
    uint64_t zn_con = 0b00110001ULL;
    assert(bank.eval_clause(0, &zp_con, &zn_con) == 0);

    // All abstains (blank patch) -> rejected!
    uint64_t z0 = 0ULL;
    assert(bank.eval_clause(0, &z0, &z0) == 0);

    std::cout << "[PASS] Kleene 3-valued clause logic (exact / abstain-forgive / contra-veto / blank-reject)\n";
}

// Test 2: Asymmetric Polarized Ternary Automaton under heavy distractors + 20% label noise + ternary missingness!
// Task: 16 features; true rule is XOR of (f0, f1) XOR (f2 == +1 && f3 == -1), with 12 pure random
// distractors, 20% missing (0) inputs, and 20% flipped training labels. Evaluated on CLEAN unseen data.
void test_y_automaton_noisy_distractors() {
    FastRNG rng(777);
    const int D = 16;
    HeadTMLayer tm;
    tm.init(2, 64, D, rng, /*T=*/40, /*W_max=*/16, /*s=*/15, 16, /*max_inc=*/8, /*abs=*/1, 3, false);

    auto make_sample = [&](FastRNG& r, bool noisy) -> std::pair<TernaryMap, int> {
        TernaryMap m(1, 1, D);
        int8_t raw[D];
        for (int f = 0; f < D; ++f) raw[f] = (r.next_u32() & 1U) ? 1 : -1;
        // Bimodal / XOR rule on first 4 features + 12 pure distractors
        int xor01 = (raw[0] != raw[1]) ? 1 : 0;
        int and23 = (raw[2] == 1 && raw[3] == -1) ? 1 : 0;
        int label = (xor01 ^ and23);

        for (int f = 0; f < D; ++f) {
            // 15% ternary missingness (0 = unknown) on distractors and 10% on signal
            if (noisy && f >= 4 && r.bernoulli(1, 5)) m.data[f] = 0;
            else m.data[f] = raw[f];
        }
        if (noisy && r.bernoulli(1, 5)) label ^= 1; // 20% label noise!
        return {m, label};
    };

    HeadTMLayer::ForwardCache cache;
    std::vector<int32_t> bv;
    std::vector<int8_t> ce;

    for (int step = 0; step < 12000; ++step) {
        auto [x, y] = make_sample(rng, true);
        tm.forward(x, cache);
        tm.backward_and_update(y, cache, bv, ce, false, rng);
    }

    int correct = 0;
    const int N_test = 2000;
    for (int i = 0; i < N_test; ++i) {
        auto [x, y] = make_sample(rng, false);
        int pred = tm.forward(x, cache);
        if (pred == y) ++correct;
    }
    double acc = 100.0 * correct / N_test;
    std::cout << "[TEST] Y-Shaped 3-Arm Automaton (XOR+AND, 12 distractors, 20% label noise): "
              << acc << "% clean test accuracy (avg_inc=" << (tm.bank.avg_included_x10() / 10.0) << ")\n";
    assert(acc > 90.0);
    std::cout << "[PASS] Y-Shaped 3-Arm Automaton breaks XOR symmetry and rejects noisy distractors!\n";
}

// Test 3: Verify 2-layer Discrete Clause Target-Prop actually trains hidden Layer 1!
void test_2layer_target_prop() {
    FastRNG rng(999);
    // 4x4 ternary input with 4 channels:
    // Class 1 iff ANY 2x2 corner contains a specific 2-channel diagonal motif (+1 on ch0 at top-left, -1 on ch1 at bottom-right)
    ConvTMLayer conv1;
    conv1.init(/*C_in=*/4, /*C_out=*/8, /*K=*/3, /*stride=*/1, /*K_clauses=*/32,
               /*n_classes=*/2, rng, 10, 1, 12, 15, 16, 8, 1, 4, 2);
    HeadTMLayer head;
    head.init(2, 48, 2 * 2 * 8, rng, 15, 16, 15, 16, 10, 1, 3);

    auto make_spatial = [&](FastRNG& r) -> std::pair<TernaryMap, int> {
        TernaryMap m(4, 4, 4);
        for (auto& v : m.data) v = static_cast<int8_t>(static_cast<int>(r.bounded(3)) - 1);
        // Clear accidental motifs first
        for (int y = 0; y < 3; ++y) {
            for (int x = 0; x < 3; ++x) {
                if (m.at(y, x, 0) == 1 && m.at(y + 1, x + 1, 1) == -1 && m.at(y, x + 1, 2) == 1) {
                    m.at(y, x, 0) = -1;
                }
            }
        }
        int label = r.next_u32() & 1U;
        if (label == 1) {
            int py = static_cast<int>(r.bounded(3));
            int px = static_cast<int>(r.bounded(3));
            m.at(py, px, 0) = 1;
            m.at(py + 1, px + 1, 1) = -1;
            m.at(py, px + 1, 2) = 1;
        }
        return {m, label};
    };

    ConvTMLayer::ForwardCache c1;
    TernaryMap pooled;
    HeadTMLayer::ForwardCache hc;
    std::vector<int32_t> hv, unp, bv;
    std::vector<int8_t> ce;

    for (int step = 0; step < 6000; ++step) {
        auto [x, y] = make_spatial(rng);
        conv1.forward(x, c1);
        ternary_pool_2x2(c1.out_map, pooled, 1);
        head.forward(pooled, hc);
        head.backward_and_update(y, hc, hv, ce, true, rng);
        unpool_2x2_votes(hv, 2, 2, 8, unp);
        conv1.add_dtfa_votes(ce, c1, unp, 1);
        conv1.backward_and_update(x, c1, unp, bv, false, rng);
    }

    int correct = 0;
    const int N_test = 1000;
    for (int i = 0; i < N_test; ++i) {
        auto [x, y] = make_spatial(rng);
        conv1.forward(x, c1);
        ternary_pool_2x2(c1.out_map, pooled, 1);
        int pred = head.forward(pooled, hc);
        if (pred == y) ++correct;
    }
    double acc = 100.0 * correct / N_test;
    std::cout << "[TEST] 2-Layer Conv-TM + Discrete Clause Target-Prop on translation-invariant spatial motif: "
              << acc << "% (conv1 avg_inc=" << (conv1.bank.avg_included_x10() / 10.0)
              << ", head avg_inc=" << (head.bank.avg_included_x10() / 10.0) << ")\n";
    assert(acc > 80.0);
    std::cout << "[PASS] 2-Layer Deep Ternary Conv-TM learns spatial hierarchy end-to-end!\n";
}

int main() {
    test_kleene_logic();
    test_y_automaton_noisy_distractors();
    test_2layer_target_prop();
    std::cout << "\nALL CORE COMPONENT TESTS PASSED!\n";
    return 0;
}
