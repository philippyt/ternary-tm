#include <cassert>
#include <iostream>
#include <vector>
#include "../src/utm_conv_head.hpp"
#include "../src/utm_model.hpp"
#include "../src/utm_sparse_tm.hpp"
#include "../src/utm_vision.hpp"

using namespace utm;

static void test_kleene_zero_noop_and_subspace() {
    FastRNG rng(7);
    TernaryClauseBank bank;
    std::vector<int> off = {0, 32, 0};
    std::vector<int> len = {32, 32, 64};
    bank.init(3, 64, rng, 16, 12, 1, 2, 10, &off, &len);
    auto before = bank.states;

    // All-zero (Kleene unknown) input must cause ZERO automaton updates on fired Type I and Type II!
    std::vector<int8_t> z_zero(64, 0);
    for (int step = 0; step < 20; ++step) {
        for (int k = 0; k < 3; ++k) {
            bank.feedback_type1_avx2(k, 1, z_zero.data(), rng);
            bank.feedback_type2_avx2(k, z_zero.data(), rng);
        }
    }
    assert(bank.states == before);

    // Non-zero input: clause 0 must ONLY include features in [0..32), clause 1 ONLY in [32..64)
    std::vector<int8_t> z_one(64, 1);
    for (int step = 0; step < 30; ++step) {
        bank.feedback_type1_avx2(0, 1, z_one.data(), rng);
        bank.feedback_type1_avx2(1, 1, z_one.data(), rng);
    }
    assert(!bank.clause_lits[0].empty());
    assert(!bank.clause_lits[1].empty());
    for (uint32_t c : bank.clause_lits[0]) assert((c >> 1) < 32);
    for (uint32_t c : bank.clause_lits[1]) assert((c >> 1) >= 32 && (c >> 1) < 64);
    std::cout << "[PASS] test_kleene_zero_noop_and_subspace\n";
}

static void test_vision_gray_and_rgb_and_affine() {
    Image g{28, 28, 1, 3, std::vector<uint8_t>(28 * 28, 0)};
    for (int y = 6; y < 22; ++y) g.at(0, y, 14) = 240;
    VisionScratch sc;
    TernaryMap m_g;
    encode_vision_universal(g, m_g, sc);
    assert(m_g.H == 28 && m_g.W == 28 && m_g.C == 48);

    Image rot = affine_image_int(g, 8, 1060, 32, 1, -1, true);
    assert(rot.H == 28 && rot.W == 28 && rot.C == 1);

    Image rgb{32, 32, 3, 5, std::vector<uint8_t>(3 * 32 * 32, 100)};
    for (int y = 8; y < 24; ++y)
        for (int x = 8; x < 24; ++x)
            rgb.at(0, y, x) = 230;
    TernaryMap m_c;
    encode_vision_universal(rgb, m_c, sc);
    assert(m_c.H == 32 && m_c.W == 32 && m_c.C == 64);

    // Verify 100-class UnifiedVisionTM builds and runs cleanly!
    VisionConfig vc;
    vc.H = 32; vc.W = 32; vc.C = 3; vc.num_classes = 100;
    vc.hires_clauses = 200; vc.mid_clauses = 200; vc.coarse_clauses = 200;
    vc.wide_clauses = 200; vc.pyr_clauses = 200;
    UnifiedVisionTM vm;
    vm.init(vc);
    UnifiedVisionTM::Workspace ws;
    int pred = vm.forward(rgb, ws, 123ULL, false, 4, 456ULL);
    assert(pred >= 0 && pred < 100);
    FastRNG rng(99);
    vm.backward_and_update(5, ws, rng);
    std::cout << "[PASS] test_vision_gray_and_rgb_and_affine (incl. 100-class forward/backward)\n";
}

static void test_sparse_fuzzy_tm_noisy_synthetic() {
    // 200 sparse features, 4 classes, 3 active features per row, 20% label+feature noise!
    FastRNG rng(42);
    const int D = 200, C = 4, N_tr = 2000, N_te = 400;
    std::vector<std::vector<uint32_t>> xtr(N_tr), xte(N_te);
    std::vector<int> ytr(N_tr), yte(N_te);
    auto gen = [&](std::vector<std::vector<uint32_t>>& xs, std::vector<int>& ys, bool add_noise) {
        for (size_t i = 0; i < xs.size(); ++i) {
            int cls = static_cast<int>(i % C);
            uint32_t f0 = static_cast<uint32_t>(cls * 40 + rng.bounded(20));
            uint32_t f1 = static_cast<uint32_t>(cls * 40 + 20 + rng.bounded(20));
            uint32_t f2 = static_cast<uint32_t>(160 + cls * 10 + rng.bounded(10));
            int lbl = cls;
            if (add_noise && rng.bounded(5) == 0) { // 20% noise!
                lbl = static_cast<int>(rng.bounded(C));
                f2 = static_cast<uint32_t>(160 + rng.bounded(40));
            }
            xs[i] = {f0, f1, f2};
            ys[i] = lbl;
        }
    };
    gen(xtr, ytr, true);
    gen(xte, yte, false);

    SparseFuzzyTM stm;
    stm.init(C, 80, D, rng, 60, 64, 40, 8, 1, 16, 1, 4, 0, 0);
    SparseFuzzyTM::Workspace ws;
    for (int ep = 0; ep < 15; ++ep) {
        for (int i = 0; i < N_tr; ++i) {
            stm.train_sample(xtr[i].data(), static_cast<int>(xtr[i].size()), ytr[i], ws, rng, rng.next_u64() | 1ULL, true);
        }
        if (ep >= 8) stm.accumulate_swa();
    }
    int ok = 0;
    for (int i = 0; i < N_te; ++i) {
        if (stm.forward(xte[i].data(), static_cast<int>(xte[i].size()), ws, 0ULL, true) == yte[i]) ++ok;
    }
    double acc = 100.0 * ok / N_te;
    std::cout << "[PASS] test_sparse_fuzzy_tm_noisy_synthetic (clean test acc under 20% train noise = " << acc << "%)\n";
    assert(acc >= 95.0);
}

int main() {
    test_kleene_zero_noop_and_subspace();
    test_vision_gray_and_rgb_and_affine();
    test_sparse_fuzzy_tm_noisy_synthetic();
    std::cout << "ALL UNIFIED_TM UNIT TESTS PASSED!\n";
    return 0;
}
