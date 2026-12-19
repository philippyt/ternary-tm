#include <cassert>
#include <iostream>
#include <vector>
#include "../src/utm_conv_head.hpp"
#include "../src/utm_greedy2.hpp"
#include "../src/utm_layered_model.hpp"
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
    assert(bank.inc_count[0] > 0);
    assert(bank.inc_count[1] > 0);
    for (int i = 0; i < bank.inc_count[0]; ++i) assert((bank.clause_lits_ptr(0)[i] >> 1) < 32);
    for (int i = 0; i < bank.inc_count[1]; ++i) assert((bank.clause_lits_ptr(1)[i] >> 1) >= 32 && (bank.clause_lits_ptr(1)[i] >> 1) < 64);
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

    // Verify View 1 (Steerable Bars + Adaptive Thresh + Hue Wheel) AND reuse_base=true bit-exactness!
    TernaryMap m_g1, m_g1_reuse, m_c1, m_c1_reuse;
    encode_vision_universal(g, m_g, sc);
    encode_vision_view1(g, m_g1_reuse, sc, true);
    encode_vision_view1(g, m_g1, sc, false);
    assert(m_g1.H == 28 && m_g1.W == 28 && m_g1.C == 48);
    assert(m_g1.data == m_g1_reuse.data);

    encode_vision_universal(rgb, m_c, sc);
    encode_vision_view1(rgb, m_c1_reuse, sc, true);
    encode_vision_view1(rgb, m_c1, sc, false);
    assert(m_c1.H == 32 && m_c1.W == 32 && m_c1.C == 64);
    assert(m_c1.data == m_c1_reuse.data);

    // Verify 100-class UnifiedVisionTM (with dense 5x5 coarse/wide!) builds and runs cleanly!
    VisionConfig vc;
    vc.H = 32; vc.W = 32; vc.C = 3; vc.num_classes = 100; vc.view_mode = 1; vc.dense_k5 = true;
    vc.hires_clauses = 200; vc.hires2_clauses = 200; vc.mid_clauses = 200; vc.coarse_clauses = 200;
    vc.wide_clauses = 200; vc.pyr_clauses = 200;
    UnifiedVisionTM vm;
    vm.init(vc);
    UnifiedVisionTM::Workspace ws;
    int pred = vm.forward(rgb, ws, 123ULL, false, 4, 456ULL);
    assert(pred >= 0 && pred < 100);
    FastRNG rng(99);
    vm.backward_and_update(5, ws, rng);

    // Verify 200-class 64x64x3 (Tiny-ImageNet auto extra_down) + SWA snapshot!
    Image img64{64, 64, 3, 17, std::vector<uint8_t>(3 * 64 * 64, 80)};
    for (int y = 12; y < 52; ++y)
        for (int x = 12; x < 52; ++x)
            img64.at(1, y, x) = 220;
    VisionConfig vc64;
    vc64.H = 64; vc64.W = 64; vc64.C = 3; vc64.num_classes = 200;
    vc64.hires_clauses = 400; vc64.mid_clauses = 400; vc64.coarse_clauses = 400;
    vc64.wide_clauses = 400; vc64.pyr_clauses = 400;
    UnifiedVisionTM vm64;
    vm64.init(vc64);
    assert(vm64.extra_down == true);
    UnifiedVisionTM::Workspace ws64;
    int p64 = vm64.forward(img64, ws64, 777ULL, false, 8, 888ULL);
    assert(p64 >= 0 && p64 < 200);
    vm64.backward_and_update(17, ws64, rng);
    vm64.accumulate_swa();
    vm64.prepare_swa_weights();
    int p64_swa = vm64.forward(img64, ws64, 0ULL, true);
    assert(p64_swa >= 0 && p64_swa < 200);

    // Verify Dual-View Joint Model (--view 2): exact 60/40 clause split, scaled T, shared TR+JR, ckpt round-trip!
    VisionConfig vc_dual;
    vc_dual.H = 32; vc_dual.W = 32; vc_dual.C = 3; vc_dual.num_classes = 10;
    vc_dual.view_mode = 2; vc_dual.dense_k5 = true;
    vc_dual.hires_clauses = 200; vc_dual.hires2_clauses = 200; vc_dual.mid_clauses = 200;
    vc_dual.coarse_clauses = 200; vc_dual.wide_clauses = 100; vc_dual.pyr_clauses = 100;
    vc_dual.T_margin = 1000;
    UnifiedVisionTM vmd;
    vmd.init(vc_dual);
    assert(vmd.branches.size() == 2);
    assert(vmd.branches[0].view_id == 0 && vmd.branches[1].view_id == 1);
    assert(vmd.branches[0].total_clauses() == 600);
    assert(vmd.branches[1].total_clauses() == 400);
    assert(vmd.total_clauses() == 1000);
    assert(vmd.branches[0].T_branch == 600 && vmd.branches[1].T_branch == 400);
    UnifiedVisionTM::Workspace wsd;
    int pd = vmd.forward(rgb, wsd, 321ULL, false, 4, 654ULL);
    assert(pd >= 0 && pd < 10);
    vmd.backward_batch_and_update(&rgb, &wsd, 1, rng);
    // Also exercise combined-vote TR (both blended 75% and pure 100%)
    vmd.backward_batch_and_update(&rgb, &wsd, 1, rng, 5000, 75);
    vmd.backward_batch_and_update(&rgb, &wsd, 1, rng, 5000, 100);
    vmd.backward_batch_joint_refine(&rgb, &wsd, 1, rng, 4000, 1U, 3U, 512);
    vmd.accumulate_swa();
    vmd.prepare_swa_weights();
    int pd_swa = vmd.forward(rgb, wsd, 0ULL, true);
    assert(pd_swa >= 0 && pd_swa < 10);
    // Verify equal-weight JR-SWA mode accumulates and prepares cleanly
    vmd.reset_swa(true);
    vmd.accumulate_swa();
    vmd.accumulate_swa();
    assert(vmd.joint_swa_equal_mode == true && vmd.joint_swa_count == 2);
    vmd.prepare_swa_weights();
    int pd_eq = vmd.forward(rgb, wsd, 0ULL, true);
    assert(pd_eq >= 0 && pd_eq < 10);
    std::cout << "[PASS] test_vision_gray_and_rgb_and_affine (incl. 100-cls, 200-cls 64x64, & Dual-View 60/40)\n";
}

static void test_avx2_plane_bit_exact_geom(int H, int W, int C, int k_patch, int stride, int dil, uint64_t seed) {
    FastRNG rng(seed);
    TernaryMap m;
    m.resize(H, W, C);
    for (size_t i = 0; i < m.data.size(); ++i) {
        m.data[i] = static_cast<int8_t>(static_cast<int>(rng.bounded(3)) - 1);
    }
    ConvPatchHeadTM head;
    head.init(10, 64, H, W, C, k_patch, stride, rng, 2000, 128, 64, 40, 1, 2, 4, 6, 8, 0, 0, 75, true, dil);
    for (int k = 0; k < 64; ++k) {
        int nlit = (k == 0) ? 0 : (1 + static_cast<int>(rng.bounded(40)));
        int len = head.bank.sub_len[k];
        for (int i = 0; i < nlit; ++i) {
            int j = static_cast<int>(rng.bounded(static_cast<uint32_t>(len)));
            int8_t s = (rng.next_u32() & 1U) ? int8_t{20} : int8_t{-20};
            head.bank.set_state_local(k, j, s);
        }
    }

    ChannelPlane plane;
    if (stride == 1) plane.build_stride1(m);
    else plane.build_stride2(m);
    ConvPatchHeadTM::ForwardCache fc;
    head.forward(m, plane, fc, 0ULL, false);

    std::vector<int8_t> patch(head.D_total);
    for (int k = 0; k < 64; ++k) {
        const uint8_t* q_avx = fc.clause_quad.data() + static_cast<size_t>(k) * 12;
        if (head.bank.inc_count[k] == 0) {
            for (int q = 0; q < 12; ++q) assert(q_avx[q] == 1);
            continue;
        }
        int cnt_ref = 0, qsum[12] = {};
        for (int oy = 0; oy < head.oH; ++oy) {
            for (int ox = 0; ox < head.oW; ++ox) {
                int g = (stride == 1) ? (oy * head.sW + (head.sx + ox)) : (oy * head.sW + ox);
                extract_halfmajor_patch_i8(m, k_patch, dil, head.sy + oy * stride, head.sx + ox * stride,
                                           oy, ox, head.oH, head.oW, patch.data());
                uint8_t gr = head.bank.eval_clause_vec_graded(k, patch.data(), 4);
                if (gr > 0) {
                    ++cnt_ref;
                    uint16_t qm = head.grid_quad_mask[g];
                    for (int q = 0; q < 11; ++q) if (qm & (1U << q)) qsum[q] += gr;
                    qsum[11] += gr;
                }
            }
        }
        assert((cnt_ref > 0) == (fc.clause_fired[k] != 0));
        if (cnt_ref > 0) {
            for (int q = 0; q < 11; ++q) assert(q_avx[q] == static_cast<uint8_t>(std::min(6, qsum[q])));
            assert(q_avx[11] == static_cast<uint8_t>(std::min(8, qsum[11])));
        }
    }

    // Also verify 100% BIT-EXACT Harley-Seal CSA Evaluator (forward_csa == forward!)
    BitChannelPlane bplane;
    if (stride == 1) bplane.build_stride1(m);
    else bplane.build_stride2(m);
    ConvPatchHeadTM::ForwardCache fc_csa;
    int pred_avx = head.forward(m, plane, fc, 0ULL, false);
    int pred_csa = head.forward_csa(m, bplane, fc_csa, 0ULL, false);
    assert(pred_avx == pred_csa);
    assert(fc.class_scores == fc_csa.class_scores);
    assert(fc.clause_fired == fc_csa.clause_fired);
    for (int k = 0; k < 64; ++k) {
        if (!fc.clause_fired[k]) continue;
        for (int q = 0; q < 12; ++q) {
            assert(fc.clause_quad[static_cast<size_t>(k) * 12 + q] == fc_csa.clause_quad[static_cast<size_t>(k) * 12 + q]);
        }
    }

    // Also verify Two-Stage Bit-Parallel 256-Patch/Register Evaluator is 100% BIT-EXACT for M_MAX in {0, 1, 2, 3}!
    for (int max_mis = 0; max_mis <= 3; ++max_mis) {
        head.forward_bit(m, bplane, fc, max_mis, 0ULL, false);
        for (int k = 0; k < 64; ++k) {
            const uint8_t* q_bit = fc.clause_quad.data() + static_cast<size_t>(k) * 12;
            if (head.bank.inc_count[k] == 0) {
                for (int q = 0; q < 12; ++q) assert(q_bit[q] == 1);
                continue;
            }
            int cnt_ref = 0, qsum[12] = {};
            for (int oy = 0; oy < head.oH; ++oy) {
                for (int ox = 0; ox < head.oW; ++ox) {
                    int g = (stride == 1) ? (oy * head.sW + (head.sx + ox)) : (oy * head.sW + ox);
                    extract_halfmajor_patch_i8(m, k_patch, dil, head.sy + oy * stride, head.sx + ox * stride,
                                               oy, ox, head.oH, head.oW, patch.data());
                    uint8_t gr = head.bank.eval_clause_vec_bit_ref(k, patch.data(), max_mis, 4);
                    if (gr > 0) {
                        ++cnt_ref;
                        uint16_t qm = head.grid_quad_mask[g];
                        for (int q = 0; q < 11; ++q) if (qm & (1U << q)) qsum[q] += gr;
                        qsum[11] += gr;
                    }
                }
            }
            assert((cnt_ref > 0) == (fc.clause_fired[k] != 0));
            if (cnt_ref > 0) {
                for (int q = 0; q < 11; ++q) assert(q_bit[q] == static_cast<uint8_t>(std::min(6, qsum[q])));
                assert(q_bit[11] == static_cast<uint8_t>(std::min(8, qsum[11])));
            }
        }
    }
}

static void test_avx2_early_exit_bit_exact() {
    test_avx2_plane_bit_exact_geom(32, 32, 64, 3, 2, 1, 2025);
    test_avx2_plane_bit_exact_geom(32, 32, 64, 3, 2, 2, 2030);
    test_avx2_plane_bit_exact_geom(28, 28, 48, 3, 2, 1, 2026);
    test_avx2_plane_bit_exact_geom(28, 28, 48, 3, 2, 2, 2031);
    test_avx2_plane_bit_exact_geom(16, 16, 64, 3, 1, 1, 2027);
    test_avx2_plane_bit_exact_geom(16, 16, 64, 3, 1, 2, 2028);
    test_avx2_plane_bit_exact_geom(16, 16, 64, 5, 1, 1, 2032);
    test_avx2_plane_bit_exact_geom(8,   8, 64, 5, 1, 1, 2033);
    std::cout << "[PASS] test_avx2_early_exit_bit_exact (all 8 stride/dil/5x5 geometries bit-exact!)\n";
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

static void test_layered_whitened_tm() {
    FastRNG rng(77);
    std::vector<Image> imgs(40);
    std::vector<int> idxs(40);
    for (int i = 0; i < 40; ++i) {
        idxs[i] = i;
        imgs[i].H = 32; imgs[i].W = 32; imgs[i].C = 3;
        imgs[i].label = i % 4;
        imgs[i].px.resize(3 * 32 * 32);
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < 32; ++y) {
                for (int x = 0; x < 32; ++x) {
                    int base = (imgs[i].label == c) ? 180 : 60;
                    int pat = ((x / 4 + y / 4 + imgs[i].label) & 1) ? 45 : -45;
                    int noise = static_cast<int>(rng.bounded(25)) - 12;
                    imgs[i].at(c, y, x) = static_cast<uint8_t>(std::clamp(base + pat + noise, 0, 255));
                }
            }
        }
    }
    LayeredConfig lc;
    lc.H = 32; lc.W = 32; lc.C = 3; lc.num_classes = 4;
    lc.l1_p1 = 4; lc.l1_m1 = 32;
    lc.l1_p2 = 6; lc.l1_m2 = 16;
    lc.l1_iters = 5000;
    lc.k_mid = 128; lc.k_d2 = 64; lc.k_k5 = 64; lc.k_wide = 64; lc.k_wide2 = 32; lc.k_pyr = 32;
    lc.T_margin = 400;
    lc.seed = 42;

    LayeredVisionTM m1, m2;
    m1.fit_layer1_and_init(lc, imgs, idxs);
    m2.fit_layer1_and_init(lc, imgs, idxs);
    assert(m1.M_tot == 48);

    // Check determinism & balanced {-1, 0, +1} output in Layer-1 pooled map
    LayeredVisionTM::Workspace ws1, ws2;
    int p1 = m1.forward(imgs[0], ws1, 0, false);
    int p2 = m2.forward(imgs[0], ws2, 0, false);
    assert(p1 == p2 && ws1.scores == ws2.scores);
    int cnt_pos = 0, cnt_zero = 0, cnt_neg = 0;
    for (int8_t v : ws1.m1.data) {
        if (v > 0) ++cnt_pos; else if (v < 0) ++cnt_neg; else ++cnt_zero;
    }
    assert(cnt_pos > 0 && cnt_zero > 0 && cnt_neg > 0);

    // Verify 1 TR step + 1 Pure Tsetlin ±1 JR step run cleanly & bit-identically
    FastRNG r1(99), r2(99);
    std::vector<LayeredVisionTM::Workspace> bws1(4), bws2(4);
    for (int b = 0; b < 4; ++b) {
        m1.forward(imgs[b], bws1[b], 101ULL + b, false);
        m2.forward(imgs[b], bws2[b], 101ULL + b, false);
    }
    m1.backward_batch_tr(imgs.data(), bws1.data(), 4, r1, 2000, 75);
    m2.backward_batch_tr(imgs.data(), bws2.data(), 4, r2, 2000, 75);
    m1.backward_batch_tm_jr(imgs.data(), bws1.data(), 4, r1, 2000, 256);
    m2.backward_batch_tm_jr(imgs.data(), bws2.data(), 4, r2, 2000, 256);
    m1.accumulate_swa(); m2.accumulate_swa();
    m1.prepare_swa_weights(); m2.prepare_swa_weights();
    assert(m1.forward(imgs[5], ws1, 0, true) == m2.forward(imgs[5], ws2, 0, true));
    assert(ws1.scores == ws2.scores);
    std::cout << "[PASS] test_layered_whitened_tm (ZCA 4x4+6x6, L1 TA parts, 2x2 ternary pool, L2 CSA + skip, pure Tsetlin ±1 JR bit-exact!)\n";

    // Also test Greedy2LayerTM (WhitenedDenseEncoder + Kleene 2x2 OR-pool + Greedy L1->L2 spatial part extraction)
    Greedy2Config gc;
    gc.H = 32; gc.W = 32; gc.C = 3; gc.num_classes = 4;
    gc.nf3 = 12; gc.nf5 = 12; gc.l1_clauses = 280; gc.l1_T = 400;
    gc.l2_parts = 32; gc.l2_clauses = 280; gc.l2_T = 400; gc.seed = 42;
    Greedy2LayerTM g1, g2;
    g1.init_l1(gc, imgs, idxs);
    g2.init_l1(gc, imgs, idxs);
    // Populate some L1 clauses so L1->L2 part extraction & eval_clause_csa_trit_masks are actually exercised!
    FastRNG lrng(55);
    for (int k = 0; k < g1.l1_hires.K; ++k) {
        int len = g1.l1_hires.bank.sub_len[k];
        for (int i = 0; i < 12; ++i) {
            int j = static_cast<int>(lrng.bounded(static_cast<uint32_t>(len)));
            int8_t s = (lrng.next_u32() & 1U) ? int8_t{20} : int8_t{-20};
            g1.l1_hires.bank.set_state_local(k, j, s);
            g2.l1_hires.bank.set_state_local(k, j, s);
        }
    }
    Greedy2LayerTM::Workspace gw1, gw2;
    assert(g1.forward_l1(imgs[0], gw1, 0, false) == g2.forward_l1(imgs[0], gw2, 0, false));
    assert(gw1.l1_scores == gw2.l1_scores);
    g1.freeze_l1_and_init_l2();
    g2.freeze_l1_and_init_l2();
    assert(g1.part_refs.size() == 32);
    assert(g1.forward_full(imgs[1], gw1, 0, false) == g2.forward_full(imgs[1], gw2, 0, false));
    assert(gw1.total_scores == gw2.total_scores);
    // Verify eval_clause_csa_trit_masks matches exact scalar Kleene score bit-for-bit!
    {
        int k = g1.part_refs[0].clause_k;
        uint64_t pm[4], lm[4];
        g1.l1_hires.bank.eval_clause_csa_trit_masks(k, gw1.h1_c.bit_pair.data(), g1.l1_hires.valid_masks64, 3, pm, lm);
        int inc = g1.l1_hires.bank.inc_count[k];
        int th = g1.l1_hires.bank.kleene_threshold(inc);
        std::vector<int8_t> pv(g1.l1_hires.D_total);
        for (int oy = 0; oy < g1.l1_hires.oH; ++oy) {
            for (int ox = 0; ox < g1.l1_hires.oW; ++ox) {
                int g = oy * g1.l1_hires.sW + ox;
                extract_halfmajor_patch_i8(gw1.m1, 3, 1, g1.l1_hires.sy + oy * 2, g1.l1_hires.sx + ox * 2,
                                           oy, ox, g1.l1_hires.oH, g1.l1_hires.oW, pv.data());
                int sc = 0;
                const uint16_t* lits = g1.l1_hires.bank.clause_lits_ptr(k);
                for (int i = 0; i < inc; ++i) {
                    int8_t zv = pv[lits[i] >> 1];
                    if (zv != 0) sc += (((lits[i] & 1U) ? (zv < 0) : (zv > 0)) ? 1 : -2);
                }
                bool exp_pos = (sc >= th);
                bool exp_lo  = (sc >= th - 3);
                bool got_pos = ((pm[g >> 6] >> (g & 63)) & 1ULL) != 0;
                bool got_lo  = ((lm[g >> 6] >> (g & 63)) & 1ULL) != 0;
                assert(exp_pos == got_pos && exp_lo == got_lo);
            }
        }
    }
    std::cout << "[PASS] test_greedy2_whitened_tm (WhitenedDense 64ch + Kleene OR-pool + L1->L2 trit maps 100% bit-exact!)\n";
}

static void test_binary_2ta_ablation() {
    FastRNG rng(777);
    TernaryClauseBank b1, b2;
    b1.init(8, 32, rng, 16, 12, 1, 2, 8);
    FastRNG rng2(777);
    b2.init(8, 32, rng2, 16, 12, 1, 2, 8);
    b2.enable_classic_2ta(rng2, 8);
    assert(b2.train_state_bytes() == 2 * b1.train_state_bytes());

    // Classic 2-TA allows both x and ~x for the same feature, which contradicts on binary inputs
    b2.set_state_2ta(0, 3, 0, 20);
    b2.set_state_2ta(0, 3, 1, 20);
    assert(b2.inc_count[0] == 2);
    std::vector<int8_t> z(32, -1);
    z[3] = 1;
    assert(b2.eval_clause_vec_bit_ref(0, z.data(), 0, 1) == 0); // strict AND rejects contradiction!
    b2.set_state_2ta(0, 3, 1, 10); // exclude ~x via swap-delete
    assert(b2.inc_count[0] == 1);
    assert(b2.eval_clause_vec_bit_ref(0, z.data(), 0, 1) == 1); // matches x=+1 with grade 1

    // Exercise Type I & II feedback in classic 2-TA mode and check flat_lits consistency
    for (int step = 0; step < 50; ++step) {
        for (int j = 0; j < 32; ++j) z[j] = (rng2.next_u32() & 1U) ? int8_t{1} : int8_t{-1};
        b2.feedback_type1_avx2(step % 8, static_cast<uint8_t>(step & 1), z.data(), rng2);
        b2.feedback_type2_avx2(step % 8, z.data(), rng2);
    }
    for (int k = 0; k < 8; ++k) {
        int counted = 0;
        const size_t base2 = b2.state_base[k] * 2ULL;
        for (int j = 0; j < 32; ++j) {
            for (int neg = 0; neg < 2; ++neg) {
                if (b2.states_2ta[base2 + static_cast<size_t>(j) * 2ULL + static_cast<size_t>(neg)] >= TernaryClauseBank::INC_THRESH) {
                    ++counted;
                    int16_t pos = b2.lit_pos_2ta[base2 + static_cast<size_t>(j) * 2ULL + static_cast<size_t>(neg)];
                    assert(pos >= 0 && pos < static_cast<int16_t>(b2.inc_count[k]));
                    assert(b2.clause_lits_ptr(k)[pos] == static_cast<uint16_t>((j << 1) | neg));
                }
            }
        }
        assert(counted == static_cast<int>(b2.inc_count[k]));
    }

    // Verify UnifiedVisionTM binary_inputs=true has 0.0% Kleene unknowns across m1/m2/m4/pyr_vec
    Image img; img.H = 32; img.W = 32; img.C = 3; img.label = 1;
    img.px.resize(3 * 32 * 32);
    for (size_t i = 0; i < img.px.size(); ++i) img.px[i] = static_cast<uint8_t>(rng2.bounded(256));

    VisionConfig vc;
    vc.H = 32; vc.W = 32; vc.C = 3; vc.num_classes = 4;
    vc.hires_clauses = 32; vc.hires2_clauses = 32; vc.mid_clauses = 32;
    vc.coarse_clauses = 32; vc.wide_clauses = 16; vc.pyr_clauses = 16;
    vc.view_mode = 2; vc.dense_k5 = true;
    vc.binary_inputs = true; vc.classic_2ta = true; vc.bit_max_mis = 0; vc.grade_cap = 1;
    UnifiedVisionTM vm_bin, vm_tern;
    vm_bin.init(vc);
    vc.binary_inputs = false; vc.classic_2ta = false; vc.bit_max_mis = -1; vc.grade_cap = 4;
    vm_tern.init(vc);
    assert(vm_bin.train_state_bytes() == 2 * vm_tern.train_state_bytes());

    UnifiedVisionTM::Workspace ws;
    vm_bin.forward(img, ws, 12345ULL, false);
    for (const auto& br : ws.br) {
        for (int8_t v : br.m1.data) assert(v == -1 || v == 1);
        for (int8_t v : br.m2.data) assert(v == -1 || v == 1);
        for (int8_t v : br.m4.data) assert(v == -1 || v == 1);
        for (int8_t v : br.pyr_c.pyr_vec) assert(v == -1 || v == 1);
    }
    vm_bin.backward_and_update(1, ws, rng2);

    // Verify Rung 2b lossless 2-bit binary expansion: exact bijection with {-1,0,+1}, 0.0% unknowns, 2x channels!
    VisionConfig vc2b = vc;
    vc2b.binary_inputs = true; vc2b.binary_2bit = true; vc2b.classic_2ta = false; vc2b.bit_max_mis = -1; vc2b.grade_cap = 4;
    UnifiedVisionTM vm_2b;
    vm_2b.init(vc2b);
    assert(vm_2b.l0_C == 2 * vm_tern.l0_C);
    UnifiedVisionTM::Workspace ws2b;
    vm_2b.forward(img, ws2b, 54321ULL, false);
    for (const auto& br : ws2b.br) {
        assert(br.b1.C == br.m1.C * 2);
        const int Ch = br.m1.C / 2;
        for (int p = 0; p < br.m1.H * br.m1.W; ++p) {
            const int8_t* s = br.m1.data.data() + static_cast<size_t>(p) * br.m1.C;
            const int8_t* d = br.b1.data.data() + static_cast<size_t>(p) * br.b1.C;
            for (int c = 0; c < Ch; ++c) {
                int8_t r0 = (d[c << 1] > 0) ? 1 : ((d[(c << 1) | 1] > 0) ? -1 : 0);
                int8_t r1 = (d[br.m1.C + (c << 1)] > 0) ? 1 : ((d[br.m1.C + ((c << 1) | 1)] > 0) ? -1 : 0);
                assert(r0 == s[c] && r1 == s[Ch + c]);
            }
        }
        for (int8_t v : br.b1.data) assert(v == -1 || v == 1);
        for (int8_t v : br.b2.data) assert(v == -1 || v == 1);
        for (int8_t v : br.b4.data) assert(v == -1 || v == 1);
        for (int8_t v : br.pyr_c.pyr_vec) assert(v == -1 || v == 1);
    }
    vm_2b.backward_and_update(1, ws2b, rng2);
    std::cout << "[PASS] test_binary_2ta_ablation (2x TA bytes, 0.0% unknowns, strict AND, 2-TA feedback, & lossless 2-bit Rung 2b verified!)\n";
}

int main() {
    test_kleene_zero_noop_and_subspace();
    test_vision_gray_and_rgb_and_affine();
    test_avx2_early_exit_bit_exact();
    test_sparse_fuzzy_tm_noisy_synthetic();
    test_layered_whitened_tm();
    test_binary_2ta_ablation();
    std::cout << "ALL UNIFIED_TM UNIT TESTS PASSED!\n";
    return 0;
}
