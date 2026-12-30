#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <vector>
#include "ttm/clause_bank.hpp"
#include "ttm/conv_head.hpp"
#include "ttm/patch_encoder.hpp"
#include "ttm/sparse_tm.hpp"
#include "ttm/stacked_vision_tm.hpp"
#include "ttm/vision_tm.hpp"

using namespace ttm;

static Image make_synth_image(int H, int W, int C, int label, FastRNG& rng) {
    Image img;
    img.H = H; img.W = W; img.C = C; img.label = label;
    img.px.resize(static_cast<size_t>(C) * H * W);
    for (int c = 0; c < C; ++c) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int base = ((label * 37 + c * 53) & 127) + 40;
                if ((label & 1) && y < H / 2) base += 50;
                if ((label & 2) && x < W / 2) base -= 35;
                int v = base + static_cast<int>(rng.bounded(40)) - 20;
                img.at(c, y, x) = static_cast<uint8_t>(clamp_i(v, 0, 255));
            }
        }
    }
    return img;
}

static void test_clause_bank_kleene_and_subspace() {
    FastRNG rng(123);
    std::vector<int> off = {0, 32};
    std::vector<int> len = {32, 32};
    ClauseBank bank;
    bank.init(2, 64, rng, 16, 16, 1, 2, 0, &off, &len);

    std::vector<int8_t> z(64, 0);
    std::vector<int8_t> before = bank.states;
    bank.feedback_type1_avx2(0, 1, z.data(), rng);
    assert(bank.states == before);

    for (int j = 0; j < 64; ++j) z[j] = 1;
    for (int step = 0; step < 20; ++step) bank.feedback_type1_avx2(0, 1, z.data(), rng);
    assert(bank.inc_count[0] > 0);
    assert(bank.inc_count[1] == 0);
    for (int i = 0; i < bank.inc_count[0]; ++i) {
        int gf = static_cast<int>(bank.clause_lits_ptr(0)[i] >> 1);
        assert(gf >= 0 && gf < 32);
    }

    ClauseBank bank_copy = bank;
    FastRNG r1(999), r2(999);
    for (int j = 0; j < 64; ++j) z[j] = static_cast<int8_t>(static_cast<int>(r1.bounded(3)) - 1);
    r1.reseed(777);
    r2.reseed(777);
    bank.max_included = static_cast<int>(bank.inc_count[0]);
    bank_copy.max_included = bank.max_included;
    bank.feedback_type1_avx2(0, 1, z.data(), r1);
    bank_copy.feedback_type1_sparse_fn(0, [&](int gf) { return z[gf]; }, r2);
    assert(bank.states == bank_copy.states);
    assert(bank.inc_count == bank_copy.inc_count);
    std::cout << "[PASS] test_clause_bank_kleene_and_subspace\n";
}

static void test_conv_head_avx2_vs_csa_and_ext_bp() {
    FastRNG rng(42);
    TernaryMap m;
    m.resize(16, 16, 32);
    for (int8_t& v : m.data) v = static_cast<int8_t>(static_cast<int>(rng.bounded(3)) - 1);

    ConvHead head;
    head.init(10, 80, 16, 16, 32, 3, 1, rng, 2000, 128, 32, 24, 1, 2, 4, 6, 8, 1, 4, 75, true, 1);
    for (int k = 0; k < head.K; ++k) {
        int len = head.bank.sub_len[k];
        for (int t = 0; t < 12; ++t) {
            int j = static_cast<int>(rng.bounded(static_cast<uint32_t>(len)));
            int8_t s = (rng.next_u32() & 1U) ? int8_t{24} : int8_t{-24};
            head.bank.set_state_local(k, j, s);
        }
    }

    ChannelPlane cp;
    cp.build_stride1(m);
    BitChannelPlane bp;
    bp.build_stride1(m);

    ConvHead::ForwardCache c_avx, c_csa, c_ext;
    std::vector<uint64_t> ext_bp;
    int p_avx = head.forward(m, cp, c_avx, 12345ULL, false);
    int p_csa = head.forward_csa(m, bp, c_csa, 12345ULL, false, nullptr);
    int p_ext = head.forward_csa(m, bp, c_ext, 12345ULL, false, &ext_bp);

    assert(p_avx == p_csa && p_csa == p_ext);
    assert(c_avx.class_scores == c_csa.class_scores);
    assert(c_csa.class_scores == c_ext.class_scores);
    assert(c_avx.active_clauses == c_csa.active_clauses);
    assert(c_csa.active_clauses == c_ext.active_clauses);
    assert(c_avx.best_g == c_csa.best_g);

    for (int C : {13, 32, 532}) {
        TernaryMap m8;
        m8.resize(8, 8, C);
        for (int8_t& v : m8.data) v = static_cast<int8_t>(static_cast<int>(rng.bounded(3)) - 1);
        ChannelPlane cp8;
        cp8.build_stride1(m8);
        for (int c = 0; c < C; ++c) {
            const int8_t* dp = cp8.data.data() + static_cast<size_t>(c << 1) * cp8.plane_stride + cp8.pad_before;
            const int8_t* dn = dp + cp8.plane_stride;
            for (int p = 0; p < 64; ++p) {
                int8_t v = m8.data[static_cast<size_t>(p) * C + c];
                int8_t ep = (v > 0) ? int8_t{1} : ((v < 0) ? int8_t{-2} : int8_t{0});
                int8_t en = (v < 0) ? int8_t{1} : ((v > 0) ? int8_t{-2} : int8_t{0});
                assert(dp[p] == ep && dn[p] == en);
            }
        }
    }
    std::cout << "[PASS] test_conv_head_avx2_vs_csa_and_ext_bp\n";
}

static void test_vision_bit_pairs_and_zca_4row() {
    FastRNG rng(55);
    std::vector<Image> imgs;
    for (int i = 0; i < 40; ++i) imgs.push_back(make_synth_image(32, 32, 3, i % 4, rng));
    std::vector<int> idxs(imgs.size());
    std::iota(idxs.begin(), idxs.end(), 0);

    VisionConfig cfg;
    cfg.H = 32; cfg.W = 32; cfg.C = 3; cfg.num_classes = 4;
    cfg.hires_clauses = 40; cfg.hires2_clauses = 40; cfg.mid_clauses = 40;
    cfg.coarse_clauses = 40; cfg.wide_clauses = 24; cfg.pyr_clauses = 24;
    cfg.view_mode = 2; cfg.dense_k5 = true; cfg.seed = 7;

    VisionTM vtm;
    vtm.init(cfg);
    VisionTM::Workspace ws_full, ws_bp;
    vtm.forward(imgs[0], ws_full, 0ULL, false);
    vtm.forward_l1_bit_pairs_only(imgs[0], ws_bp);
    for (size_t b = 0; b < vtm.branches.size(); ++b) {
        assert(ws_full.br[b].hires_c.bit_pair == ws_bp.br[b].hires_c.bit_pair);
        assert(ws_full.br[b].hires2_c.bit_pair == ws_bp.br[b].hires2_c.bit_pair);
        assert(ws_full.br[b].mid_c.bit_pair == ws_bp.br[b].mid_c.bit_pair);
        assert(ws_full.br[b].coarse_c.bit_pair == ws_bp.br[b].coarse_c.bit_pair);
    }

    WhitenedPatchEncoder enc;
    enc.fit_unsupervised(imgs, idxs, 16, 4, true, 45, 0.1, 1, 24, 2000, 15, 47, true, rng, true, 175, true);
    std::vector<TernaryPatch128> g_fast;
    enc.encode_patches(imgs[3], g_fast);
    assert(g_fast.size() == 32 * 32);

    enc.zca.D_pad = 64;
    std::vector<int16_t> W64(static_cast<size_t>(48) * 64, 0);
    for (int j = 0; j < 48; ++j)
        std::copy_n(enc.zca.W_q10.data() + static_cast<size_t>(j) * 48, 48, W64.data() + static_cast<size_t>(j) * 64);
    enc.zca.W_q10 = std::move(W64);
    std::vector<TernaryPatch128> g_ref;
    enc.encode_patches(imgs[3], g_ref);
    for (size_t i = 0; i < g_fast.size(); ++i) {
        assert(g_fast[i].pos[0] == g_ref[i].pos[0] && g_fast[i].pos[1] == g_ref[i].pos[1]);
        assert(g_fast[i].neg[0] == g_ref[i].neg[0] && g_fast[i].neg[1] == g_ref[i].neg[1]);
    }
    std::cout << "[PASS] test_vision_bit_pairs_and_zca_4row\n";
}

static void test_stacked_vision_end_to_end() {
    FastRNG rng(88);
    std::vector<Image> tr, va;
    for (int i = 0; i < 48; ++i) tr.push_back(make_synth_image(32, 32, 3, i % 4, rng));
    for (int i = 0; i < 16; ++i) va.push_back(make_synth_image(32, 32, 3, i % 4, rng));
    std::vector<int> idx(tr.size());
    std::iota(idx.begin(), idx.end(), 0);

    VisionConfig vcfg;
    vcfg.H = 32; vcfg.W = 32; vcfg.C = 3; vcfg.num_classes = 4;
    vcfg.hires_clauses = 40; vcfg.hires2_clauses = 40; vcfg.mid_clauses = 40;
    vcfg.coarse_clauses = 40; vcfg.wide_clauses = 24; vcfg.pyr_clauses = 24;
    vcfg.T_margin = 400; vcfg.view_mode = 2; vcfg.dense_k5 = true; vcfg.seed = 42;

    StackedVisionTM m;
    m.stage1.init(vcfg);
    std::vector<VisionTM::Workspace> ws1(8);
    for (int b0 = 0; b0 < 16; b0 += 8) {
        for (int b = 0; b < 8; ++b) m.stage1.forward(tr[b0 + b], ws1[b], 100ULL + b0 + b, false);
        m.stage1.backward_batch_and_update(tr.data() + b0, ws1.data(), 8, rng);
    }
    m.stage1.accumulate_swa();

    StackedVisionConfig sc;
    sc.num_classes = 4; sc.m_parts = 16; sc.patch_filters = 16;
    sc.k_mid = 32; sc.k_d2 = 32; sc.k_k5 = 32; sc.k_wide = 16; sc.k_wide2 = 16; sc.k_pyr = 16;
    sc.T_margin = 400; sc.seed = 42;
    m.freeze_stage1_and_init_stage2(sc, tr, idx, va, false);

    std::vector<StackedVisionTM::Workspace> ws2(8);
    StackedVisionTM::ThreadScratch tscr;
    for (int b = 0; b < 8; ++b) m.forward(tr[b], ws2[b], 500ULL + b, false, false, 0, 0ULL, false, &tscr);
    m.backward_batch_clauses(tr.data(), ws2.data(), 8, rng, 2000, 75);
    for (int b = 0; b < 8; ++b) m.forward(tr[b], ws2[b], 600ULL + b, false, true, 0, 0ULL, false, &tscr);
    m.backward_batch_weights(tr.data(), ws2.data(), 8, rng, 2000, 512, true);
    m.accumulate_stage2_swa();
    m.compute_train_centring(tr, idx, true, true, 32);

    StackedVisionTM::Workspace wa, wb;
    std::vector<int32_t> sa_raw, sb_cen;
    int sum_w = 0;
    m.forward_tta(va[0], wa, true, true, 6, true, false, false, &sa_raw, nullptr, nullptr, &sum_w);
    m.forward_tta(va[0], wb, true, true, 6, true, false, true, &sb_cen);
    for (int y = 0; y < 4; ++y) {
        int32_t expected = static_cast<int32_t>(static_cast<int64_t>(sa_raw[y]) - static_cast<int64_t>(sum_w) * m.train_mean_offset[y]);
        assert(sb_cen[y] == expected);
    }

    const std::string ckpt_path = "test_stacked_vision_roundtrip.sttm";
    m.save_checkpoint(ckpt_path);
    StackedVisionTM m2;
    m2.load_checkpoint(ckpt_path);
    std::remove(ckpt_path.c_str());
    StackedVisionTM::Workspace w1, w2;
    assert(m.forward(va[0], w1, 0ULL, true, true, 0, 0ULL, true) ==
           m2.forward(va[0], w2, 0ULL, true, true, 0, 0ULL, true));
    assert(w1.s1_scores == w2.s1_scores);
    assert(w1.s2_scores == w2.s2_scores);
    assert(w1.joint_scores == w2.joint_scores);
    std::vector<int32_t> s2_raw, s2_cen;
    m2.forward_tta(va[0], w2, true, true, 6, true, false, false, &s2_raw);
    m2.forward_tta(va[0], w2, true, true, 6, true, false, true, &s2_cen);
    assert(s2_raw == sa_raw && s2_cen == sb_cen);

    std::vector<Image> gtr, gva;
    for (int i = 0; i < 32; ++i) gtr.push_back(make_synth_image(28, 28, 1, i % 4, rng));
    for (int i = 0; i < 8; ++i)  gva.push_back(make_synth_image(28, 28, 1, i % 4, rng));
    std::vector<int> gidx(gtr.size());
    std::iota(gidx.begin(), gidx.end(), 0);
    VisionConfig gvc = vcfg;
    gvc.H = 28; gvc.W = 28; gvc.C = 1;
    StackedVisionTM gm;
    gm.stage1.init(gvc);
    gm.freeze_stage1_and_init_stage2(sc, gtr, gidx, gva, false);
    StackedVisionTM::Workspace gws;
    gm.forward(gva[0], gws, 0ULL, false, true);
    assert(gws.m1.H == 16 && gws.m1.W == 16 && gws.m1.C == gm.C_stage2);
    int gsum_w = 0;
    gm.forward_tta(gva[0], gws, false, true, 9, false, true, false, nullptr, nullptr, nullptr, &gsum_w);
    assert(gsum_w == 10);
    std::cout << "[PASS] test_stacked_vision_end_to_end\n";
}

static void test_sparse_tm() {
    FastRNG rng(2025);
    SparseTM model;
    model.init(2, 40, 64, rng, 100, 128, 32, 16, 1, 16, 1, 4, 1, 8);
    SparseTM::Workspace ws;
    for (int ep = 0; ep < 10; ++ep) {
        for (int i = 0; i < 120; ++i) {
            int y = i & 1;
            std::vector<uint32_t> feats;
            for (int f = 0; f < 8; ++f) feats.push_back(static_cast<uint32_t>(y * 16 + f));
            feats.push_back(static_cast<uint32_t>(32 + rng.bounded(32)));
            model.train_sample(feats.data(), static_cast<int>(feats.size()), y, ws, rng, rng.next_u64() | 1ULL, true);
        }
        model.accumulate_swa();
    }
    int ok = 0;
    for (int i = 0; i < 40; ++i) {
        int y = i & 1;
        std::vector<uint32_t> feats;
        for (int f = 0; f < 8; ++f) feats.push_back(static_cast<uint32_t>(y * 16 + f));
        if (model.forward(feats.data(), static_cast<int>(feats.size()), ws, 0ULL, true) == y) ++ok;
    }
    assert(ok >= 38);
    std::cout << "[PASS] test_sparse_tm (" << ok << "/40)\n";
}

static void test_pool_2x2_nonsat_avx2_exact() {
    FastRNG rng(314);
    for (int C : {17, 32, 63, 532}) {
        TernaryMap in, out;
        in.resize(16, 16, C);
        for (int8_t& v : in.data) v = static_cast<int8_t>(static_cast<int>(rng.bounded(3)) - 1);
        pool_2x2_nonsat(in, out);
        assert(out.H == 8 && out.W == 8 && out.C == C);
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) {
                const int8_t* p00 = in.pixel_ptr(y * 2, x * 2);
                const int8_t* p01 = in.pixel_ptr(y * 2, x * 2 + 1);
                const int8_t* p10 = in.pixel_ptr(y * 2 + 1, x * 2);
                const int8_t* p11 = in.pixel_ptr(y * 2 + 1, x * 2 + 1);
                const int8_t* dst = out.pixel_ptr(y, x);
                for (int c = 0; c < C; ++c) {
                    int cp = (p00[c] > 0) + (p01[c] > 0) + (p10[c] > 0) + (p11[c] > 0);
                    int cu = (p00[c] == 0) + (p01[c] == 0) + (p10[c] == 0) + (p11[c] == 0);
                    int8_t ref = (cp >= 2) ? int8_t{1} : ((cp == 1 || cu >= 2) ? int8_t{0} : int8_t{-1});
                    assert(dst[c] == ref);
                }
            }
        }
    }
    std::cout << "[PASS] test_pool_2x2_nonsat_avx2_exact\n";
}

static void test_patch_encoder_avx2_4patch_exact() {
    FastRNG rng(271);
    std::vector<Image> imgs;
    for (int i = 0; i < 40; ++i) imgs.push_back(make_synth_image(32, 32, 3, i % 4, rng));
    std::vector<int> idxs(imgs.size());
    std::iota(idxs.begin(), idxs.end(), 0);

    WhitenedPatchEncoder enc;
    enc.fit_unsupervised(imgs, idxs, 32, 4, true, 45, 0.1, 1, 24, 2000, 15, 47, true, rng, true, 175, true);
    assert(enc.W64_feat == 2 && enc.ac_only_mode && enc.mis_pen == 1);

    std::vector<TernaryPatch128> pbuf;
    TernaryMap fast_map, ref_map;
    enc.encode_to_16x16(imgs[5], pbuf, fast_map);

    enc.ac_only_mode = false;
    enc.encode_to_16x16(imgs[5], pbuf, ref_map);
    assert(fast_map.H == ref_map.H && fast_map.W == ref_map.W && fast_map.C == ref_map.C);
    assert(fast_map.data == ref_map.data);
    std::cout << "[PASS] test_patch_encoder_avx2_4patch_exact\n";
}

static void test_conv_head_sparse_fires_and_shard() {
    FastRNG rng(77);
    TernaryMap m;
    m.resize(16, 16, 32);
    for (int8_t& v : m.data) v = static_cast<int8_t>(static_cast<int>(rng.bounded(3)) - 1);

    ConvHead h1;
    h1.init(4, 64, 16, 16, 32, 3, 1, rng, 1000, 128, 32, 16, 1, 2, 4, 6, 8, 1, 4, 75, true, 1);
    for (int k = 0; k < h1.K; ++k) {
        int len = h1.bank.sub_len[k];
        int nl = (k < 32) ? 6 : 1;
        for (int t = 0; t < nl; ++t) {
            int j = static_cast<int>(rng.bounded(static_cast<uint32_t>(len)));
            h1.bank.set_state_local(k, j, (rng.next_u32() & 1U) ? int8_t{24} : int8_t{-24});
        }
    }
    ChannelPlane cp;
    cp.build_stride1(m);
    BitChannelPlane bp;
    bp.build_stride1(m);

    ConvHead::ForwardCache c_avx, c_csa;
    int p_avx = h1.forward(m, cp, c_avx, 999ULL, false);
    int p_csa = h1.forward_csa(m, bp, c_csa, 999ULL, false, nullptr);
    assert(p_avx == p_csa);
    assert(c_avx.class_scores == c_csa.class_scores);
    assert(c_avx.active_clauses == c_csa.active_clauses);
    assert(c_avx.best_g == c_csa.best_g);

    ConvHead h2 = h1;
    std::vector<ConvHead::ForwardCache> caches(4, c_csa);
    std::vector<const ConvHead::ForwardCache*> cptrs(4);
    std::vector<int> labels = {0, 1, 2, 3};
    for (int b = 0; b < 4; ++b) cptrs[b] = &caches[b];
    FastRNG ra(555), rb(555);
    h1.backward_batch_shard(labels.data(), cptrs.data(), 4, ra);
    h2.backward_batch_shard(labels.data(), cptrs.data(), 4, rb);
    assert(h1.bank.states == h2.bank.states);
    assert(h1.bank.inc_count == h2.bank.inc_count);
    std::cout << "[PASS] test_conv_head_sparse_fires_and_shard\n";
}

int main() {
    test_clause_bank_kleene_and_subspace();
    test_conv_head_avx2_vs_csa_and_ext_bp();
    test_pool_2x2_nonsat_avx2_exact();
    test_patch_encoder_avx2_4patch_exact();
    test_conv_head_sparse_fires_and_shard();
    test_vision_bit_pairs_and_zca_4row();
    test_stacked_vision_end_to_end();
    test_sparse_tm();
    std::cout << "All TTM tests passed.\n";
    return 0;
}
