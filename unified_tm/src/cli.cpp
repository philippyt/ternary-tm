#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <string>
#include <vector>
#include "ttm/dataset.hpp"
#include "ttm/sparse_tm.hpp"
#include "ttm/stacked_vision_tm.hpp"
#include "ttm/vision_tm.hpp"

using namespace ttm;

struct Args {
    std::string task = "stacked_vision";
    std::string train_path;
    std::string test_path;
    std::string save_path;
    std::string load_path;
    std::string save_stage1;
    std::string load_stage1;

    int val_split = 0;
    int threads = 8;
    uint64_t seed = 42;
    int batch = 0;
    int tta = 14;

    int flip = -1;
    int max_shift = 2;
    int max_deg = 8;
    int jitter = -1;
    int cutout = 5;

    int view = 2;
    int dense_k5 = 1;
    int clauses = -1;
    int T = -1;
    int S = 128;
    int max_inc = -1;
    int drop_den = 4;
    int epochs = -1;
    int refine_epochs = -1;
    int refine_drop_den = 8;
    int w_max_refine = 512;
    int comb_ep = 5;
    int comb_pct = 75;
    int comb_mult = 5;

    int stage2_clauses = 42000;
    int stage2_T = 7600;
    int stage2_epochs = 18;
    int stage2_refine_epochs = 4;
    int joint_refine_epochs = 14;
    int joint_T = 76000;
    int parts = 240;
    int patch_filters = 128;
    int stage1_drop_den = 4;
    int stage2_cutout = 3;
    int use_cls_map = 1;
    int run_probe = 1;

    int grade_cap = 16;
    int min_match = 1;
    int fdrop_den = 8;
    int w_max = 128;
};

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next_s = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        auto next_i = [&]() -> int { return (i + 1 < argc) ? std::stoi(argv[++i]) : 0; };
        if (k == "--task") a.task = next_s();
        else if (k == "--train") a.train_path = next_s();
        else if (k == "--test") a.test_path = next_s();
        else if (k == "--save") a.save_path = next_s();
        else if (k == "--load") a.load_path = next_s();
        else if (k == "--save-stage1") a.save_stage1 = next_s();
        else if (k == "--load-stage1") a.load_stage1 = next_s();
        else if (k == "--val-split") a.val_split = next_i();
        else if (k == "--threads") a.threads = next_i();
        else if (k == "--seed") a.seed = (i + 1 < argc) ? std::stoull(argv[++i]) : 42ULL;
        else if (k == "--batch") a.batch = next_i();
        else if (k == "--tta") a.tta = next_i();
        else if (k == "--flip") a.flip = next_i();
        else if (k == "--max-shift") a.max_shift = next_i();
        else if (k == "--max-deg") a.max_deg = next_i();
        else if (k == "--jitter") a.jitter = next_i();
        else if (k == "--cutout") a.cutout = next_i();
        else if (k == "--view") a.view = next_i();
        else if (k == "--k5") a.dense_k5 = next_i();
        else if (k == "--clauses") a.clauses = next_i();
        else if (k == "--T") a.T = next_i();
        else if (k == "--S") a.S = next_i();
        else if (k == "--max-inc") a.max_inc = next_i();
        else if (k == "--drop-den") a.drop_den = next_i();
        else if (k == "--epochs") a.epochs = next_i();
        else if (k == "--refine-epochs") a.refine_epochs = next_i();
        else if (k == "--refine-drop-den") a.refine_drop_den = next_i();
        else if (k == "--w-max-refine") a.w_max_refine = next_i();
        else if (k == "--comb-ep") a.comb_ep = next_i();
        else if (k == "--comb-pct") a.comb_pct = next_i();
        else if (k == "--comb-mult") a.comb_mult = next_i();
        else if (k == "--stage2-clauses") a.stage2_clauses = next_i();
        else if (k == "--stage2-T") a.stage2_T = next_i();
        else if (k == "--stage2-epochs") a.stage2_epochs = next_i();
        else if (k == "--stage2-refine-epochs") a.stage2_refine_epochs = next_i();
        else if (k == "--joint-refine-epochs") a.joint_refine_epochs = next_i();
        else if (k == "--joint-T") a.joint_T = next_i();
        else if (k == "--parts") a.parts = next_i();
        else if (k == "--patch-filters") a.patch_filters = next_i();
        else if (k == "--stage1-drop-den") a.stage1_drop_den = next_i();
        else if (k == "--stage2-cutout") a.stage2_cutout = next_i();
        else if (k == "--cls-map") a.use_cls_map = next_i();
        else if (k == "--probe") a.run_probe = next_i();
        else if (k == "--grade-cap") a.grade_cap = next_i();
        else if (k == "--min-match") a.min_match = next_i();
        else if (k == "--fdrop-den") a.fdrop_den = next_i();
        else if (k == "--w-max") a.w_max = next_i();
    }
    return a;
}

static VisionConfig make_vision_config(const ImageDataset& ds, const Args& a, int default_clauses, int default_T) {
    VisionConfig cfg;
    cfg.H = ds.H;
    cfg.W = ds.W;
    cfg.C = ds.C;
    cfg.num_classes = ds.num_classes;
    cfg.seed = a.seed;
    cfg.cutout_size = a.cutout;
    cfg.view_mode = a.view;
    cfg.dense_k5 = (a.dense_k5 != 0);
    cfg.spec_den = static_cast<uint32_t>(std::max(2, a.S));
    cfg.max_inc = (a.max_inc > 0) ? a.max_inc : 40;
    cfg.drop_den = static_cast<uint32_t>(std::max(0, a.drop_den));
    cfg.drop_num = (a.drop_den > 1) ? 1U : 0U;

    const int k_tot = (a.clauses > 0) ? a.clauses : default_clauses;
    const double r = static_cast<double>(k_tot) / 27000.0;
    cfg.hires_clauses  = std::max(cfg.num_classes * 2, static_cast<int>(5500 * r));
    cfg.hires2_clauses = std::max(cfg.num_classes * 2, static_cast<int>(5500 * r));
    cfg.mid_clauses    = std::max(cfg.num_classes * 2, static_cast<int>(5500 * r));
    cfg.coarse_clauses = std::max(cfg.num_classes * 2, static_cast<int>(4500 * r));
    cfg.wide_clauses   = std::max(cfg.num_classes * 2, static_cast<int>(3000 * r));
    cfg.pyr_clauses    = std::max(cfg.num_classes * 2, static_cast<int>(3000 * r));
    cfg.T_margin = (a.T > 0) ? a.T : default_T;
    return cfg;
}

static int run_text(const Args& a) {
    auto tr_all = SparseDataset::load_utms(a.train_path);
    auto te_ds  = SparseDataset::load_utms(a.test_path);

    int n_train = tr_all.N;
    int val_start = 0, val_n = 0;
    if (a.val_split > 0 && a.val_split < tr_all.N) {
        n_train = tr_all.N - a.val_split;
        val_start = n_train;
        val_n = a.val_split;
    }

    const int K = (a.clauses > 0) ? a.clauses : 400;
    const int T = (a.T > 0) ? a.T : 200;
    const int S = (a.S > 0 && a.S != 128) ? a.S : 32;
    const int max_inc = (a.max_inc > 0) ? a.max_inc : 200;
    const int ep_cl = (a.epochs >= 0) ? a.epochs : 15;
    const int ep_rf = (a.refine_epochs >= 0) ? a.refine_epochs : 5;

    FastRNG rng(a.seed);
    SparseTM model;
    model.init(tr_all.num_classes, K, tr_all.D, rng, T, a.w_max, max_inc,
               a.grade_cap, a.min_match, static_cast<uint32_t>(S),
               a.drop_den > 1 ? 1U : 0U, static_cast<uint32_t>(a.drop_den),
               a.fdrop_den > 1 ? 1U : 0U, static_cast<uint32_t>(a.fdrop_den));

    std::cout << "[Text] train=" << n_train << " val=" << val_n << " test=" << te_ds.N
              << " features=" << tr_all.D << " classes=" << tr_all.num_classes
              << " clauses=" << K << " T=" << T << " S=" << S << "\n" << std::flush;

    std::vector<int> order(n_train);
    std::iota(order.begin(), order.end(), 0);
    SparseTM::Workspace ws;
    std::vector<SparseTM::Workspace> ev_ws(a.threads);

    auto eval_ds = [&](const SparseDataset& ds, int start, int cnt, bool use_swa) -> double {
        if (cnt <= 0) return -1.0;
        int ok = 0;
        #pragma omp parallel for reduction(+:ok) schedule(static)
        for (int i = 0; i < cnt; ++i) {
            int tid = omp_get_thread_num();
            int idx = start + i;
            int64_t p0 = ds.indptr[idx], p1 = ds.indptr[idx + 1];
            int pred = model.forward(ds.indices.data() + p0, static_cast<int>(p1 - p0), ev_ws[tid], 0ULL, use_swa);
            if (pred == ds.labels[idx]) ++ok;
        }
        return 100.0 * ok / cnt;
    };

    const SparseDataset* eval_ptr = (val_n > 0) ? &tr_all : &te_ds;
    const int eval_start = (val_n > 0) ? val_start : 0;
    const int eval_n = (val_n > 0) ? val_n : te_ds.N;
    auto t0 = std::chrono::steady_clock::now();
    const int tot_ep = ep_cl + ep_rf;

    for (int ep = 1; ep <= tot_ep; ++ep) {
        const bool is_rf = (ep > ep_cl);
        if (ep == ep_cl + 1) {
            model.reset_swa();
            model.drop_num = 0;
        }
        for (int i = n_train - 1; i > 0; --i)
            std::swap(order[i], order[static_cast<int>(rng.bounded(static_cast<uint32_t>(i + 1)))]);
        for (int i = 0; i < n_train; ++i) {
            int idx = order[i];
            int64_t p0 = tr_all.indptr[idx], p1 = tr_all.indptr[idx + 1];
            model.train_sample(tr_all.indices.data() + p0, static_cast<int>(p1 - p0),
                               tr_all.labels[idx], ws, rng, rng.next_u64() | 1ULL, !is_rf);
        }
        model.decay_weights(is_rf ? 24 : 64);
        if (ep >= std::max(1, ep_cl / 2) || is_rf) model.accumulate_swa();

        if (ep == 1 || ep == ep_cl || ep == tot_ep || (ep % 5 == 0)) {
            double acc = eval_ds(*eval_ptr, eval_start, eval_n, model.swa_count > 0);
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  Epoch " << std::setw(2) << ep << "/" << tot_ep
                      << (is_rf ? " [weights]" : " [clauses]")
                      << " | eval=" << std::fixed << std::setprecision(2) << acc << "%"
                      << " | size=" << std::setprecision(1) << (model.compact_inference_bytes() / 1024.0) << " KB"
                      << " | " << el << "s\n" << std::flush;
        }
    }

    if (!a.save_path.empty()) model.save_checkpoint(a.save_path);
    double val_acc = (val_n > 0) ? eval_ds(tr_all, val_start, val_n, model.swa_count > 0) : -1.0;
    double test_acc = eval_ds(te_ds, 0, te_ds.N, model.swa_count > 0);
    std::cout << "[Result] val=" << std::fixed << std::setprecision(2) << val_acc
              << "% | test=" << test_acc << "% | clauses=" << model.K
              << " | size=" << std::setprecision(2) << (model.compact_inference_bytes() / 1048576.0) << " MB\n";
    return 0;
}

static int run_vision(const Args& a) {
    auto tr_ds = ImageDataset::load_utmi(a.train_path);
    auto te_ds = ImageDataset::load_utmi(a.test_path);

    int n_train = static_cast<int>(tr_ds.items.size());
    std::vector<Image> val_pool;
    if (a.val_split > 0 && a.val_split < n_train) {
        val_pool.assign(tr_ds.items.end() - a.val_split, tr_ds.items.end());
        n_train -= a.val_split;
    }
    const std::vector<Image>& eval_pool = !val_pool.empty() ? val_pool : te_ds.items;
    const bool is_gray = (tr_ds.C == 1);
    const bool flip = (a.flip >= 0) ? (a.flip != 0) : (!is_gray);
    const bool jitter = (a.jitter >= 0) ? (a.jitter != 0) : (!is_gray);
    const bool zero_border = is_gray;

    VisionConfig cfg = make_vision_config(tr_ds, a, 27000, 4000);
    VisionTM model;
    model.init(cfg);
    if (!a.load_path.empty()) model.load_checkpoint(a.load_path);

    const int ep_cl = (a.epochs >= 0) ? a.epochs : 16;
    const int ep_rf = (a.refine_epochs >= 0) ? a.refine_epochs : 6;
    const int tot_ep = ep_cl + ep_rf;
    const int T_rf = cfg.T_margin * 5;
    const int comb_T = cfg.T_margin * std::max(1, a.comb_mult);
    const int batch_sz = (a.batch > 0) ? a.batch : std::max(16, a.threads * 4);

    std::cout << "[Vision] " << cfg.H << "x" << cfg.W << "x" << cfg.C << " classes=" << cfg.num_classes
              << " | train=" << n_train << " val=" << val_pool.size() << " test=" << te_ds.items.size()
              << " | clauses=" << model.total_clauses() << " T=" << cfg.T_margin
              << " | epochs=" << ep_cl << "+" << ep_rf << "\n" << std::flush;

    std::vector<int> order(n_train);
    std::iota(order.begin(), order.end(), 0);
    FastRNG rng(a.seed + 1337ULL);
    std::vector<VisionTM::Workspace> tr_ws(batch_sz), ev_ws(a.threads);
    std::vector<Image> bimgs(batch_sz);
    std::vector<uint64_t> aseeds(batch_sz), bseeds(batch_sz), cseeds(batch_sz);

    auto eval_pool_fn = [&](const std::vector<Image>& pool, bool use_swa, int views, double* top5_out = nullptr) -> double {
        if (pool.empty()) return -1.0;
        if (use_swa) model.prepare_swa_weights();
        const int np = static_cast<int>(pool.size());
        int ok = 0, ok5 = 0;
        #pragma omp parallel for reduction(+:ok,ok5) schedule(static)
        for (int i = 0; i < np; ++i) {
            int tid = omp_get_thread_num();
            std::vector<int32_t> sc;
            int pred = model.forward_tta(pool[i], ev_ws[tid], use_swa, views, flip, zero_border, &sc);
            int lbl = pool[i].label;
            if (pred == lbl) ++ok;
            if (top5_out && cfg.num_classes >= 20) {
                int higher = 0;
                for (int y = 0; y < cfg.num_classes; ++y) if (sc[y] > sc[lbl]) ++higher;
                if (higher < 5) ++ok5;
            }
        }
        if (top5_out) *top5_out = 100.0 * ok5 / np;
        return 100.0 * ok / np;
    };

    auto t0 = std::chrono::steady_clock::now();
    for (int ep = 1; ep <= tot_ep; ++ep) {
        const bool is_rf = (ep > ep_cl);
        if (ep == ep_cl + 1) {
            if (a.refine_drop_den > 1) model.set_drop(1U, static_cast<uint32_t>(a.refine_drop_den));
            else model.set_drop(0, 0);
            model.reset_swa(true);
        }
        for (int i = n_train - 1; i > 0; --i)
            std::swap(order[i], order[static_cast<int>(rng.bounded(static_cast<uint32_t>(i + 1)))]);

        int cur_sh = is_rf ? std::max(1, a.max_shift - 1) : a.max_shift;
        int cur_dg = is_rf ? (a.max_deg / 2) : a.max_deg;
        int cur_cut = is_rf ? std::max(0, cfg.cutout_size - 2) : cfg.cutout_size;
        int tr_ok = 0;
        const bool need_seed = (!is_rf) || (a.refine_drop_den > 1);

        for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
            int bN = std::min(batch_sz, n_train - b0);
            for (int b = 0; b < bN; ++b) {
                aseeds[b] = rng.next_u64() | 1ULL;
                bseeds[b] = need_seed ? (rng.next_u64() | 1ULL) : 0ULL;
                cseeds[b] = cur_cut > 0 ? (rng.next_u64() | 1ULL) : 0ULL;
            }
            #pragma omp parallel for schedule(static) reduction(+:tr_ok)
            for (int b = 0; b < bN; ++b) {
                FastRNG ar(aseeds[b]);
                bimgs[b] = augment_image(tr_ds.items[order[b0 + b]], ar, flip, cur_sh, cur_dg, jitter, zero_border);
                if (model.forward(bimgs[b], tr_ws[b], bseeds[b], false, cur_cut, cseeds[b]) == bimgs[b].label) ++tr_ok;
            }
            if (!is_rf) {
                int cp = (a.comb_ep > 0 && ep >= a.comb_ep) ? a.comb_pct : 0;
                model.backward_batch_and_update(bimgs.data(), tr_ws.data(), bN, rng, cp > 0 ? comb_T : 0, cp);
            } else {
                model.backward_batch_tm_refine(bimgs.data(), tr_ws.data(), bN, rng, T_rf, a.w_max_refine);
            }
            if ((b0 + bN) % 10000 < batch_sz && (ep >= 2 || is_rf)) model.accumulate_swa();
        }
        if (is_rf) model.decay_weights(64);
        if (ep >= 2 || is_rf) model.accumulate_swa();

        double acc_1x = eval_pool_fn(eval_pool, model.joint_swa_count > 0, 1);
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "  Epoch " << std::setw(2) << ep << "/" << tot_ep
                  << (is_rf ? " [weights]" : " [clauses]")
                  << " | train=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train) << "%"
                  << " | eval=" << acc_1x << "%"
                  << " | " << std::setprecision(1) << el << "s\n" << std::flush;
    }

    if (!a.save_path.empty()) model.save_checkpoint(a.save_path);
    const bool swa_fin = (model.joint_swa_count > 0);
    double val_1x = eval_pool_fn(val_pool, swa_fin, 1);
    double val_tta = (a.tta > 1) ? eval_pool_fn(val_pool, swa_fin, a.tta) : val_1x;
    double te_top5 = -1.0;
    double te_1x = eval_pool_fn(te_ds.items, swa_fin, 1);
    double te_tta = (a.tta > 1) ? eval_pool_fn(te_ds.items, swa_fin, a.tta, cfg.num_classes >= 20 ? &te_top5 : nullptr) : te_1x;

    std::cout << "[Result] val=" << std::fixed << std::setprecision(2) << val_1x << "%/" << val_tta
              << "% | test=" << te_1x << "%/" << te_tta << "%";
    if (cfg.num_classes >= 20) std::cout << " | top5=" << te_top5 << "%";
    std::cout << " | clauses=" << model.total_clauses()
              << " | size=" << (model.compact_inference_bytes() / 1048576.0) << " MB\n";
    return 0;
}

static int run_stacked_vision(const Args& a) {
    auto tr_ds = ImageDataset::load_utmi(a.train_path);
    auto te_ds = ImageDataset::load_utmi(a.test_path);

    int n_train = static_cast<int>(tr_ds.items.size());
    std::vector<Image> val_pool;
    if (a.val_split > 0 && a.val_split < n_train) {
        val_pool.assign(tr_ds.items.end() - a.val_split, tr_ds.items.end());
        n_train -= a.val_split;
    }
    std::vector<int> train_indices(n_train);
    std::iota(train_indices.begin(), train_indices.end(), 0);
    const std::vector<Image>& eval_pool = !val_pool.empty() ? val_pool : te_ds.items;
    const bool is_gray = (tr_ds.C == 1);
    const bool flip = (a.flip >= 0) ? (a.flip != 0) : (!is_gray);
    const bool jitter = (a.jitter >= 0) ? (a.jitter != 0) : (!is_gray);
    const bool zero_border = is_gray;

    VisionConfig vcfg = make_vision_config(tr_ds, a, 56000, 10400);
    StackedVisionTM model;
    std::vector<StackedVisionTM::Workspace> ev2_ws(a.threads);
    double s1_ev_1x = -1.0, s1_ev_tta = -1.0;

    if (!a.load_path.empty()) {
        model.load_checkpoint(a.load_path);
        std::cout << "[StackedVision] loaded " << a.load_path
                  << " | clauses=" << model.total_clauses()
                  << " | size=" << std::fixed << std::setprecision(2)
                  << (model.total_compact_bytes() / 1048576.0) << " MB\n" << std::flush;
    } else {
        model.stage1.init(vcfg);

        const int ep1_cl = (a.epochs >= 0) ? a.epochs : 24;
        const int ep1_rf = (a.refine_epochs >= 0) ? a.refine_epochs : 10;
        const int tot_ep1 = ep1_cl + ep1_rf;
        const int batch_sz = (a.batch > 0) ? a.batch : std::max(16, a.threads * 4);
        std::vector<int> order = train_indices;
        FastRNG rng(a.seed + 1337ULL);
        auto t0 = std::chrono::steady_clock::now();

        if (!a.load_stage1.empty()) {
            model.stage1.load_checkpoint(a.load_stage1);
            std::cout << "[Stage 1] loaded " << a.load_stage1
                      << " | clauses=" << model.stage1.total_clauses()
                      << " | size=" << std::fixed << std::setprecision(2)
                      << (model.stage1.compact_inference_bytes() / 1048576.0) << " MB\n" << std::flush;
        } else {
            const int T_rf1 = vcfg.T_margin * 5;
            const int comb_T1 = vcfg.T_margin * std::max(1, a.comb_mult);
            std::cout << "[Stage 1] " << vcfg.H << "x" << vcfg.W << "x" << vcfg.C
                      << " classes=" << vcfg.num_classes << " | train=" << n_train << " val=" << val_pool.size()
                      << " | clauses=" << model.stage1.total_clauses() << " T=" << vcfg.T_margin
                      << " | epochs=" << ep1_cl << "+" << ep1_rf << "\n" << std::flush;

            std::vector<VisionTM::Workspace> tr1_ws(batch_sz), ev1_ws(a.threads);
            std::vector<Image> bimgs(batch_sz);
            std::vector<uint64_t> aseeds(batch_sz), bseeds(batch_sz), cseeds(batch_sz);

            for (int ep = 1; ep <= tot_ep1; ++ep) {
                const bool is_rf = (ep > ep1_cl);
                if (ep == ep1_cl + 1) {
                    if (a.refine_drop_den > 1) model.stage1.set_drop(1U, static_cast<uint32_t>(a.refine_drop_den));
                    else model.stage1.set_drop(0, 0);
                    model.stage1.reset_swa(true);
                }
                for (int i = n_train - 1; i > 0; --i)
                    std::swap(order[i], order[static_cast<int>(rng.bounded(static_cast<uint32_t>(i + 1)))]);

                int cur_sh = is_rf ? std::max(1, a.max_shift - 1) : a.max_shift;
                int cur_dg = is_rf ? (a.max_deg / 2) : a.max_deg;
                int cur_cut = is_rf ? std::max(0, vcfg.cutout_size - 2) : vcfg.cutout_size;
                int tr_ok = 0;
                const bool need_seed = (!is_rf) || (a.refine_drop_den > 1);

                for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
                    int bN = std::min(batch_sz, n_train - b0);
                    for (int b = 0; b < bN; ++b) {
                        aseeds[b] = rng.next_u64() | 1ULL;
                        bseeds[b] = need_seed ? (rng.next_u64() | 1ULL) : 0ULL;
                        cseeds[b] = cur_cut > 0 ? (rng.next_u64() | 1ULL) : 0ULL;
                    }
                    #pragma omp parallel for schedule(static) reduction(+:tr_ok)
                    for (int b = 0; b < bN; ++b) {
                        FastRNG ar(aseeds[b]);
                        bimgs[b] = augment_image(tr_ds.items[order[b0 + b]], ar, flip, cur_sh, cur_dg, jitter, zero_border);
                        if (model.stage1.forward(bimgs[b], tr1_ws[b], bseeds[b], false, cur_cut, cseeds[b]) == bimgs[b].label) ++tr_ok;
                    }
                    if (!is_rf) {
                        int cp = (a.comb_ep > 0 && ep >= a.comb_ep) ? a.comb_pct : 0;
                        model.stage1.backward_batch_and_update(bimgs.data(), tr1_ws.data(), bN, rng, cp > 0 ? comb_T1 : 0, cp);
                    } else {
                        model.stage1.backward_batch_tm_refine(bimgs.data(), tr1_ws.data(), bN, rng, T_rf1, a.w_max_refine);
                    }
                    if ((b0 + bN) % 10000 < batch_sz && (ep >= 2 || is_rf)) model.stage1.accumulate_swa();
                }
                if (is_rf) model.stage1.decay_weights(64);
                if (ep >= 2 || is_rf) model.stage1.accumulate_swa();

                if (model.stage1.joint_swa_count > 0) model.stage1.prepare_swa_weights();
                int ok = 0;
                #pragma omp parallel for reduction(+:ok) schedule(static)
                for (int i = 0; i < static_cast<int>(eval_pool.size()); ++i) {
                    int tid = omp_get_thread_num();
                    if (model.stage1.forward(eval_pool[i], ev1_ws[tid], 0ULL, model.stage1.joint_swa_count > 0, 0, 0ULL) == eval_pool[i].label) ++ok;
                }
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  Stage 1 | Epoch " << std::setw(2) << ep << "/" << tot_ep1
                          << (is_rf ? " [weights]" : " [clauses]")
                          << " | train=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train) << "%"
                          << " | eval=" << (100.0 * ok / eval_pool.size()) << "%"
                          << " | " << std::setprecision(1) << el << "s\n" << std::flush;
            }
            if (!a.save_stage1.empty()) {
                model.stage1.save_checkpoint(a.save_stage1);
                std::cout << "  Saved Stage 1 checkpoint: " << a.save_stage1 << "\n" << std::flush;
            }
        }

        model.stage1.prepare_swa_weights();
        std::vector<int> eval_s1_scores(eval_pool.size() * static_cast<size_t>(tr_ds.num_classes), 0);
        {
            std::vector<VisionTM::Workspace> ev1_ws(a.threads);
            int ok1 = 0, okt = 0;
            const int nc = tr_ds.num_classes;
            #pragma omp parallel for reduction(+:ok1,okt) schedule(static)
            for (int i = 0; i < static_cast<int>(eval_pool.size()); ++i) {
                int tid = omp_get_thread_num();
                if (model.stage1.forward(eval_pool[i], ev1_ws[tid], 0ULL, true, 0, 0ULL) == eval_pool[i].label) ++ok1;
                std::copy_n(ev1_ws[tid].scores.data(), nc, eval_s1_scores.data() + static_cast<size_t>(i) * nc);
                if (a.tta > 1 && model.stage1.forward_tta(eval_pool[i], ev1_ws[tid], true, a.tta, flip, zero_border) == eval_pool[i].label) ++okt;
            }
            s1_ev_1x = 100.0 * ok1 / eval_pool.size();
            s1_ev_tta = (a.tta > 1) ? (100.0 * okt / eval_pool.size()) : s1_ev_1x;
            std::cout << "[Stage 1 Eval] 1x=" << std::fixed << std::setprecision(2) << s1_ev_1x
                      << "% | tta(" << a.tta << "x)=" << s1_ev_tta << "%\n" << std::flush;
        }

        StackedVisionConfig sc;
        sc.num_classes = tr_ds.num_classes;
        sc.m_parts = a.parts;
        sc.use_cls_map = (a.use_cls_map != 0);
        sc.patch_filters = a.patch_filters;
        sc.stage1_drop_den = a.stage1_drop_den;
        sc.T_margin = a.stage2_T;
        sc.spec_den = static_cast<uint32_t>(std::max(2, a.S));
        sc.max_inc = (a.max_inc > 0) ? a.max_inc : 40;
        sc.cutout_size = a.stage2_cutout;
        sc.seed = a.seed;
        if (a.stage2_clauses > 0) {
            double r = static_cast<double>(a.stage2_clauses) / 14000.0;
            sc.k_mid   = std::max(sc.num_classes * 2, static_cast<int>(3500 * r));
            sc.k_d2    = std::max(sc.num_classes * 2, static_cast<int>(3000 * r));
            sc.k_k5    = std::max(sc.num_classes * 2, static_cast<int>(3000 * r));
            sc.k_wide  = std::max(sc.num_classes * 2, static_cast<int>(2000 * r));
            sc.k_wide2 = std::max(sc.num_classes * 2, static_cast<int>(1500 * r));
            sc.k_pyr   = std::max(sc.num_classes * 2, static_cast<int>(1000 * r));
        }

        model.freeze_stage1_and_init_stage2(sc, tr_ds.items, train_indices, eval_pool, a.run_probe != 0);

        const int T_rf2 = sc.T_margin * 5;
        const int T_jrf = (a.joint_T > 0) ? a.joint_T : (sc.T_margin * 10);
        const int comb_T2 = sc.T_margin * std::max(1, a.comb_mult);
        const int tot_ep2 = a.stage2_epochs + a.stage2_refine_epochs + a.joint_refine_epochs;

        std::cout << "[Stage 2] channels=" << model.C_stage2
                  << " | clauses=" << model.stage1.total_clauses() << "+" << model.total_stage2_clauses()
                  << "=" << model.total_clauses()
                  << " | size=" << std::fixed << std::setprecision(2) << (model.total_compact_bytes() / 1048576.0) << " MB"
                  << " | epochs=" << a.stage2_epochs << "+" << a.stage2_refine_epochs << "+" << a.joint_refine_epochs << "\n" << std::flush;

        std::vector<StackedVisionTM::Workspace> tr2_ws(batch_sz);
        std::vector<StackedVisionTM::ThreadScratch> tr2_tscr(a.threads);
        std::vector<Image> bimgs(batch_sz);
        std::vector<uint64_t> aseeds(batch_sz), bseeds(batch_sz), cseeds(batch_sz);

        auto eval_s2_quick = [&](const std::vector<Image>& pool, bool use_swa, bool inc_skip, double* s2_solo_out) -> double {
            if (pool.empty()) return -1.0;
            if (use_swa) model.prepare_stage2_swa();
            const int np = static_cast<int>(pool.size());
            const int nc = sc.num_classes;
            const bool use_cached_s1 = inc_skip && sc.use_stage1_skip && (&pool == &eval_pool);
            int ok_j = 0, ok_2 = 0;
            #pragma omp parallel for reduction(+:ok_j,ok_2) schedule(static)
            for (int i = 0; i < np; ++i) {
                int tid = omp_get_thread_num();
                int pred = model.forward(pool[i], ev2_ws[tid], 0ULL, use_swa, use_cached_s1 ? false : inc_skip);
                if (use_cached_s1) {
                    const int* s1r = eval_s1_scores.data() + static_cast<size_t>(i) * nc;
                    int best_y = 0, best_s = -2000000000;
                    for (int y = 0; y < nc; ++y) {
                        int sj = ev2_ws[tid].joint_scores[y]
                               + static_cast<int>((static_cast<int64_t>(s1r[y]) * sc.skip_num) / std::max(1, sc.skip_den));
                        if (y == 0 || sj > best_s) { best_s = sj; best_y = y; }
                    }
                    pred = best_y;
                }
                if (pred == pool[i].label) ++ok_j;
                if (s2_solo_out) {
                    int b2 = 0;
                    for (int y = 1; y < nc; ++y)
                        if (ev2_ws[tid].s2_scores[y] > ev2_ws[tid].s2_scores[b2]) b2 = y;
                    if (b2 == pool[i].label) ++ok_2;
                }
            }
            if (s2_solo_out) *s2_solo_out = 100.0 * ok_2 / np;
            return 100.0 * ok_j / np;
        };

        for (int ep = 1; ep <= tot_ep2; ++ep) {
            const bool is_cl = (ep <= a.stage2_epochs);
            const bool is_s2_rf = (!is_cl && ep <= a.stage2_epochs + a.stage2_refine_epochs);
            const bool is_joint = (ep > a.stage2_epochs + a.stage2_refine_epochs);

            if (ep == a.stage2_epochs + 1 || ep == a.stage2_epochs + a.stage2_refine_epochs + 1) {
                if (a.refine_drop_den > 1) model.set_stage2_drop(1U, static_cast<uint32_t>(a.refine_drop_den));
                else model.set_stage2_drop(0, 0);
                model.reset_stage2_swa(true);
            }

            for (int i = n_train - 1; i > 0; --i)
                std::swap(order[i], order[static_cast<int>(rng.bounded(static_cast<uint32_t>(i + 1)))]);

            int cur_sh = is_cl ? a.max_shift : std::max(1, a.max_shift - 1);
            int cur_dg = is_cl ? a.max_deg : (a.max_deg / 2);
            int cur_cut = is_cl ? sc.cutout_size : std::max(0, sc.cutout_size - 1);
            int tr_ok = 0;
            const bool need_seed = is_cl || (a.refine_drop_den > 1);

            for (int b0 = 0; b0 < n_train; b0 += batch_sz) {
                int bN = std::min(batch_sz, n_train - b0);
                for (int b = 0; b < bN; ++b) {
                    aseeds[b] = rng.next_u64() | 1ULL;
                    bseeds[b] = need_seed ? (rng.next_u64() | 1ULL) : 0ULL;
                    cseeds[b] = cur_cut > 0 ? (rng.next_u64() | 1ULL) : 0ULL;
                }
                #pragma omp parallel for schedule(static) reduction(+:tr_ok)
                for (int b = 0; b < bN; ++b) {
                    int tid = omp_get_thread_num();
                    FastRNG ar(aseeds[b]);
                    bimgs[b] = augment_image(tr_ds.items[order[b0 + b]], ar, flip, cur_sh, cur_dg, jitter, zero_border);
                    int pred = model.forward(bimgs[b], tr2_ws[b], bseeds[b], false, is_joint, cur_cut, cseeds[b], false, &tr2_tscr[tid]);
                    if (pred == bimgs[b].label) ++tr_ok;
                }
                if (is_cl) {
                    int cp = (a.comb_ep > 0 && ep >= a.comb_ep) ? a.comb_pct : 0;
                    model.backward_batch_clauses(bimgs.data(), tr2_ws.data(), bN, rng, cp > 0 ? comb_T2 : 0, cp);
                } else if (is_s2_rf) {
                    model.backward_batch_weights(bimgs.data(), tr2_ws.data(), bN, rng, T_rf2, a.w_max_refine, false);
                } else {
                    model.backward_batch_weights(bimgs.data(), tr2_ws.data(), bN, rng, T_jrf, a.w_max_refine, true);
                }
                if ((b0 + bN) % 10000 < batch_sz && (ep >= 2 || !is_cl)) model.accumulate_stage2_swa();
            }
            if (!is_cl) model.decay_stage2_weights(64);
            if (ep >= 2 || !is_cl) model.accumulate_stage2_swa();

            double s2_solo = 0.0;
            double acc_j = eval_s2_quick(eval_pool, model.joint_swa_count > 0, is_joint, &s2_solo);
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const char* ph = is_cl ? " [clauses]      " : (is_s2_rf ? " [weights]      " : " [joint-weights]");
            std::cout << "  Stage 2 | Epoch " << std::setw(2) << ep << "/" << tot_ep2 << ph
                      << " | train=" << std::fixed << std::setprecision(2) << (100.0 * tr_ok / n_train) << "%"
                      << " | stage2=" << s2_solo << "%"
                      << " | total=" << acc_j << "%"
                      << " | " << std::setprecision(1) << el << "s\n" << std::flush;
        }
    }

    auto eval_both = [&](const std::vector<Image>& pool, bool use_swa, int views,
                         double& raw_out, double& cen_out, double* s2_out = nullptr, double* top5_out = nullptr) {
        raw_out = -1.0; cen_out = -1.0;
        if (pool.empty()) return;
        if (use_swa) model.prepare_stage2_swa();
        const int np = static_cast<int>(pool.size());
        const int nc = model.cfg.num_classes;
        int ok_r = 0, ok_c = 0, ok_2 = 0, ok_5 = 0;
        #pragma omp parallel for reduction(+:ok_r,ok_c,ok_2,ok_5) schedule(static)
        for (int i = 0; i < np; ++i) {
            int tid = omp_get_thread_num();
            std::vector<int32_t> sj, s2;
            int sum_w = 1;
            int pred_r = model.forward_tta(pool[i], ev2_ws[tid], use_swa, true, views, flip, zero_border,
                                           false, &sj, s2_out ? &s2 : nullptr, nullptr, &sum_w);
            const int lbl = pool[i].label;
            if (pred_r == lbl) ++ok_r;
            if (s2_out) {
                int b2 = 0;
                for (int y = 1; y < nc; ++y) if (s2[y] > s2[b2]) b2 = y;
                if (b2 == lbl) ++ok_2;
            }
            int best_c = 0;
            std::vector<int32_t> sc_c(nc);
            for (int y = 0; y < nc; ++y) {
                int32_t cv = model.has_train_centring
                           ? static_cast<int32_t>(static_cast<int64_t>(sj[y]) - static_cast<int64_t>(sum_w) * model.train_mean_offset[y])
                           : sj[y];
                sc_c[y] = cv;
                if (cv > sc_c[best_c]) best_c = y;
            }
            if (best_c == lbl) ++ok_c;
            if (top5_out && nc >= 20) {
                int better = 0;
                for (int y = 0; y < nc; ++y) if (y != lbl && (sc_c[y] > sc_c[lbl] || (sc_c[y] == sc_c[lbl] && y < lbl))) ++better;
                if (better < 5) ++ok_5;
            }
        }
        raw_out = 100.0 * ok_r / np;
        cen_out = 100.0 * ok_c / np;
        if (s2_out) *s2_out = 100.0 * ok_2 / np;
        if (top5_out) *top5_out = 100.0 * ok_5 / np;
    };

    const bool swa_fin = (model.joint_swa_count > 0);
    if (a.load_path.empty()) {
        model.compute_train_centring(tr_ds.items, train_indices, swa_fin, true, 5000);
    }
    if (!a.save_path.empty()) {
        model.save_checkpoint(a.save_path);
        std::cout << "  Saved StackedVisionTM checkpoint: " << a.save_path << "\n" << std::flush;
    }

    const int nc_fin = model.cfg.num_classes;
    double s2_1x = 0.0, s2_tta = 0.0;
    double ev_1x_raw = -1.0, ev_1x_cen = -1.0, ev_tta_raw = -1.0, ev_tta_cen = -1.0, ev_top5 = -1.0;
    eval_both(eval_pool, swa_fin, 1, ev_1x_raw, ev_1x_cen, &s2_1x);
    if (a.tta > 1) eval_both(eval_pool, swa_fin, a.tta, ev_tta_raw, ev_tta_cen, &s2_tta, nc_fin >= 20 ? &ev_top5 : nullptr);
    else { ev_tta_raw = ev_1x_raw; ev_tta_cen = ev_1x_cen; s2_tta = s2_1x; }

    double te_1x_raw = -1.0, te_1x_cen = -1.0, te_tta_raw = -1.0, te_tta_cen = -1.0, te_top5 = -1.0;
    eval_both(te_ds.items, swa_fin, 1, te_1x_raw, te_1x_cen);
    if (a.tta > 1) eval_both(te_ds.items, swa_fin, a.tta, te_tta_raw, te_tta_cen, nullptr, nc_fin >= 20 ? &te_top5 : nullptr);
    else { te_tta_raw = te_1x_raw; te_tta_cen = te_1x_cen; }

    std::cout << "\n[Result] stage1=" << std::fixed << std::setprecision(2) << s1_ev_1x << "%/" << s1_ev_tta
              << "% | stage2=" << s2_1x << "%/" << s2_tta
              << "% | val_raw=" << ev_1x_raw << "%/" << ev_tta_raw
              << "% | val_centred=" << ev_1x_cen << "%/" << ev_tta_cen
              << "% | test_raw=" << te_1x_raw << "%/" << te_tta_raw
              << "% | test_centred=" << te_1x_cen << "%/" << te_tta_cen << "%";
    if (nc_fin >= 20) std::cout << " | top5=" << ev_top5 << "%/" << te_top5 << "%";
    std::cout << " | clauses=" << model.total_clauses()
              << " | size=" << (model.total_compact_bytes() / 1048576.0) << " MB\n";
    return 0;
}

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);
    omp_set_num_threads(std::max(1, a.threads));
    if (a.train_path.empty() || a.test_path.empty()) {
        std::cerr << "Usage: ttm --task <stacked_vision|vision|text> --train <path> --test <path> [options]\n";
        return 1;
    }
    if (a.task == "text") return run_text(a);
    if (a.task == "vision") return run_vision(a);
    if (a.task == "stacked_vision") return run_stacked_vision(a);
    std::cerr << "Unknown task: " << a.task << "\n";
    return 1;
}
