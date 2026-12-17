#pragma once
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include "cifar10.hpp"
#include "conv_head_tm_layer.hpp"
#include "conv_tm_layer.hpp"
#include "head_tm_layer.hpp"
#include "rng.hpp"
#include "ternary_tensor.hpp"
#include "vision_ternary.hpp"

namespace dttm {

enum class FeedbackMode {
    HYBRID,           // Near-Miss Discrete Clause Target-Prop + Annealed DTFA
    LOGICAL_BACKPROP, // Pure Near-Miss Discrete Clause Target-Prop
    DTFA_ONLY,        // Pure Direct Ternary Feedback Alignment
    FROZEN_CONV       // Sanity baseline: only train top Heads
};

struct BlockConfig {
    int C_out = 48;            // New ternary channels learned by this Conv-TM block
    int K_patch = 3;
    int stride = 1;
    int K_clauses = 288;       // Clauses dedicated to this block (clauses_per_ch = K_clauses / C_out)
    bool residual = false;     // Partial ternary skip-add (clip(in + delta))
    bool dense_concat = false; // Non-destructive DenseNet-style ternary concat ([skip, conv_out])
    bool pool_2x2 = true;
    int T_margin = 4;
    int act_thresh = 0;
    int max_inc = 12;
    uint32_t spec_num = 7;
    uint32_t spec_den = 8;
    int abs_num = 1;
    int abs_den = 4;
};

struct DTTMConfig {
    int num_classes = 10;
    VisionMode vision_mode = VisionMode::FULL_96;
    int l0_channels = 96;        // 96 (full96), 32 (hog/edge), or 48 (color) pure-integer ternary channels
    int grade_cap = 4;           // Graded Kleene Clipped-ReLU strength cap per patch (1..4)
    int quad_cap = 6;            // Per-quadrant/strip pooled strength cap
    int global_cap = 8;          // Global pooled strength cap
    int cutout_size = 6;         // Native Kleene-0 Cutout box size during training (0=off)
    uint32_t drop_num = 1;       // Native Drop-Clause numerator (1/4 = 25% dropped per train image)
    uint32_t drop_den = 4;       // Native Drop-Clause denominator (0 or 1 = off)
    int neg_hard_pct = 70;       // % of negative updates targeting hardest_wrong (70 normal, 90 specialist)
    int focus_margin = 0;        // Hard-margin focus threshold (0=off; >0 skips easy images with 75% prob)
    std::vector<BlockConfig> blocks;
    bool use_hires_head = true;  // HiRes32Head (5x5 s2 directly on 32x32 L0 -> preserves cat ears/snouts!)
    bool use_conv_head = true;
    bool use_dual_head = true;   // CoarseConvHead (8x8) + Spatial Pyramid GlobalHead (4x4+2x2+1x1)
    bool use_fine_head = true;   // FineConvHead (3x3 s2 on Stage 1 16x16 map -> catches tiny parts!)
    bool use_wide_head = true;   // WideConvHead (5x5 s1 on Stage 3 8x8 map -> whole-object geometry!)
    int hires_patch = 5;
    int hires_stride = 2;
    int head_patch = 3;
    int head_stride = 1;
    int hires_head_clauses = 6000;
    int fine_head_clauses = 8000;
    int head_clauses = 8000;
    int wide_head_clauses = 6000;
    int flat_head_clauses = 5000;
    int head_T_margin = 2600;
    int head_max_inc = 44;
    uint32_t head_spec_num = 127;
    uint32_t head_spec_den = 128; // High S=128 enabled by Deterministic Type Ia (Artem Hnilov!)
    int head_abs_num = 1;
    int head_abs_den = 2; // Crisp 1/2 Kleene threshold for ConvHeads
    int flat_abs_num = 1;
    int flat_abs_den = 3; // 1/3 Kleene threshold for Spatial Pyramid GlobalHead
    int dtfa_scale = 2;
    FeedbackMode fb_mode = FeedbackMode::HYBRID;
    uint64_t seed = 42;
};

struct LayerStats {
    long long pos = 0;
    long long zero = 0;
    long long neg = 0;
    long long fires = 0;
    long long evals = 0;
};

// Native Kleene-0 Cutout: sets a random (box x box) spatial patch of Layer 0 to 0 (UNKNOWN/ABSTAIN)!
inline void apply_kleene_cutout(TernaryMap& layer0, FastRNG& rng, int box_size) {
    if (box_size <= 0 || box_size >= layer0.H) return;
    int y0 = static_cast<int>(rng.bounded(layer0.H - box_size + 1));
    int x0 = static_cast<int>(rng.bounded(layer0.W - box_size + 1));
    for (int y = y0; y < y0 + box_size; ++y) {
        for (int x = x0; x < x0 + box_size; ++x) {
            int8_t* p = layer0.pixel_ptr(y, x);
            std::fill(p, p + layer0.C, int8_t{0});
        }
    }
}

// Builds a Ternary Spatial Pyramid (4x4 + 2x2 + 1x1 = 21 * C ternary features) from an 8x8xC map!
inline void build_ternary_spatial_pyramid(const TernaryMap& in_8x8,
                                          TernaryMap& p4, TernaryMap& p2, TernaryMap& p1,
                                          TernaryMap& pyr_flat) {
    ternary_pool_2x2(in_8x8, p4, 1); // 4x4xC
    ternary_pool_2x2(p4, p2, 1);     // 2x2xC
    ternary_pool_2x2(p2, p1, 1);     // 1x1xC
    const int C = in_8x8.C;
    const int tot = static_cast<int>(p4.data.size() + p2.data.size() + p1.data.size());
    pyr_flat.resize(1, 1, tot);
    int off = 0;
    std::copy(p4.data.begin(), p4.data.end(), pyr_flat.data.begin() + off);
    off += static_cast<int>(p4.data.size());
    std::copy(p2.data.begin(), p2.data.end(), pyr_flat.data.begin() + off);
    off += static_cast<int>(p2.data.size());
    std::copy(p1.data.begin(), p1.data.end(), pyr_flat.data.begin() + off);
    (void)C;
}

struct DeepTernaryTM {
    DTTMConfig cfg;
    std::vector<ConvTMLayer> conv_layers;
    std::vector<int> block_in_C;
    std::vector<int> block_out_C;
    std::vector<int> block_out_H;
    std::vector<int> block_out_W;

    ConvHeadTMLayer hires_head;  // Attached directly to Layer 0 (32x32, 5x5 s2 -> 14x14 ZERO-BLUR parts!)
    ConvHeadTMLayer fine_head;   // Attached to Stage 1 (16x16, 3x3 s2)
    ConvHeadTMLayer conv_head;   // Attached to final Conv stage (8x8, 3x3 s1)
    ConvHeadTMLayer wide_head;   // Attached to final Conv stage (8x8, 5x5 s1 -> 16 wide object patches!)
    HeadTMLayer flat_head;       // Attached to Spatial Pyramid (4x4 + 2x2 + 1x1) of final stage

    int head_in_H = 0;
    int head_in_W = 0;
    int head_in_C = 0;
    bool has_hires_head = false;
    bool has_fine_head = false;
    bool has_wide_head = false;
    bool use_pyramid_flat = false;

    // Pure-integer joint ensemble bias balancer across all heads
    std::vector<int32_t> joint_bias;
    std::vector<int64_t> joint_bias_acc;
    int joint_swa_count = 0;

    void init(const DTTMConfig& config) {
        cfg = config;
        FastRNG rng(cfg.seed);

        const size_t L = cfg.blocks.size();
        conv_layers.resize(L);
        block_in_C.resize(L);
        block_out_C.resize(L);
        block_out_H.resize(L);
        block_out_W.resize(L);

        int cur_H = 32;
        int cur_W = 32;
        int cur_C = l0_channels_for_mode(cfg.vision_mode, cfg.l0_channels);
        cfg.l0_channels = cur_C;
        const int l0_C = cur_C;

        for (size_t i = 0; i < L; ++i) {
            const auto& bc = cfg.blocks[i];
            block_in_C[i] = cur_C;
            conv_layers[i].init(
                cur_C, bc.C_out, bc.K_patch, bc.stride, bc.K_clauses,
                cfg.num_classes, rng,
                bc.T_margin, bc.act_thresh, 16,
                bc.spec_num, bc.spec_den,
                bc.max_inc, bc.abs_num, bc.abs_den, 2
            );
            cur_H = (cur_H + bc.stride - 1) / bc.stride;
            cur_W = (cur_W + bc.stride - 1) / bc.stride;
            cur_C = bc.dense_concat ? (cur_C + bc.C_out) : bc.C_out;
            if (bc.pool_2x2) {
                cur_H /= 2;
                cur_W /= 2;
            }
            block_out_C[i] = cur_C;
            block_out_H[i] = cur_H;
            block_out_W[i] = cur_W;
        }

        if (cfg.blocks.empty()) {
            cur_H = 8;
            cur_W = 8;
        }
        head_in_H = cur_H;
        head_in_W = cur_W;
        head_in_C = cur_C;

        has_hires_head = cfg.use_hires_head && (cfg.hires_head_clauses > 0);
        if (has_hires_head) {
            hires_head.init(
                cfg.num_classes, cfg.hires_head_clauses,
                32, 32, l0_C,
                cfg.hires_patch, cfg.hires_stride, rng,
                cfg.head_T_margin, 128,
                cfg.head_spec_num, cfg.head_spec_den,
                cfg.head_max_inc, /*abs_num=*/3, /*abs_den=*/5,
                true, cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct
            );
        }

        has_fine_head = cfg.use_fine_head && (L >= 2) && (block_out_H[0] == 16) && (block_out_W[0] == 16);
        if (has_fine_head) {
            fine_head.init(
                cfg.num_classes, cfg.fine_head_clauses,
                block_out_H[0], block_out_W[0], block_out_C[0],
                /*k_patch=*/3, /*stride=*/2, rng,
                cfg.head_T_margin, 128,
                cfg.head_spec_num, cfg.head_spec_den,
                cfg.head_max_inc, cfg.head_abs_num, cfg.head_abs_den,
                true, cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct
            );
        }

        if (cfg.use_conv_head || cfg.use_dual_head) {
            conv_head.init(
                cfg.num_classes, cfg.head_clauses,
                head_in_H, head_in_W, head_in_C,
                cfg.head_patch, cfg.head_stride, rng,
                cfg.head_T_margin, 128,
                cfg.head_spec_num, cfg.head_spec_den,
                cfg.head_max_inc, cfg.head_abs_num, cfg.head_abs_den,
                true, cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct
            );
        }

        has_wide_head = cfg.use_wide_head && (cfg.wide_head_clauses > 0) && (head_in_H >= 5) && (head_in_W >= 5);
        if (has_wide_head) {
            int wide_max_inc = std::min(48, cfg.head_max_inc + 4);
            bool stricter = (cfg.head_abs_num * 5 > 2 * cfg.head_abs_den);
            int w_abs_num = stricter ? cfg.head_abs_num : 2;
            int w_abs_den = stricter ? cfg.head_abs_den : 5;
            wide_head.init(
                cfg.num_classes, cfg.wide_head_clauses,
                head_in_H, head_in_W, head_in_C,
                /*k_patch=*/5, /*stride=*/1, rng,
                cfg.head_T_margin, 128,
                cfg.head_spec_num, cfg.head_spec_den,
                wide_max_inc, w_abs_num, w_abs_den,
                true, cfg.grade_cap, cfg.quad_cap, cfg.global_cap,
                cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct
            );
        }

        if (!cfg.use_conv_head || cfg.use_dual_head) {
            use_pyramid_flat = cfg.use_dual_head && (head_in_H == 8) && (head_in_W == 8);
            int head_dim = 0;
            if (use_pyramid_flat) {
                head_dim = 21 * head_in_C;
            } else {
                int fH = cfg.use_dual_head ? (head_in_H / 2) : head_in_H;
                int fW = cfg.use_dual_head ? (head_in_W / 2) : head_in_W;
                head_dim = fH * fW * head_in_C;
            }
            int f_clauses = cfg.use_dual_head ? cfg.flat_head_clauses : cfg.head_clauses;
            flat_head.init(
                cfg.num_classes, f_clauses, head_dim, rng,
                cfg.head_T_margin, 128,
                cfg.head_spec_num, cfg.head_spec_den,
                cfg.head_max_inc + 12, cfg.flat_abs_num, cfg.flat_abs_den,
                true, cfg.grade_cap,
                cfg.drop_num, cfg.drop_den, cfg.neg_hard_pct
            );
        }

        joint_bias.assign(cfg.num_classes, 0);
        joint_bias_acc.assign(cfg.num_classes, 0);
        joint_swa_count = 0;
    }

    void accumulate_swa() {
        if (has_hires_head) hires_head.accumulate_swa();
        if (has_fine_head) fine_head.accumulate_swa();
        if (cfg.use_conv_head || cfg.use_dual_head) conv_head.accumulate_swa();
        if (has_wide_head) wide_head.accumulate_swa();
        if (!cfg.use_conv_head || cfg.use_dual_head) flat_head.accumulate_swa();
        for (int y = 0; y < cfg.num_classes; ++y) joint_bias_acc[y] += joint_bias[y];
        ++joint_swa_count;
    }

    void reset_swa() {
        auto rst = [](auto& h) {
            std::fill(h.W_acc.begin(), h.W_acc.end(), 0);
            std::fill(h.bias_acc.begin(), h.bias_acc.end(), 0);
            h.swa_count = 0;
        };
        if (has_hires_head) rst(hires_head);
        if (has_fine_head) rst(fine_head);
        if (cfg.use_conv_head || cfg.use_dual_head) rst(conv_head);
        if (has_wide_head) rst(wide_head);
        if (!cfg.use_conv_head || cfg.use_dual_head) rst(flat_head);
        std::fill(joint_bias_acc.begin(), joint_bias_acc.end(), 0);
        joint_swa_count = 0;
    }

    void save_checkpoint(const std::string& path) const {
        std::ofstream os(path, std::ios::binary);
        if (!os) throw std::runtime_error("Cannot open checkpoint for writing: " + path);
        auto save_head = [&](const auto& h) {
            h.bank.save_bin(os);
            os.write(reinterpret_cast<const char*>(h.W.data()), h.W.size() * sizeof(int16_t));
            os.write(reinterpret_cast<const char*>(h.bias.data()), h.bias.size() * sizeof(int32_t));
            os.write(reinterpret_cast<const char*>(h.W_acc.data()), h.W_acc.size() * sizeof(int32_t));
            os.write(reinterpret_cast<const char*>(h.bias_acc.data()), h.bias_acc.size() * sizeof(int64_t));
            os.write(reinterpret_cast<const char*>(&h.swa_count), sizeof(int));
        };
        for (const auto& cl : conv_layers) {
            cl.bank.save_bin(os);
            os.write(reinterpret_cast<const char*>(cl.B_dtfa.data()), cl.B_dtfa.size() * sizeof(int8_t));
            os.write(reinterpret_cast<const char*>(cl.W_probe.data()), cl.W_probe.size() * sizeof(int16_t));
        }
        if (has_hires_head) save_head(hires_head);
        if (has_fine_head) save_head(fine_head);
        if (cfg.use_conv_head || cfg.use_dual_head) save_head(conv_head);
        if (has_wide_head) save_head(wide_head);
        if (!cfg.use_conv_head || cfg.use_dual_head) save_head(flat_head);
        os.write(reinterpret_cast<const char*>(joint_bias.data()), joint_bias.size() * sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(joint_bias_acc.data()), joint_bias_acc.size() * sizeof(int64_t));
        os.write(reinterpret_cast<const char*>(&joint_swa_count), sizeof(int));
    }

    void load_checkpoint(const std::string& path) {
        std::ifstream is(path, std::ios::binary);
        if (!is) throw std::runtime_error("Cannot open checkpoint for reading: " + path);
        auto load_head = [&](auto& h) {
            h.bank.load_bin(is);
            is.read(reinterpret_cast<char*>(h.W.data()), h.W.size() * sizeof(int16_t));
            is.read(reinterpret_cast<char*>(h.bias.data()), h.bias.size() * sizeof(int32_t));
            is.read(reinterpret_cast<char*>(h.W_acc.data()), h.W_acc.size() * sizeof(int32_t));
            is.read(reinterpret_cast<char*>(h.bias_acc.data()), h.bias_acc.size() * sizeof(int64_t));
            is.read(reinterpret_cast<char*>(&h.swa_count), sizeof(int));
        };
        for (auto& cl : conv_layers) {
            cl.bank.load_bin(is);
            is.read(reinterpret_cast<char*>(cl.B_dtfa.data()), cl.B_dtfa.size() * sizeof(int8_t));
            is.read(reinterpret_cast<char*>(cl.W_probe.data()), cl.W_probe.size() * sizeof(int16_t));
        }
        if (has_hires_head) load_head(hires_head);
        if (has_fine_head) load_head(fine_head);
        if (cfg.use_conv_head || cfg.use_dual_head) load_head(conv_head);
        if (has_wide_head) load_head(wide_head);
        if (!cfg.use_conv_head || cfg.use_dual_head) load_head(flat_head);
        is.read(reinterpret_cast<char*>(joint_bias.data()), joint_bias.size() * sizeof(int32_t));
        is.read(reinterpret_cast<char*>(joint_bias_acc.data()), joint_bias_acc.size() * sizeof(int64_t));
        is.read(reinterpret_cast<char*>(&joint_swa_count), sizeof(int));
    }

    struct ForwardWorkspace {
        TernaryMap layer0;
        TernaryMap l0_p1;
        TernaryMap l0_p2;
        std::vector<ConvTMLayer::ForwardCache> conv_caches;
        std::vector<TernaryMap> skip_pooled_maps;
        std::vector<TernaryMap> post_skip_maps;
        std::vector<TernaryMap> post_pool_maps;
        TernaryMap pyr_p4, pyr_p2, pyr_p1, dual_flat_in;
        ConvHeadTMLayer::ForwardCache hires_head_cache;
        ConvHeadTMLayer::ForwardCache fine_head_cache;
        ConvHeadTMLayer::ForwardCache conv_head_cache;
        ConvHeadTMLayer::ForwardCache wide_head_cache;
        HeadTMLayer::ForwardCache flat_head_cache;
        const TernaryMap* stage0_out = nullptr;
        const TernaryMap* head_input = nullptr;
    };

    inline int combined_score(const ForwardWorkspace& ws, int y, bool use_swa = false) const {
        int s = (use_swa && joint_swa_count > 0)
              ? static_cast<int>(joint_bias_acc[y] / joint_swa_count)
              : joint_bias[y];
        if (has_hires_head) s += ws.hires_head_cache.class_scores[y];
        if (has_fine_head) s += ws.fine_head_cache.class_scores[y];
        if (has_wide_head) s += ws.wide_head_cache.class_scores[y];
        if (cfg.use_dual_head) {
            s += ws.conv_head_cache.class_scores[y] + ws.flat_head_cache.class_scores[y];
        } else if (cfg.use_conv_head) {
            s += ws.conv_head_cache.class_scores[y];
        } else {
            s += ws.flat_head_cache.class_scores[y];
        }
        return s;
    }

    int forward(const Image32& img, ForwardWorkspace& ws, uint64_t sample_seed = 0,
                bool use_swa = false, int cutout_box = 0, uint64_t cutout_seed = 0) const {
        const size_t L = conv_layers.size();
        if (ws.conv_caches.size() != L) {
            ws.conv_caches.resize(L);
            ws.skip_pooled_maps.resize(L);
            ws.post_skip_maps.resize(L);
            ws.post_pool_maps.resize(L);
        }

        // Layer 0: Native Ternary Vision Front-End (full96 / hog32 / edge32 / color48) + optional Kleene-0 Cutout!
        encode_vision_ternary(img, ws.layer0, cfg.l0_channels, cfg.vision_mode);
        if (cutout_box > 0 && cutout_seed != 0) {
            FastRNG crng(cutout_seed);
            if (crng.next_u32() & 1U) { // Apply Kleene-0 Cutout on 50% of training images
                apply_kleene_cutout(ws.layer0, crng, cutout_box);
            }
        }

        const bool is_train = (sample_seed != 0);

        // Direct High-Res 32x32 Head (ZERO pooling blur -> preserves cat ears, snouts, beaks!)
        if (has_hires_head) {
            hires_head.forward(ws.layer0, ws.hires_head_cache,
                               is_train ? (sample_seed ^ 0x1F1F1F1FULL) : 0ULL, use_swa);
        }

        const TernaryMap* cur = &ws.layer0;
        if (L == 0) {
            ternary_pool_2x2(ws.layer0, ws.l0_p1, 1);
            ternary_pool_2x2(ws.l0_p1, ws.l0_p2, 1);
            cur = &ws.l0_p2;
        }
        ws.stage0_out = nullptr;

        for (size_t i = 0; i < L; ++i) {
            conv_layers[i].forward(*cur, ws.conv_caches[i]);

            const TernaryMap* after_conv = &ws.conv_caches[i].out_map;
            const auto& bc = cfg.blocks[i];

            if (bc.dense_concat || bc.residual) {
                const TernaryMap* skip_src = cur;
                if (bc.stride == 2 && cur->H == after_conv->H * 2 && cur->W == after_conv->W * 2) {
                    ternary_pool_2x2(*cur, ws.skip_pooled_maps[i], 1);
                    skip_src = &ws.skip_pooled_maps[i];
                }
                if (skip_src->H == after_conv->H && skip_src->W == after_conv->W) {
                    if (bc.dense_concat) {
                        ternary_concat(*skip_src, *after_conv, ws.post_skip_maps[i]);
                        after_conv = &ws.post_skip_maps[i];
                    } else if (bc.residual && skip_src->C <= after_conv->C) {
                        ternary_residual_add(*skip_src, *after_conv, ws.post_skip_maps[i]);
                        after_conv = &ws.post_skip_maps[i];
                    }
                }
            }

            if (bc.pool_2x2) {
                ternary_pool_2x2(*after_conv, ws.post_pool_maps[i], 1);
                cur = &ws.post_pool_maps[i];
            } else {
                cur = after_conv;
            }
            if (i == 0) ws.stage0_out = cur;
        }

        ws.head_input = cur;

        if (has_fine_head) {
            fine_head.forward(*ws.stage0_out, ws.fine_head_cache,
                              is_train ? (sample_seed ^ 0xA5A5A5A5ULL) : 0ULL, use_swa);
        }

        if (has_wide_head) {
            wide_head.forward(*cur, ws.wide_head_cache,
                              is_train ? (sample_seed ^ 0x5A5A5A5AULL) : 0ULL, use_swa);
        }

        if (cfg.use_dual_head) {
            conv_head.forward(*cur, ws.conv_head_cache, sample_seed, use_swa);
            if (use_pyramid_flat) {
                build_ternary_spatial_pyramid(*cur, ws.pyr_p4, ws.pyr_p2, ws.pyr_p1, ws.dual_flat_in);
            } else {
                ternary_pool_2x2(*cur, ws.dual_flat_in, 1);
            }
            flat_head.forward(ws.dual_flat_in, ws.flat_head_cache, use_swa,
                              is_train ? (sample_seed ^ 0x3C3C3C3CULL) : 0ULL);
        } else if (cfg.use_conv_head) {
            conv_head.forward(*cur, ws.conv_head_cache, sample_seed, use_swa);
        } else {
            flat_head.forward(*cur, ws.flat_head_cache, use_swa,
                              is_train ? (sample_seed ^ 0x3C3C3C3CULL) : 0ULL);
        }

        int best_y = 0;
        int best_s = combined_score(ws, 0, use_swa);
        for (int y = 1; y < cfg.num_classes; ++y) {
            int s = combined_score(ws, y, use_swa);
            if (s > best_s) {
                best_s = s;
                best_y = y;
            }
        }
        return best_y;
    }

    // Pure-integer multi-view & multi-scale test-time ensemble (1, 2, 4, 6, 10, 14, or -4 zoom-only views!)
    int forward_tta(const Image32& img, ForwardWorkspace& ws, ForwardWorkspace& ws_aux,
                    bool use_swa = false, int tta_views = 2,
                    int* fine_pred_out = nullptr, int* coarse_pred_out = nullptr,
                    int* wide_pred_out = nullptr, int* flat_pred_out = nullptr,
                    std::array<int, 10>* scores_out = nullptr,
                    int* hires_pred_out = nullptr) const {
        std::array<int, 10> total_scores{};
        std::array<int, 10> hires_scores{}, fine_scores{}, coarse_scores{}, wide_scores{}, flat_scores{};

        auto add_view = [&](const Image32& vimg, int weight) {
            forward(vimg, ws_aux, 0, use_swa);
            for (int y = 0; y < cfg.num_classes; ++y) {
                total_scores[y] += weight * combined_score(ws_aux, y, use_swa);
                if (has_hires_head) hires_scores[y] += weight * ws_aux.hires_head_cache.class_scores[y];
                if (has_fine_head) fine_scores[y] += weight * ws_aux.fine_head_cache.class_scores[y];
                if (cfg.use_conv_head || cfg.use_dual_head) coarse_scores[y] += weight * ws_aux.conv_head_cache.class_scores[y];
                if (has_wide_head) wide_scores[y] += weight * ws_aux.wide_head_cache.class_scores[y];
                if (!cfg.use_conv_head || cfg.use_dual_head) flat_scores[y] += weight * ws_aux.flat_head_cache.class_scores[y];
            }
        };

        if (tta_views == -4) {
            // Zoom-only 4-view chunk (combines bit-exactly with tta=10 -> exact 14x TTA!)
            Image32 flipped = flip_horizontal(img);
            forward(zoom_image(img, 2, 0, 0), ws, 0, use_swa);
            for (int y = 0; y < cfg.num_classes; ++y) {
                total_scores[y] = combined_score(ws, y, use_swa);
                if (has_hires_head) hires_scores[y] = ws.hires_head_cache.class_scores[y];
                if (has_fine_head) fine_scores[y] = ws.fine_head_cache.class_scores[y];
                if (cfg.use_conv_head || cfg.use_dual_head) coarse_scores[y] = ws.conv_head_cache.class_scores[y];
                if (has_wide_head) wide_scores[y] = ws.wide_head_cache.class_scores[y];
                if (!cfg.use_conv_head || cfg.use_dual_head) flat_scores[y] = ws.flat_head_cache.class_scores[y];
            }
            add_view(zoom_image(flipped, 2, 0, 0), 1);
            add_view(zoom_image(img, 2, -1, 0), 1);
            add_view(zoom_image(img, 2, +1, 0), 1);
        } else {
            forward(img, ws, 0, use_swa);
            const int base_w = (tta_views >= 6) ? 2 : 1;
            for (int y = 0; y < cfg.num_classes; ++y) {
                total_scores[y] = base_w * combined_score(ws, y, use_swa);
                if (has_hires_head) hires_scores[y] = base_w * ws.hires_head_cache.class_scores[y];
                if (has_fine_head) fine_scores[y] = base_w * ws.fine_head_cache.class_scores[y];
                if (cfg.use_conv_head || cfg.use_dual_head) coarse_scores[y] = base_w * ws.conv_head_cache.class_scores[y];
                if (has_wide_head) wide_scores[y] = base_w * ws.wide_head_cache.class_scores[y];
                if (!cfg.use_conv_head || cfg.use_dual_head) flat_scores[y] = base_w * ws.flat_head_cache.class_scores[y];
            }

            Image32 flipped;
            if (tta_views >= 2) {
                flipped = flip_horizontal(img);
                add_view(flipped, base_w);
            }
            if (tta_views >= 4) {
                add_view(shift_image(img, -2, 0), 1);
                add_view(shift_image(img, +2, 0), 1);
            }
            if (tta_views >= 6) {
                add_view(shift_image(img, 0, -2), 1);
                add_view(shift_image(img, 0, +2), 1);
            }
            if (tta_views >= 10) {
                add_view(shift_image(flipped, -2, 0), 1);
                add_view(shift_image(flipped, +2, 0), 1);
                add_view(shift_image(flipped, 0, -2), 1);
                add_view(shift_image(flipped, 0, +2), 1);
            }
            if (tta_views >= 14) {
                // 4 pure-integer fixed-point bilinear zoom views (cat/dog multi-scale invariance!)
                add_view(zoom_image(img, 2, 0, 0), 1);
                add_view(zoom_image(flipped, 2, 0, 0), 1);
                add_view(zoom_image(img, 2, -1, 0), 1);
                add_view(zoom_image(img, 2, +1, 0), 1);
            }
        }

        auto argmax10 = [&](const std::array<int, 10>& sc) {
            int b = 0;
            for (int y = 1; y < cfg.num_classes; ++y) if (sc[y] > sc[b]) b = y;
            return b;
        };
        if (hires_pred_out) *hires_pred_out = argmax10(hires_scores);
        if (fine_pred_out) *fine_pred_out = argmax10(fine_scores);
        if (coarse_pred_out) *coarse_pred_out = argmax10(coarse_scores);
        if (wide_pred_out) *wide_pred_out = argmax10(wide_scores);
        if (flat_pred_out) *flat_pred_out = argmax10(flat_scores);
        if (scores_out) *scores_out = total_scores;
        return argmax10(total_scores);
    }

    // Pure-integer Zero-Sum Joint-Ensemble Crammer-Singer Margin Refinement over all learned ternary clauses
    void backward_joint_refine(int true_label, const ForwardWorkspace& ws, FastRNG& rng,
                               int jt_margin, uint32_t p_num, uint32_t p_den, int w_max_lim) {
        int jt_true = combined_score(ws, true_label, false);
        int hardest_wrong = (true_label + 1) % cfg.num_classes;
        int hardest_s = -1000000000;
        for (int y = 0; y < cfg.num_classes; ++y) {
            if (y == true_label) continue;
            int s = combined_score(ws, y, false);
            if (s > hardest_s) {
                hardest_s = s;
                hardest_wrong = y;
            }
        }

        if (hardest_s < jt_true - jt_margin) return;

        uint32_t eff_den = (hardest_s >= jt_true) ? p_den : (p_den * 2);

        int bstep = (hardest_s >= jt_true) ? 2 : 1;
        int blim = std::max(cfg.head_T_margin * 4, jt_margin * 2);
        joint_bias[true_label] = std::clamp(joint_bias[true_label] + bstep, -blim, blim);
        joint_bias[hardest_wrong] = std::clamp(joint_bias[hardest_wrong] - bstep, -blim, blim);

        if (has_hires_head) {
            hires_head.update_joint_weights(true_label, hardest_wrong,
                                            ws.hires_head_cache, p_num, eff_den, w_max_lim, rng);
        }
        if (has_fine_head) {
            fine_head.update_joint_weights(true_label, hardest_wrong,
                                           ws.fine_head_cache, p_num, eff_den, w_max_lim, rng);
        }
        if (cfg.use_conv_head || cfg.use_dual_head) {
            conv_head.update_joint_weights(true_label, hardest_wrong,
                                           ws.conv_head_cache, p_num, eff_den, w_max_lim, rng);
        }
        if (has_wide_head) {
            wide_head.update_joint_weights(true_label, hardest_wrong,
                                           ws.wide_head_cache, p_num, eff_den, w_max_lim, rng);
        }
        if (!cfg.use_conv_head || cfg.use_dual_head) {
            flat_head.update_joint_weights(true_label, hardest_wrong,
                                           ws.flat_head_cache, p_num, eff_den, w_max_lim, rng);
        }
    }

    void decay_head_weights(int div) {
        if (has_hires_head) hires_head.decay_weights(div);
        if (has_fine_head) fine_head.decay_weights(div);
        if (cfg.use_conv_head || cfg.use_dual_head) conv_head.decay_weights(div);
        if (has_wide_head) wide_head.decay_weights(div);
        if (!cfg.use_conv_head || cfg.use_dual_head) flat_head.decay_weights(div);
    }

    void backward_and_update(int true_label, const ForwardWorkspace& ws, FastRNG& rng,
                             bool train_conv_step = true, int cur_dtfa_scale = -1) {
        const size_t L = conv_layers.size();
        const int eff_dtfa = (cur_dtfa_scale >= 0) ? cur_dtfa_scale : cfg.dtfa_scale;
        const bool train_conv = train_conv_step && (cfg.fb_mode != FeedbackMode::FROZEN_CONV);
        const bool use_tp = (cfg.fb_mode == FeedbackMode::HYBRID ||
                             cfg.fb_mode == FeedbackMode::LOGICAL_BACKPROP);
        const bool use_dtfa = (eff_dtfa > 0) &&
                              (cfg.fb_mode == FeedbackMode::HYBRID || cfg.fb_mode == FeedbackMode::DTFA_ONLY);

        int jt_true = combined_score(ws, true_label, false);
        int jt_wrong = (true_label + 1) % cfg.num_classes;
        int jt_wrong_s = -1000000000;
        for (int y = 0; y < cfg.num_classes; ++y) {
            if (y == true_label) continue;
            int s = combined_score(ws, y, false);
            if (s > jt_wrong_s) {
                jt_wrong_s = s;
                jt_wrong = y;
            }
        }
        int jt_margin = std::max(60, cfg.head_T_margin / 4);
        if (jt_wrong_s >= jt_true - jt_margin) {
            int step = (jt_wrong_s >= jt_true) ? 4 : 2;
            joint_bias[true_label] = std::clamp(joint_bias[true_label] + step, -cfg.head_T_margin * 2, cfg.head_T_margin * 2);
            joint_bias[jt_wrong] = std::clamp(joint_bias[jt_wrong] - step, -cfg.head_T_margin * 2, cfg.head_T_margin * 2);
        }

        // Hard-Margin Specialist Mode: skip easy already-solved samples with 75% prob so clauses focus on hard splits (cat<->dog!)
        if (cfg.focus_margin > 0 && (jt_true - jt_wrong_s) > cfg.focus_margin) {
            if ((rng.next_u32() & 3U) != 0U) return;
        }

        std::vector<int32_t> cur_votes;
        std::vector<int32_t> fine_stage0_votes;
        std::vector<int32_t> wide_stage_votes;
        std::vector<int8_t> class_err(cfg.num_classes, 0);

        if (has_hires_head) {
            std::vector<int32_t> dummy_votes;
            std::vector<int8_t> hires_err;
            hires_head.backward_and_update(true_label, ws.layer0, ws.hires_head_cache,
                                           dummy_votes, hires_err, false, rng);
            for (int y = 0; y < cfg.num_classes; ++y) {
                class_err[y] = static_cast<int8_t>(class_err[y] + hires_err[y]);
            }
        }

        if (has_fine_head) {
            std::vector<int8_t> fine_err;
            fine_head.backward_and_update(true_label, *ws.stage0_out, ws.fine_head_cache,
                                          fine_stage0_votes, fine_err, train_conv && use_tp, rng);
            for (int y = 0; y < cfg.num_classes; ++y) {
                class_err[y] = static_cast<int8_t>(class_err[y] + fine_err[y]);
            }
        }

        if (has_wide_head) {
            std::vector<int8_t> wide_err;
            wide_head.backward_and_update(true_label, *ws.head_input, ws.wide_head_cache,
                                          wide_stage_votes, wide_err, train_conv && use_tp, rng);
            for (int y = 0; y < cfg.num_classes; ++y) {
                class_err[y] = static_cast<int8_t>(class_err[y] + wide_err[y]);
            }
        }

        if (cfg.use_dual_head) {
            std::vector<int32_t> flat_votes, flat_unpooled;
            std::vector<int8_t> conv_err, flat_err;
            conv_head.backward_and_update(true_label, *ws.head_input, ws.conv_head_cache,
                                          cur_votes, conv_err, train_conv && use_tp, rng);
            flat_head.backward_and_update(true_label, ws.dual_flat_in, ws.flat_head_cache,
                                          flat_votes, flat_err, train_conv && use_tp, rng);
            for (int y = 0; y < cfg.num_classes; ++y) {
                class_err[y] = ternarize(static_cast<int>(class_err[y]) + conv_err[y] + flat_err[y], 0);
            }
            if (train_conv && use_tp && !flat_votes.empty()) {
                int p4_sz = ws.pyr_p4.H * ws.pyr_p4.W * ws.pyr_p4.C;
                if (use_pyramid_flat && static_cast<int>(flat_votes.size()) >= p4_sz) {
                    std::vector<int32_t> p4_slice(flat_votes.begin(), flat_votes.begin() + p4_sz);
                    unpool_2x2_votes(p4_slice, ws.pyr_p4.H, ws.pyr_p4.W, ws.pyr_p4.C, flat_unpooled);
                } else {
                    unpool_2x2_votes(flat_votes, ws.dual_flat_in.H, ws.dual_flat_in.W,
                                     ws.dual_flat_in.C, flat_unpooled);
                }
                for (size_t idx = 0; idx < cur_votes.size() && idx < flat_unpooled.size(); ++idx) {
                    cur_votes[idx] += flat_unpooled[idx];
                }
            }
        } else if (cfg.use_conv_head) {
            std::vector<int8_t> ce;
            conv_head.backward_and_update(true_label, *ws.head_input, ws.conv_head_cache,
                                          cur_votes, ce, train_conv && use_tp, rng);
            for (int y = 0; y < cfg.num_classes; ++y) class_err[y] = ternarize(class_err[y] + ce[y], 0);
        } else {
            std::vector<int8_t> fe;
            flat_head.backward_and_update(true_label, *ws.head_input, ws.flat_head_cache,
                                          cur_votes, fe, train_conv && use_tp, rng);
            for (int y = 0; y < cfg.num_classes; ++y) class_err[y] = ternarize(class_err[y] + fe[y], 0);
        }

        if (train_conv && use_tp && has_wide_head && wide_stage_votes.size() == cur_votes.size()) {
            for (size_t idx = 0; idx < cur_votes.size(); ++idx) {
                cur_votes[idx] += wide_stage_votes[idx];
            }
        }

        if (!train_conv || L == 0) return;

        std::vector<int32_t> unpooled;
        std::vector<int32_t> next_votes;

        for (int i = static_cast<int>(L) - 1; i >= 0; --i) {
            const auto& bc = cfg.blocks[i];
            const auto& cache = ws.conv_caches[i];
            const int tot_out_C = block_out_C[i];
            const TernaryMap& in_map = (i == 0)
                ? ws.layer0
                : (cfg.blocks[i - 1].pool_2x2
                       ? ws.post_pool_maps[i - 1]
                       : ((cfg.blocks[i - 1].dense_concat || cfg.blocks[i - 1].residual)
                              ? ws.post_skip_maps[i - 1]
                              : ws.conv_caches[i - 1].out_map));

            std::vector<int32_t> full_out_votes;
            const int n_pix = cache.oH * cache.oW;

            if (use_tp && !cur_votes.empty()) {
                if (bc.pool_2x2) {
                    unpool_2x2_votes(cur_votes, cache.oH / 2, cache.oW / 2, tot_out_C, unpooled);
                    full_out_votes.swap(unpooled);
                } else {
                    full_out_votes = cur_votes;
                }
            } else {
                full_out_votes.assign(static_cast<size_t>(n_pix) * tot_out_C, 0);
            }

            if (i == 0 && has_fine_head && use_tp && fine_stage0_votes.size() == full_out_votes.size()) {
                for (size_t idx = 0; idx < full_out_votes.size(); ++idx) {
                    full_out_votes[idx] += fine_stage0_votes[idx];
                }
            }

            std::vector<int32_t> conv_target_votes;
            if (bc.dense_concat) {
                conv_target_votes.assign(static_cast<size_t>(n_pix) * bc.C_out, 0);
                for (int p = 0; p < n_pix; ++p) {
                    const int32_t* src = full_out_votes.data() + static_cast<size_t>(p) * tot_out_C + in_map.C;
                    int32_t* dst = conv_target_votes.data() + static_cast<size_t>(p) * bc.C_out;
                    for (int c = 0; c < bc.C_out; ++c) dst[c] = src[c];
                }
            } else {
                conv_target_votes = full_out_votes;
            }

            // Direct Local Quadrant-Pooled Supervised Probe
            if (use_dtfa) {
                conv_layers[i].add_local_probe_votes(true_label, cache, conv_target_votes, eff_dtfa);
            }

            bool need_lower_votes = (i > 0) && use_tp;
            conv_layers[i].backward_and_update(
                in_map, cache, conv_target_votes, next_votes, need_lower_votes, rng
            );

            if (need_lower_votes && (bc.dense_concat || (bc.residual && in_map.C <= tot_out_C))) {
                if (in_map.H == cache.oH && in_map.W == cache.oW) {
                    for (int p = 0; p < n_pix; ++p) {
                        for (int c = 0; c < in_map.C; ++c) {
                            next_votes[static_cast<size_t>(p) * in_map.C + c] +=
                                full_out_votes[static_cast<size_t>(p) * tot_out_C + c];
                        }
                    }
                } else if (bc.stride == 2 && in_map.H == cache.oH * 2 && in_map.W == cache.oW * 2) {
                    for (int py = 0; py < cache.oH; ++py) {
                        for (int px = 0; px < cache.oW; ++px) {
                            const int32_t* src = full_out_votes.data() +
                                                 (static_cast<size_t>(py) * cache.oW + px) * tot_out_C;
                            for (int dy = 0; dy < 2; ++dy) {
                                for (int dx = 0; dx < 2; ++dx) {
                                    int32_t* dst = next_votes.data() +
                                                   (static_cast<size_t>(py * 2 + dy) * in_map.W + (px * 2 + dx)) * in_map.C;
                                    for (int c = 0; c < in_map.C; ++c) {
                                        dst[c] += src[c];
                                    }
                                }
                            }
                        }
                    }
                }
            }

            cur_votes.swap(next_votes);
        }
    }

    void accumulate_stats(const ForwardWorkspace& ws,
                          LayerStats& l0_stats,
                          std::vector<LayerStats>& conv_stats,
                          LayerStats& fine_stats,
                          LayerStats& head_stats,
                          LayerStats& wide_stats,
                          LayerStats& flat_stats,
                          LayerStats* hires_stats = nullptr) const {
        auto count_map = [](const TernaryMap& m, LayerStats& st) {
            for (int8_t v : m.data) {
                if (v > 0) ++st.pos;
                else if (v < 0) ++st.neg;
                else ++st.zero;
            }
        };
        count_map(ws.layer0, l0_stats);
        for (size_t i = 0; i < conv_layers.size(); ++i) {
            count_map(ws.conv_caches[i].out_map, conv_stats[i]);
            conv_stats[i].fires += ws.conv_caches[i].total_fires;
            conv_stats[i].evals += ws.conv_caches[i].total_evals;
        }
        if (has_hires_head && hires_stats) {
            hires_stats->fires += static_cast<long long>(ws.hires_head_cache.active_clauses.size());
            hires_stats->evals += hires_head.K;
        }
        if (has_fine_head) {
            fine_stats.fires += static_cast<long long>(ws.fine_head_cache.active_clauses.size());
            fine_stats.evals += fine_head.K;
        }
        if (cfg.use_conv_head || cfg.use_dual_head) {
            head_stats.fires += static_cast<long long>(ws.conv_head_cache.active_clauses.size());
            head_stats.evals += conv_head.K;
        }
        if (has_wide_head) {
            wide_stats.fires += static_cast<long long>(ws.wide_head_cache.active_clauses.size());
            wide_stats.evals += wide_head.K;
        }
        if (!cfg.use_conv_head || cfg.use_dual_head) {
            flat_stats.fires += static_cast<long long>(ws.flat_head_cache.active_clauses.size());
            flat_stats.evals += flat_head.K;
        }
    }

    void print_diagnostics(const LayerStats& l0_stats,
                           const std::vector<LayerStats>& conv_stats,
                           const LayerStats& fine_stats,
                           const LayerStats& head_stats,
                           const LayerStats& wide_stats,
                           const LayerStats& flat_stats,
                           const LayerStats* hires_stats = nullptr) const {
        auto pct = [](long long a, long long b) -> double {
            return b > 0 ? (100.0 * static_cast<double>(a) / static_cast<double>(b)) : 0.0;
        };
        long long l0_tot = l0_stats.pos + l0_stats.zero + l0_stats.neg;
        std::cout << "  [Layer 0   ] +1=" << std::fixed << std::setprecision(1)
                  << pct(l0_stats.pos, l0_tot) << "%  0=" << pct(l0_stats.zero, l0_tot)
                  << "%  -1=" << pct(l0_stats.neg, l0_tot) << "% (" << vision_mode_name(cfg.vision_mode)
                  << ", " << cfg.l0_channels << "ch)\n";
        for (size_t i = 0; i < conv_layers.size(); ++i) {
            long long tot = conv_stats[i].pos + conv_stats[i].zero + conv_stats[i].neg;
            const char* tag = cfg.blocks[i].dense_concat ? " DNS"
                            : (cfg.blocks[i].residual ? " RES" : "    ");
            std::cout << "  [Conv " << (i + 1) << tag
                      << "] +1=" << pct(conv_stats[i].pos, tot)
                      << "%  0=" << pct(conv_stats[i].zero, tot)
                      << "%  -1=" << pct(conv_stats[i].neg, tot)
                      << "% | fire=" << pct(conv_stats[i].fires, conv_stats[i].evals)
                      << "% | avg_inc=" << (conv_layers[i].bank.avg_included_x10() / 10.0) << "\n";
        }
        if (has_hires_head && hires_stats) {
            std::cout << "  [HiRes32Hd ] fire=" << pct(hires_stats->fires, hires_stats->evals)
                      << "% | avg_inc=" << (hires_head.bank.avg_included_x10() / 10.0) << "\n";
        }
        if (has_fine_head) {
            std::cout << "  [FineHead16] fire=" << pct(fine_stats.fires, fine_stats.evals)
                      << "% | avg_inc=" << (fine_head.bank.avg_included_x10() / 10.0) << "\n";
        }
        if (cfg.use_conv_head || cfg.use_dual_head) {
            std::cout << "  [CoarseHd8 ] fire=" << pct(head_stats.fires, head_stats.evals)
                      << "% | avg_inc=" << (conv_head.bank.avg_included_x10() / 10.0) << "\n";
        }
        if (has_wide_head) {
            std::cout << "  [Wide5x5Hd8] fire=" << pct(wide_stats.fires, wide_stats.evals)
                      << "% | avg_inc=" << (wide_head.bank.avg_included_x10() / 10.0) << "\n";
        }
        if (!cfg.use_conv_head || cfg.use_dual_head) {
            std::cout << "  [PyrFlatHd ] fire=" << pct(flat_stats.fires, flat_stats.evals)
                      << "% | avg_inc=" << (flat_head.bank.avg_included_x10() / 10.0) << "\n";
        }
    }
};

} // namespace dttm
