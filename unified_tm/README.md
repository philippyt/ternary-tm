# `unified_tm` — Unified Ternary Tsetlin Machine Engine

A pure-integer C++17 engine implementing Kleene three-valued (`{0, ⊥, 1}`) Tsetlin Machines for both dense vision (`UnifiedVisionTM`) and sparse text/tabular (`SparseFuzzyTM`) workloads. Zero floating-point arithmetic in training or inference; deterministic and bit-exact across multi-threaded runs.

## Layout

| Path | Responsibility |
|---|---|
| `src/main.cpp` | CLI entry point for vision/sparse training, evaluation, TTA, checkpointing, score merging, and benchmark instrumentation |
| `src/utm_model.hpp` | `UnifiedVisionTM`: Dual-View multi-head vision model, Combined-Vote TR, Joint Refinement (JR) with equal-weight SWA, MAD class calibration, and TTA |
| `src/utm_vision.hpp` | Integer image preprocessing, reflection-padded affine augmentation, AVX2 8-bin `Integral2D_8`, View 0 & View 1 ternary feature encoders, and AVX2 8×8 transposed `BitChannelPlane` |
| `src/utm_conv_head.hpp` | Multi-scale convolutional heads (`coarse`, `mid`, `hires`, `hires2`, `pyr`, `k5`), spatial bin pooling, and head-level forward/backward dispatch |
| `src/utm_clause_bank.hpp` | Bit-sliced ternary clause bank, bit-exact Harley-Seal CSA patch evaluation (`forward_csa`), optional approximate `--bit-mis` early-exit path, and zero-allocation Tsetlin Automaton (TA) updates |
| `src/utm_sparse_tm.hpp` | `SparseFuzzyTM`: inverted-index ternary TM for high-dimensional sparse binary/ternary inputs (text, tabular) |
| `src/utm_bench_diag.hpp` | Peak RSS measurement, per-head/per-view leave-one-out ablation diagnostics, Kleene-0 statistics, and JSON rule export |
| `src/utm_datasets.hpp` | Binary `.utmi` (vision) and `.utms` (sparse) dataset loaders |
| `src/utm_rng.hpp` | Deterministic per-sample / per-clause integer PRNG (thread-count independent) |
| `src/utm_tensor.hpp` | Lightweight contiguous integer buffers |
| `tests/test_utm.cpp` | Unit and bit-exactness verification tests (CSA equivalence, encoding, checkpoint round-trip, determinism) |
| `build.ps1` | Windows MSVC 2022 build script (`/arch:AVX2` default, `-Avx512` optional) |
| `scripts/prepare_all_data.py` | Downloads and converts all 8 benchmark datasets into `unified_tm/data/` (`.utmi` / `.utms`) |
| `scripts/bench_runner.py` | 3-seed leak-free benchmark harness and `results/BENCHMARK_REPORT.md` generator |

## Build & Verify

### Windows (MSVC 2022 + OpenMP LLVM)
```powershell
.\unified_tm\build.ps1
.\unified_tm\build\test_utm.exe
```

### Linux / macOS (`g++` or `clang++` with AVX2 + OpenMP)
```bash
mkdir -p unified_tm/build
g++ -O3 -march=native -std=c++17 -fopenmp -Iunified_tm/src \
    unified_tm/src/main.cpp -o unified_tm/build/utm
g++ -O3 -march=native -std=c++17 -fopenmp -Iunified_tm/src \
    unified_tm/tests/test_utm.cpp -o unified_tm/build/test_utm
./unified_tm/build/test_utm
```
Note: `utm_vision.hpp` and `utm_clause_bank.hpp` use AVX2 intrinsics (`<immintrin.h>`); compile with `-mavx2` (or `-march=native` on x86-64).

## Datasets & Running Benchmarks

1. Prepare all datasets (gitignored under `unified_tm/data/`):
   ```bash
   python unified_tm/scripts/prepare_all_data.py
   ```
   Generates `.utmi` / `.utms` files for MNIST, Kuzushiji-MNIST, Fashion-MNIST, IMDb Sentiment, Amazon Sales (20% noise, clean-test & noisy-test splits), CIFAR-10, CIFAR-100, and Tiny-ImageNet-200.

2. Run the 3-seed leak-free benchmark suite (seeds `42, 101, 202`, held-out validation split, test evaluated once at pre-fixed final round via `--final-only 1`):
   ```bash
   python unified_tm/scripts/bench_runner.py --repro
   python unified_tm/scripts/bench_runner.py --datasets mnist kmnist fmnist imdb amazon_clean amazon_noisy cifar10 cifar100 tiny_imagenet
   ```
   Full results, per-category metric tables, and raw logs/scores live in `results/BENCHMARK_REPORT.md` and `results/raw/`. Checkpoints are written to `unified_tm/build/bench_ckpts/` (gitignored; bit-identically reproducible from the logged configs).

## Architecture Overview

### Vision (`UnifiedVisionTM`)
- **Ternary Feature Encoding (`{0, ⊥, 1}`):** Dual-thresholding maps continuous gradient/color/texture responses into explicit true (`1`), false (`0`), and dead-zone unknown (`⊥`, Kleene-0). Stored as two bitplanes (`pos`, `neg`) transposed via AVX2 8×8 bit-transpose into `BitChannelPlane` (`uint64_t` spatial masks per channel).
- **Dual-View Single Model (`--view 2 --k5 1`):** Combines View 0 (60% of clauses: multi-scale HOG, opponent color, tone/intensity) and View 1 (40% of clauses: fine `2×2` local texture, Gabor/edge orientation, chromatic contrast) inside a single shared-vote model across 6 spatial head scales (`coarse`, `mid`, `hires`, `hires2`, `pyr`, `k5`), pooled into 12 spatial bins (`1×1` + `2×2` + `3×3` or `2×2` + `4×2` grid depending on preset).
- **Graded Kleene Clause Evaluation:** Each clause evaluates included literals against every patch using Kleene scoring (`+1` match, `0` unknown, `-2` mismatch). Exact evaluation uses bit-sliced Harley-Seal Carry-Save Adders (`forward_csa`), processing 64 patches in parallel per word with zero floating-point operations.
- **Two-Phase Training:**
  1. **Tsetlin Refinement (TR) with Combined-Vote Feedback (`--comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5`):** Clauses start with per-view feedback to specialize quickly, then transition at epoch 5 to 75% combined-vote feedback across both views so View 0 and View 1 cover each other's residual errors.
  2. **Joint Refinement (JR) with Equal-Weight SWA (`--w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8`):** Freezes clause literals and refines integer spatial-bin class weights (`int8`/`int16` clamped to `[-512, 512]` before quantization) with `1/8` clause dropout and equal-weight Stochastic Weight Averaging across JR rounds, plus MAD class calibration.

### Sparse Text / Tabular (`SparseFuzzyTM`)
- Evaluates high-dimensional sparse inputs (`D = 2,754` to `65,535`) via an inverted index over active features only (`avg_nnz ≈ 3–180`), yielding >1M docs/s throughput on CPU while preserving exact Kleene-0 sparsity (`>99.7%` unknown/absent features).

## Key Engineering & Ablation Findings

### Verified Wins (Active in Default Config)
- **Single Dual-View (`60/40`) > Separate Ensemble:** Jointly training View 0 + View 1 in one shared-vote model (`K=56k`, `11.18 MB`) outperforms independently trained single-view models and matches/beats post-hoc score ensembles (`80.62%` `1×` / `82.23%` `14×` TTA on CIFAR-10 single run).
- **Combined-Vote TR + Equal-Weight JR-SWA:** Switching from independent view TR to 75% combined-vote TR at epoch 5, paired with equal-weight SWA (`--jr-swa-mode 1`), `w_max_jr=512`, and `1/8` JR clause drop, gave consistent `+0.5%` to `+1.0%` validation gains without extra memory.
- **Bit-Exact Harley-Seal CSA + AVX2 `BitChannelPlane` + `Integral2D_8`:** Delivered a `2.1×` end-to-end training speedup (`28s/ep` at `K=56k` on 8-core Ryzen 7 9800X3D) verified 100% bit-exact (`0 / 107,520` vote mismatches vs scalar reference).
- **Reflection Border Padding:** Eliminates artificial edge gradients during shift/rotation augmentation.

### Tested & Reverted / Disabled (Avoid Repeating)
- **View 1 v2 (redundant HOG/tone features):** Lost `-1.30%` on CIFAR-10 `val-split 5000` (`78.46% / 79.66%` vs `79.46% / 80.96%`) because duplicating View 0's Max-RGB HOG and absolute tone reduced inter-view diversity. Keep View 1 orthogonal to View 0.
- **Approximate Two-Stage Early-Exit (`--bit-mis 0`):** `2.8×` faster and `21%` smaller, but loses `-1.06%` `1×` / `-0.66%` TTA on CIFAR-10 compared to bit-exact CSA (`--bit-mis -1`, default). Kept as an opt-in CLI flag for ultra-low-latency regimes only.
- **Checkpoint Loading Gotcha:** `--load <path>` requires passing the exact same `--preset`, `--clauses`, `--view`, and `--k5` flags used during training.

## Open Research Directions
1. **Hypervector + Prototype-Automata Backend:** Replace `clause × bin × class` integer weight tables (~half of stripped model bytes) with seed-generated ternary hypervectors (`clause ⊗ region` binding + majority-vote bundling with `0` ties) and 3-action (`+1 / 0 / -1`) Tsetlin prototype automata per class.
2. **MDL Pruning:** Replace manual `--drop-den` / `--max-inc` / margin heuristics with Minimum Description Length literal and clause pruning.
3. **Self-Supervised Learned View:** Train a lightweight local ternary predicate layer (masked-patch prediction) as a complementary View 2 alongside hand-crafted View 0 / View 1.
4. **Hardware / Embedded Inference:** The pure-integer stripped representation (`int8` weights + sparse ternary literal lists) ports directly to 8-bit/32-bit MCUs and retro hardware without floats or SIMD.
