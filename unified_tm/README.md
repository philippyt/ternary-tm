# `unified_tm` — Unified Ternary Tsetlin Machine Engine

A pure-integer C++17 engine implementing Kleene three-valued (`{-1, 0=⊥, +1}`) Tsetlin Machines for dense vision (`UnifiedVisionTM`, `PureGreedy2TM`, `PureTMLayeredModel`) and sparse text/tabular (`SparseFuzzyTM`) workloads. Zero floating-point arithmetic in training or inference (aside from one-time train-only ZCA whitening preprocessing in `--task purel1` / `--task pureg2`); deterministic and bit-exact across multi-threaded runs.

## Current Status & Verified Results (CIFAR-10)

All decisions below were made on a held-out 5,000-image validation split (`45,000` train / `5,000` val) with train-only preprocessing and pre-fixed final-round evaluation (zero peak picking). All main-path models use pure Tsetlin learning only (zero k-means, zero PCA eigen-filters, zero backprop/margin perceptrons; `--jr-tm 1` stochastic `±1` feedback JR).

### 1. 2-Layer Pure-TM Progression (`PureGreedy2TM` / `PureTMLayeredModel`)

| Milestone / Model | Clauses (`K`) | Stripped Size | Pre-L2 21-bin Probe | VAL Raw (`1× / 14×`) | VAL Train-Centred (`1× / 14×`) | Untouched TEST Raw (`1× / 14×`) | Untouched TEST Train-Centred (`1× / 14×`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[NON-TM K-MEANS REF]` `ZCADict` (`272ch`, reference only) | `28,000` | `5.0 MB` | `60.46%` | `73.90% / 75.64%` | — | — | — |
| **Goal 1:** `PureTM-L1` (`--task purel1`, ZCA + competitive TA L1, zero k-means/HOG) | `28,128` | `5.01 MB` | **`63.86%`** | `75.14% / 76.50%` | `76.90% / 78.18%` | — | — |
| 1-Layer Dual-View `L1` solo (`K=14k`, `l1_dual_14k_s42`) | `13,996` | `2.80 MB` | — | `77.62% / 79.96%` | — | — | — |
| 1-Layer Dual-View baseline (`K=28k`, pure-TM JR) | `28,000` | `5.59 MB` | — | `78.96% / 80.90%` | — | — | — |
| **Goal 2:** Equal-Size 2-Layer `L1(14k) + L2(14k)` (`--task pureg2`) | `27,996` | `5.58 MB` | `49.90%` | `80.68% / 82.94%` | — | — | — |
| **Goal 3 v1:** `L1(14k) + L2(14k)` + `PureTM-ZCA 144ch` + `L1-drop 1/6` | `28,060` | `5.58 MB` | `60.42%` | `81.28% / 83.32%` | `81.00% / 82.96%` | — | — |
| **Goal 3 v2 (Seed 42):** `98k PureGreedy2TM` (`L1 56k + L2 42k`, `548ch` L2 input) | **`97,998`** | **`19.48 MB`** | **`62.16%`** | `82.90% / 84.32%` | `83.46% / 84.98%` | **`82.10% / 83.25%`** | **`82.53% / 84.03%`** |

- Seed 42 `98k` trained on 45,000 images (5k held out for val), `2846.4s` (`47.4 min`) on 8-core Ryzen 7 9800X3D, `1571.5 MB` Peak RSS. Log: [results/raw/pureg2_98k_s42.log](../results/raw/pureg2_98k_s42.log).
- Train-centred accuracy subtracts a per-class mean vote offset computed strictly on 5,000 training samples (zero val/test leakage).

### 2. Binary vs Ternary Kleene Decomposition (`K=13,996`, Dual-View, CIFAR-10 VAL 5k, Seed 42)

All 8 runs share identical L0 encoders, 12-bin multi-scale heads, clauses, augmentations, and pure-TM `±1` JR (`20 TR + 10 JR-TM`, pre-fixed Ep 30). Lossless 2-bit controls (`--ablate-mode 3|4`, `128ch`) encode every ternary trit as `[is_pos, is_neg] ∈ {-1,+1}^2` (100% identical information, `0.0%` Kleene `⊥`):

| Rung | CLI Flag (`S / T`) | Input Info | TA Design | Eval Rule | `TrainTA` | Time | `Ep 20 TR` | `VAL 1×` | `VAL 14×` |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| **1** | `--ablate-mode 1` (`128/2600`) | 1-bit `64ch` (`0→-1`) | 2 TAs `{x,¬x}` | Strict AND | `26.12 MB` (`2×`) | `186.1s` | `59.96%` | `65.02%` | `68.86%` |
| **1-tuned** | `--ablate-mode 1` (`32/1000`) | 1-bit `64ch` (`0→-1`) | 2 TAs `{x,¬x}` | Strict AND | `26.12 MB` (`2×`) | `203.7s` | `53.62%` | `66.54%` | `69.80%` |
| **1b** | `--ablate-mode 5` (`128/2600`) | 1-bit `64ch` (`0→-1`) | 1 Signed TA | Strict AND | `13.06 MB` (`1×`) | `174.9s` | `57.12%` | `61.44%` | `65.10%` |
| **2** | `--ablate-mode 2` (`128/2600`) | 1-bit `64ch` (`0→-1`) | 1 Signed TA | Graded CSA | `13.06 MB` (`1×`) | `298.3s` | `48.06%` | `67.86%` | `68.84%` |
| **2b-classic** | `--ablate-mode 3` (`128/2600`) | 3-val `128ch` lossless | 2 TAs `{x,¬x}` | Strict AND | `52.09 MB` (`4×`) | `185.2s` | `59.64%` | `63.46%` | `66.80%` |
| **2b-classic-tuned** | `--ablate-mode 3` (`32/1000`) | 3-val `128ch` lossless | 2 TAs `{x,¬x}` | Strict AND | `52.09 MB` (`4×`) | `216.0s` | `49.84%` | `64.92%` | `68.82%` |
| **2b-graded** | `--ablate-mode 4` (`128/2600`) | 3-val `128ch` lossless | 1 Signed TA | Graded CSA | `26.05 MB` (`2×`) | `297.5s` | `67.26%` | `75.66%` | `77.26%` |
| **3 (ours)** | `--ablate-mode 0` (`128/2600`) | **3-val `64ch` + Kleene `⊥`** | **1 Signed TA** | **Graded Kleene** | **`13.06 MB` (`1×`)** | **`210.5s`** | **`74.12%`** | **`77.62%`** | **`79.26%`** |

- **Causal breakdown:** Classic strict-AND CoTM cannot use lossless 3-valued info even when `S/T`-tuned (`64.92% / 68.82%` at `4×` TA RAM). Graded CSA + 3-valued info (`Rung 2 → 2b-graded`) contributes **`+7.80% 1× / +8.42% 14×`**. Holding information, 1-TA, and graded CSA identical (`Rung 2b-graded → 3`), **Kleene `⊥` semantics alone** adds **`+6.86%` at end of TR** and **`+1.96% 1× / +2.00% 14×`** after JR while using **`2×` less TA RAM** (`13.06 MB` vs `26.05 MB`) and running **`1.41×` faster**.

### 3. Controlled Top-Down Feedback Experiment (`L1 14k + L2 14k`, CIFAR-10 VAL 5k, Seed 42)

Tested 4 arms with equal L2 update budgets (`results/raw/td_mode{0,1,2,3}_s42.log`):
- `Greedy` (equal-budget): `80.48% / 82.92%` (`81.28% / 83.32%` continuous JR without TR reset)
- `Control C` (direct supervised ZCA): `80.00% / 82.72%` (`-0.20%`)
- `Arm A` (top-down → ZCA only, `td_prob=1/4`): `79.74% / 82.34%` (`-0.58%`)
- `Arm B` (top-down → ZCA + L1 parts, `td_prob=1/4`): `80.04% / 82.42%` (`-0.50%`)
- **Root cause:** `td_prob_den=4` caused `~204` updates/ZCA-clause/epoch (too fast for L2 to track; `L2_solo` collapsed `73% → 47.8%`), and running L2 TR after JR clamped `±512` JR weights back to `±128`.

## Source Layout

| Path | Responsibility |
|---|---|
| `src/main.cpp` | CLI entry point for `--task vision`, `sparse`, `purel1`, `pureg2`, `layered`, `zcadict`, `greedy2`, evaluation, TTA, checkpointing, and `--ablate-mode` |
| `src/utm_model.hpp` | `UnifiedVisionTM`: 1-layer Dual-View (`60/40` V0+V1) multi-head vision TM, Combined-Vote TR, pure-TM `±1` JR (`--jr-tm 1`), equal-weight SWA, and TTA |
| `src/utm_pure_greedy2.hpp` | `PureGreedy2TM` (`--task pureg2`): 2-layer pure-TM architecture — frozen Dual-View L1 + calibrated `L1PartExtractor` + `PureTM-ZCA` + spatial class-evidence + L2 CSA conv heads + skip connection + optional top-down feedback (`--td-mode`) |
| `src/utm_pure_l1.hpp` | `PureZCAPixelEncoder`, `PureTMCompetitiveL1` (unsupervised/competitive dual-tau ZCA clauses via TA feedback, zero k-means/PCA), and `run_l1_trit_and_linear_probe` (trit-balance + 21-bin linear probe gate) |
| `src/utm_pure_layered.hpp` | `PureTMLayeredModel` (`--task purel1`): end-to-end pure-TM ZCA L1 + L2 without hand-crafted HOG |
| `src/utm_zca.hpp` | Train-only ZCA whitening preprocessing and local contrast normalization (fixed preprocessing computed once on train split) |
| `src/utm_clause_bank.hpp` | Signed 1-TA ternary clause bank, bit-exact Harley-Seal CSA (`forward_csa`), calibrated custom-threshold CSA trit-mask extraction, bounded-mismatch `--bit-mis`, and optional classic 2-TA mode (`classic_2ta`) for ablation |
| `src/utm_conv_head.hpp` | Multi-scale convolutional heads (`hires`, `hires2`, `mid`, `coarse`, `wide`, `pyr`, `k5`), 12-bin spatial pooling, and `FlatPyrHeadTM` |
| `src/utm_vision.hpp` | Integer image preprocessing, reflection-padded affine augmentation, AVX2 8-bin `Integral2D_8`, View 0 & View 1 ternary encoders, and AVX2 8×8 transposed `BitChannelPlane` |
| `src/utm_sparse_tm.hpp` | `SparseFuzzyTM`: inverted-index ternary TM for high-dimensional sparse inputs (IMDb, Amazon Sales) |
| `src/utm_bench_diag.hpp` | Peak RSS measurement, per-head/per-view leave-one-out diagnostics, Kleene-0 stats, and JSON rule export |
| `src/utm_zca_dict.hpp`, `src/utm_zca_dict_model.hpp`, `src/utm_greedy2.hpp`, `src/utm_layered_model.hpp` | Reference baselines (`[NON-TM K-MEANS REF]` and earlier prototypes kept strictly for comparison) |
| `tests/test_utm.cpp` | Unit tests covering Kleene-0 no-op, subspace routing, bit-exact AVX2/CSA, sparse TM, layered/greedy2 trit extraction, and classic 2-TA / binary-input ablation invariants |
| `build.ps1` | Windows MSVC 2022 build script (`/arch:AVX2` default, `-Avx512` optional) |
| `scripts/prepare_all_data.py` | Downloads and converts datasets into `unified_tm/data/` (`.utmi` / `.utms`, gitignored) |
| `scripts/bench_runner.py` | Multi-dataset 3-seed leak-free benchmark harness |

## Build & Verify

### Windows (MSVC 2022 + OpenMP LLVM)
```powershell
powershell -ExecutionPolicy Bypass -File .\unified_tm\build.ps1
.\unified_tm\build\test_utm.exe
```
*(Never run `build.ps1` while `utm.exe` is running; Windows locks the executable.)*

### Linux / macOS (`g++` or `clang++` with AVX2 + OpenMP)
```bash
mkdir -p unified_tm/build
g++ -O3 -march=native -std=c++17 -fopenmp -Iunified_tm/src \
    unified_tm/src/main.cpp -o unified_tm/build/utm
g++ -O3 -march=native -std=c++17 -fopenmp -Iunified_tm/src \
    unified_tm/tests/test_utm.cpp -o unified_tm/build/test_utm
./unified_tm/build/test_utm
```

## Key Reproducible Commands

Prepare CIFAR-10 (and other benchmark datasets under gitignored `unified_tm/data/`):
```bash
python unified_tm/scripts/prepare_all_data.py
```

### 1. Reproduce `98k PureGreedy2TM` (`84.03%` CIFAR-10 Test, Seed 42) or Run Seeds `101, 202`
```powershell
$base = "--task pureg2 --train .\unified_tm\data\cifar10\train.utmi --test .\unified_tm\data\cifar10\test.utmi --val-split 5000 --final-only 1 --view 2 --k5 1 --clauses 56000 --T 10400 --jt-margin 52000 --S 128 --max-inc 40 --drop-den 4 --neg-hard 75 --max-shift 3 --cutout 8 --epochs 22 --jr-epochs 12 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --l2-parts 320 --l1-pos-pct 18 --l1-neg-pct 45 --g2-cls-map 1 --g2-add-zca 96 --g2-l1-drop-den 6 --l2-clauses 42000 --l2-T 7800 --l2-jt-margin 88000 --l2-cutout 4 --l2-epochs 18 --l2-solo-jr 4 --l2-jr-epochs 14 --l1-skip-num 1 --l1-skip-den 1 --tta 14 --threads 8"
# Run seed 42 (or loop 101, 202 to complete the 3-seed test mean ± std):
.\unified_tm\build\utm.exe $base.Split() --seed 42 --save-val-scores .\results\raw\pureg2_98k_s42_val_tta.bin --save-scores .\results\raw\pureg2_98k_s42_test_tta.bin
```

### 2. Reproduce the 3-Rung Binary vs Ternary Ablation (`~10 min` total)
```powershell
$base = "--task vision --train .\unified_tm\data\cifar10\train.utmi --test .\unified_tm\data\cifar10\test.utmi --val-split 5000 --view 2 --k5 1 --clauses 14000 --T 2600 --jt-margin 13000 --S 128 --max-inc 40 --drop-den 4 --neg-hard 75 --cutout 6 --epochs 20 --jr-epochs 10 --jr-tm 1 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --tta 14 --threads 8 --seed 42"
foreach ($m in 1, 2, 0) {
    iex ".\unified_tm\build\utm.exe $base --ablate-mode $m" | Tee-Object -FilePath ".\results\raw\ablate_bin_vs_tern_m${m}_s42.log"
}
```

### 3. Reproduce Goal 1 PureTM-L1 (Zero HOG / Zero k-means)
```powershell
.\unified_tm\build\utm.exe --task purel1 --train .\unified_tm\data\cifar10\train.utmi --test .\unified_tm\data\cifar10\test.utmi --val-split 5000 --l1-p1 4 --l1-m1 128 --dual-tau 1 --tau 45 --tau2 175 --l1-mis 1 --clauses 28000 --T 5200 --jt-margin 26000 --epochs 18 --jr-epochs 12 --jr-tm 1 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --tta 14 --threads 8 --seed 42
```

## Verified Lessons & Pitfalls (Do Not Repeat)

- **Always run the Pre-L2 Trit-Balance + Linear Probe Gate before training L2:** Uncalibrated L1 clause outputs collapse to `~98%` `-1`; `L1PartExtractor` calibrates per-clause `(thr_hi, thr_lo)` on train-only shifted CSA scores (`eval_clause_csa_shifted_scores_256`) to target `~18% (+1) / ~45% (-1) / ~37% (⊥)`.
- **Keep View 1 orthogonal to View 0:** Duplicating Max-RGB HOG and absolute tone in View 1 ("View 1 v2") lost `-1.30%` on CIFAR-10 val due to reduced inter-view diversity.
- **Avoid `--bit-mis 0` for maximum accuracy:** Approximate 0-mismatch early exit is `2.8×` faster and `21%` smaller, but loses `-1.06%` `1×` / `-0.66%` TTA vs bit-exact Harley-Seal CSA (`--bit-mis -1`, default).
- **Checkpoint loading:** `--load` / `--l1-load` requires matching `--preset`, `--clauses`, `--view`, and `--k5` flags.
- **Full experiment log:** Every run, ablation, and diagnostic is recorded chronologically in [../experiments.md](../experiments.md).

## Next Steps for a Fresh Session

1. **Complete 3-seed confirmation on `98k PureGreedy2TM`:** Run seeds `101` and `202` with the exact command above (`~47 min` each) to report `mean ± std` on untouched CIFAR-10 test (`Seed 42` is `82.53% 1× / 84.03% 14×` train-centred; `82.10% / 83.25%` raw), plus optionally train on all `50,000` training images (`--val-split 0`) after 3-seed validation confirmation.
2. **Optimize final TTA eval in `pureg2` (`main.cpp` lines 998–1018):** Currently runs `14×` TTA twice per split (once raw, once train-centred); computing both from one TTA score buffer halves final eval time (`~11.5 min → ~5.5 min`).
3. **Multi-seed Binary vs Ternary ablation (`seeds 101, 202` + tuned `S/T` for Rung 1):** Confirm the `+10–12%` Kleene `⊥` win across 3 seeds and test whether tuning `S/T` narrows Rung 1's gap.
4. **Gentle Top-Down Feedback (if revisited):** Reduce step size by `16×` (`--td-prob-den 64`) and run alternating cycles *before* continuous Joint JR so `±512` JR weights are never reset back to `±128`.
5. **Cross-dataset suite & paper artifacts:** Run `scripts/bench_runner.py` across MNIST, K-MNIST, Fashion-MNIST, IMDb, Amazon Sales (20% noise), CIFAR-100, and Tiny-ImageNet-200.
