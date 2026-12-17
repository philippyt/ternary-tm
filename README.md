# Deep Ternary Tsetlin Machine (DTTM)

A native **pure-integer C++17 (AVX2 + OpenMP)** Deep Ternary Tsetlin Machine built from scratch for CIFAR-10 — **zero floating-point math in training, inference, SWA, TTA, or ensembling**, zero neural-network backprop, and zero external ML libraries.

## Highlights

- **100% Native Pure-Integer Ternary Logic:** Kleene 3-valued states (`{-1, 0, +1}` = false / unknown-abstain / true), finite-state Tsetlin automata (`int8_t`/`int16_t`), discrete feedback, native pure-integer Drop-Clause, exact sum-then-divide integer SWA, and integer AVX2 SIMD evaluation & feedback.
- **Full CIFAR-10 Progression (50k train / 10k test, 4-core CPU):**

| Version | Architecture & Key Milestones | Solo Best | Pure-Int Ensemble |
|---|---|---:|---:|
| **v1** | `3layer_dense` (3,584 clauses, 32ch L0) | `45.46%` | — |
| **v2** | `3layer_v2` (9,864 clauses, 48ch L0, 3-scale heads, Zero-Sum JR + SWA + 6× TTA) | `61.20%` | — |
| **v3** | `3layer_v3` (`66.57%`) + `2layer_wide_v3` (`66.70%`) (64ch L0, 19k clauses, 4-scale heads) | `66.70%` | `68.87%` |
| **v4** | `3layer_v4` (`70.65%`) + `2layer_wide_v4` (`70.21%`) (29k clauses / 116k 5-bin features, Graded Kleene ReLU, AVX2 SIMD Feedback + High-`S=128`, Kleene-`0` Cutout, 10× TTA) | `70.65%` | `71.90%` (v4 2-model)<br>`72.19%` (v4+v3) |
| **v5** | **`3layer_v5` (`73.63%`) + `2layer_wide_v5` (`73.49%`) + `specialist_v5` (`73.39%`)** (96ch L0 with Hessian curvature/ear-apex/4-level thermometer/spatial layout, 8-bin Spatial Pyramid = 196k–203k features, direct `32×32` `HiRes32Head`, 25% native Drop-Clause, Hard-Margin Specialist focus, 14× Multi-Scale Pure-Int Zoom TTA) | **`73.63%`** | **`75.51%`** (v5 3-model)<br>**`75.80%`** (v5+v4 5-model) |

### Per-Class Accuracy (`75.80%` Direct `int64_t`-Sum Ensemble)

| Class | v5 Model A (`73.63%`) | v5 Model B (`73.49%`) | v5 Specialist C (`73.39%`) | 3-Model v5 (`75.51%`) | 5-Model v5+v4 (`75.80%`) |
|---|---:|---:|---:|---:|---:|
| `automobile` | 85.8% | 85.7% | 86.5% | 87.6% | **88.4%** |
| `ship` | 83.1% | 83.5% | 83.3% | 84.7% | **85.1%** |
| `frog` | 81.8% | 80.5% | 80.3% | 83.2% | **83.7%** |
| `truck` | 80.9% | 80.9% | 80.5% | 82.8% | **83.3%** |
| `airplane` | 77.5% | 76.9% | 77.9% | 78.9% | **79.9%** |
| `horse` | 75.0% | 75.3% | 76.7% | 78.0% | **78.2%** |
| `dog` | 70.1% | 69.7% | 66.3% | 71.1% | **71.1%** |
| `deer` | 66.3% | 65.6% | 66.0% | 68.3% | **68.1%** |
| `bird` | 58.8% | 61.3% | 56.8% | 61.2% | **61.0%** |
| `cat` | 57.0% | 55.5% | **59.9%** | 59.3% | **59.2%** |

## Repository Contents

- `src/` — Complete C++17 / AVX2 / OpenMP DTTM v5 engine:
  - `vision_ternary.hpp`: 96-channel orthogonal pure-integer Layer 0 front-end (LTP, Sobel, 5×5 gradients, Hessian curvature & upward/downward apex ear-tip detectors, 4-level thermometer RGB/Y shading, multi-scale color opponents, dark center blob, diagonal-vs-cardinal edge dominance, and spatial layout).
  - `y_automaton.hpp`: 3-way ternary Y-automaton, Graded Kleene Clipped-ReLU, 8-bin Spatial Pyramid AVX2 evaluator (`[TL, TR, BL, BR, Top, Mid, Bot, Global]`), SplitMix64 native Drop-Clause, and 32-byte AVX2 SIMD Type I/II feedback with Deterministic Type Ia & High-`S=128` geometric skip.
  - `conv_tm_layer.hpp`: Deep convolutional ternary blocks with Direct Local Quadrant-Pooled Supervised Probes + Near-Miss Target-Prop.
  - `conv_head_tm_layer.hpp` & `head_tm_layer.hpp`: 5-scale spatial pyramid heads (`HiRes32Head` `5×5 s2` directly on `32×32`, `FineHead16`, `CoarseHd8`, `Wide5x5Hd8`, `PyrFlatHd`) with 8-bin spatial pooling, Drop-Clause, cache-local clause-major weights, and exact sum-then-divide integer SWA.
  - `deep_ternary_tm.hpp`: End-to-end model, Kleene-`0` Cutout, Hard-Margin Specialist focus, Zero-Sum Crammer-Singer Joint Margin Refinement, 14-view Multi-Scale Pure-Int Zoom TTA, and binary checkpointing.
  - `cifar10.hpp`: CIFAR-10 binary loader, pure-integer augmentation (flip, shift, brightness/contrast jitter), and pure-integer fixed-point bilinear zoom (`zoom_image`).
  - `main.cpp`: CLI trainer, evaluator, and pure-integer `--merge-scores` ensembler.
- `scores_*.bin` — Exact `int32_t` CIFAR-10 test score tables (`400 KB` each) for instant pure-integer ensemble verification across v2, v3, v4, and v5.
- `checkpoints/*.ckpt.gz` — Gzip-compressed binary checkpoints for v5 Models A/B/C (`73.63%`, `73.49%`, `73.39%`), v4 Models A/B (`70.65%`, `70.21%`), v3 Models A/B (`66.57%`, `66.70%`), and v2 (`61.20%`). *(Note: v5 checkpoints load directly with the current `src/` v5 binary; earlier v2–v4 checkpoints are archived for reproducibility of previous commits.)*

## Build

Requires `g++` (C++17), OpenMP, and an x86-64 CPU with AVX2:

```bash
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Isrc src/main.cpp -o dttm
```

Download the standard CIFAR-10 binary dataset into `data/cifar-10-batches-bin/`:

```bash
mkdir -p data && cd data
curl -LO https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
tar -xzf cifar-10-binary.tar.gz
cd ..
```

## Quick Reproducibility

### 1. Instant Pure-Integer Ensemble Evaluation (from saved `scores_*.bin`)

```bash
# 3-Model v5 Ensemble -> 75.51%
./dttm --merge-scores scores_v5_a.bin scores_v5_b.bin scores_v5_c.bin

# 5-Model v5 + v4 Ensemble -> 75.80%
./dttm --merge-scores scores_v5_a.bin scores_v5_b.bin scores_v5_c.bin scores_v4_a.bin scores_v4_b.bin
```

### 2. Re-evaluate v5 Checkpoints from Scratch (14× Multi-Scale Pure-Int Zoom TTA)

```bash
gunzip -k checkpoints/dttm_v5_a_best.ckpt.gz checkpoints/dttm_v5_b_best.ckpt.gz checkpoints/dttm_v5_c_best.ckpt.gz

# Model A (3layer_v5) -> 73.63%
./dttm --arch 3layer_v5 --load checkpoints/dttm_v5_a_best.ckpt --eval-only 1 --tta 14 --save-scores scores_v5_a.bin --threads 4

# Model B (2layer_wide_v5) -> 73.49%
./dttm --arch 2layer_wide_v5 --load checkpoints/dttm_v5_b_best.ckpt --eval-only 1 --tta 14 --save-scores scores_v5_b.bin --threads 4

# Specialist Model C (specialist_v5) -> 73.39%
./dttm --arch specialist_v5 --load checkpoints/dttm_v5_c_best.ckpt --eval-only 1 --tta 14 --save-scores scores_v5_c.bin --threads 4
```

### 3. Train v5 Models A, B, and Specialist C From Scratch

```bash
# Model A (3layer_v5, 29,024 clauses / 196k 8-bin features, seed 42)
./dttm --arch 3layer_v5 --epochs 3 --start-epoch 1 --aug 1 --aug-shift 3 --jitter 1 --cutout 6 --tta 1 --threads 4 --seed 42 --save dttm_v5_a.ckpt
./dttm --arch 3layer_v5 --load dttm_v5_a.ckpt --save dttm_v5_a.ckpt --reset-swa 1 --epochs 5 --start-epoch 4 --aug 1 --aug-shift 2 --jitter 1 --cutout 4 --tta 1 --threads 4 --seed 42
./dttm --arch 3layer_v5 --load dttm_v5_a.ckpt --save dttm_v5_a_best.ckpt --reset-swa 1 --joint-refine 1 --w-max 1024 --jt-margin 14000 --p-den 4 --epochs 4 --start-epoch 1 --aug 1 --aug-shift 2 --jitter 1 --cutout 4 --tta 14 --save-scores scores_v5_a.bin --threads 4 --seed 42

# Model B (2layer_wide_v5, 28,768 clauses / 196k 8-bin features, seed 137)
./dttm --arch 2layer_wide_v5 --epochs 3 --start-epoch 1 --aug 1 --aug-shift 3 --jitter 1 --cutout 6 --tta 1 --threads 4 --seed 137 --save dttm_v5_b.ckpt
./dttm --arch 2layer_wide_v5 --load dttm_v5_b.ckpt --save dttm_v5_b.ckpt --reset-swa 1 --epochs 5 --start-epoch 4 --aug 1 --aug-shift 2 --jitter 1 --cutout 4 --tta 1 --threads 4 --seed 137
./dttm --arch 2layer_wide_v5 --load dttm_v5_b.ckpt --save dttm_v5_b_best.ckpt --reset-swa 1 --joint-refine 1 --w-max 1024 --jt-margin 14000 --p-den 4 --epochs 4 --start-epoch 1 --aug 1 --aug-shift 2 --jitter 1 --cutout 4 --tta 14 --save-scores scores_v5_b.bin --threads 4 --seed 137

# Specialist Model C (specialist_v5, 28,768 clauses / 203k 8-bin features, seed 2026)
./dttm --arch specialist_v5 --epochs 3 --start-epoch 1 --aug 1 --aug-shift 3 --jitter 1 --cutout 6 --tta 1 --threads 4 --seed 2026 --save dttm_v5_c.ckpt
./dttm --arch specialist_v5 --load dttm_v5_c.ckpt --save dttm_v5_c.ckpt --reset-swa 1 --epochs 5 --start-epoch 4 --aug 1 --aug-shift 2 --jitter 1 --cutout 4 --tta 1 --threads 4 --seed 2026
./dttm --arch specialist_v5 --load dttm_v5_c.ckpt --save dttm_v5_c_best.ckpt --reset-swa 1 --joint-refine 1 --w-max 1024 --jt-margin 14000 --p-den 4 --epochs 4 --start-epoch 1 --aug 1 --aug-shift 2 --jitter 1 --cutout 4 --tta 14 --save-scores scores_v5_c.bin --threads 4 --seed 2026
```
