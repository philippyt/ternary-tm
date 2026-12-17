# Deep Ternary Tsetlin Machine (DTTM)

A native **pure-integer C++17 (AVX2 + OpenMP)** Deep Ternary Tsetlin Machine built from scratch for CIFAR-10 — **zero floating-point math in training, inference, SWA, TTA, or ensembling**, zero neural-network backprop, and zero external ML libraries.

## Highlights

- **100% Native Pure-Integer Ternary Logic:** Kleene 3-valued states (`{-1, 0, +1}` = false / unknown-abstain / true), finite-state Tsetlin automata (`int8_t`/`int16_t`), discrete feedback, exact sum-then-divide integer SWA, and integer AVX2 SIMD evaluation & feedback.
- **Full CIFAR-10 Results (50k train / 10k test, 4-core CPU):**

| Version | Architecture & Key Milestones | Solo Best | Pure-Int Ensemble |
|---|---|---:|---:|
| **v1** | `3layer_dense` (3,584 clauses, 32ch L0) | `45.46%` | — |
| **v2** | `3layer_v2` (9,864 clauses, 48ch L0, 3-scale heads, Zero-Sum JR + SWA + 6× TTA) | `61.20%` | — |
| **v3** | `3layer_v3` (`66.57%`) + `2layer_wide_v3` (`66.70%`) (64ch L0, 19k clauses, 4-scale heads) | `66.70%` | `68.87%` |
| **v4** | **`3layer_v4` (`70.65%`) + `2layer_wide_v4` (`70.21%`)** (29k clauses / 116k quadrant features, Graded Kleene Clipped-ReLU, AVX2 SIMD Feedback + High-`S=128`, Kleene-`0` Cutout + Int Jitter, Local Quadrant Conv Probes, 10× Symmetric TTA) | **`70.65%`** | **`71.90%`** (2-model v4)<br>**`72.19%`** (4-model v4+v3) |

### Per-Class Accuracy (`72.19%` Direct `int64_t`-Sum Ensemble)

| Class | v4 Model A (`70.65%`) | v4 Model B (`70.21%`) | 2-Model v4 (`71.90%`) | 4-Model v4+v3 (`72.19%`) |
|---|---:|---:|---:|---:|
| `automobile` | 83.5% | 83.4% | 84.0% | **84.7%** |
| `ship` | 81.7% | 82.3% | 83.9% | **83.3%** |
| `frog` | 81.8% | 81.0% | 82.0% | **82.3%** |
| `truck` | 78.2% | 77.8% | 79.8% | **79.9%** |
| `horse` | 75.8% | 75.5% | 77.1% | **77.2%** |
| `airplane` | 74.6% | 73.1% | 75.2% | **74.8%** |
| `dog` | 63.3% | 62.8% | 64.8% | **65.4%** |
| `deer` | 62.3% | 60.2% | 62.9% | **63.7%** |
| `bird` | 53.8% | 53.8% | 55.7% | **56.0%** |
| `cat` | 51.5% | 52.2% | 53.6% | **54.6%** |

## Repository Contents

- `src/` — Complete C++17 / AVX2 / OpenMP DTTM v4 engine:
  - `y_automaton.hpp`: 3-way ternary Y-automaton, Graded Kleene Clipped-ReLU, 5-bin Quadrant-Pyramid AVX2 evaluation, and 32-byte AVX2 SIMD Type I/II feedback with Deterministic Type Ia & High-`S` geometric skip.
  - `vision_ternary.hpp`: 64-channel orthogonal pure-integer Layer 0 front-end.
  - `conv_tm_layer.hpp`: Deep convolutional ternary blocks with Direct Local Quadrant-Pooled Supervised Probes + Near-Miss Target-Prop.
  - `conv_head_tm_layer.hpp` & `head_tm_layer.hpp`: 4-scale spatial quadrant-pyramid heads (`FineHead16`, `CoarseHd8`, `Wide5x5Hd8`, `PyrFlatHd`) with cache-local clause-major weight layout and exact sum-then-divide integer SWA.
  - `deep_ternary_tm.hpp`: End-to-end model, Kleene-`0` Cutout, Zero-Sum Crammer-Singer Joint Margin Refinement, 10× Symmetric TTA, and binary checkpointing.
  - `cifar10.hpp`: CIFAR-10 binary loader and pure-integer augmentation (flip, shift, brightness/contrast jitter).
  - `main.cpp`: CLI trainer, evaluator, and pure-integer `--merge-scores` ensembler.
- `scores_*.bin` — Exact `int32_t` CIFAR-10 test score tables (`400 KB` each) for instant pure-integer ensemble verification.
- `checkpoints/*.ckpt.gz` — Gzip-compressed binary checkpoints for v4 Model A (`70.65%`), v4 Model B (`70.21%`), v3 Model A (`66.57%`), v3 Model B (`66.70%`), and v2 (`61.20%`). *(Note: v4 checkpoints load directly with the current `src/` v4 binary; v2/v3 checkpoints are archived for reproducibility of earlier checkpoint formats.)*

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
# 2-Model v4 Ensemble -> 71.90%
./dttm --merge-scores scores_v4_a.bin scores_v4_b.bin

# 4-Model v4 + v3 Ensemble -> 72.19%
./dttm --merge-scores scores_v4_a.bin scores_v4_b.bin scores_v3_a.bin scores_v3_b.bin
```

### 2. Re-evaluate v4 Checkpoints from Scratch (10× Symmetric Pure-Integer TTA)

```bash
gunzip -k checkpoints/dttm_v4_a_best.ckpt.gz checkpoints/dttm_v4_b_best.ckpt.gz

# Model A (3layer_v4) -> 70.65%
./dttm --arch 3layer_v4 --load checkpoints/dttm_v4_a_best.ckpt --eval-only 1 --tta 10 --save-scores scores_v4_a.bin --threads 4

# Model B (2layer_wide_v4) -> 70.21%
./dttm --arch 2layer_wide_v4 --load checkpoints/dttm_v4_b_best.ckpt --eval-only 1 --tta 10 --save-scores scores_v4_b.bin --threads 4
```

### 3. Train v4 Model A & Model B From Scratch

```bash
# Model A (3layer_v4, 29,024 clauses, seed 42)
./dttm --arch 3layer_v4 --epochs 3 --start-epoch 1 --aug 1 --aug-shift 3 --jitter 1 --cutout 6 --tta 2 --threads 4 --seed 42 --save dttm_v4_a.ckpt
./dttm --arch 3layer_v4 --load dttm_v4_a.ckpt --save dttm_v4_a.ckpt --reset-swa 1 --epochs 4 --start-epoch 4 --aug 1 --aug-shift 2 --jitter 1 --cutout 4 --tta 2 --threads 4 --seed 42
./dttm --arch 3layer_v4 --load dttm_v4_a.ckpt --save dttm_v4_a_best.ckpt --reset-swa 1 --joint-refine 1 --w-max 1024 --jt-margin 7000 --p-den 2 --epochs 6 --start-epoch 1 --aug 1 --aug-shift 2 --jitter 1 --cutout 4 --tta 10 --save-scores scores_v4_a.bin --threads 4 --seed 42

# Model B (2layer_wide_v4, 28,768 clauses, seed 137)
./dttm --arch 2layer_wide_v4 --epochs 3 --start-epoch 1 --aug 1 --aug-shift 3 --jitter 1 --cutout 6 --tta 2 --threads 4 --seed 137 --save dttm_v4_b.ckpt
./dttm --arch 2layer_wide_v4 --load dttm_v4_b.ckpt --save dttm_v4_b.ckpt --reset-swa 1 --epochs 4 --start-epoch 4 --aug 1 --aug-shift 2 --jitter 1 --cutout 4 --tta 2 --threads 4 --seed 137
./dttm --arch 2layer_wide_v4 --load dttm_v4_b.ckpt --save dttm_v4_b_best.ckpt --reset-swa 1 --joint-refine 1 --w-max 1024 --jt-margin 7500 --p-den 2 --epochs 6 --start-epoch 1 --aug 1 --aug-shift 2 --jitter 1 --cutout 4 --tta 10 --save-scores scores_v4_b.bin --threads 4 --seed 137
```
