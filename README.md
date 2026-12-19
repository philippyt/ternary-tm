# Ternary Tsetlin Machine (`unified_tm`)

> **Active Engine:** All current development, pure-TM 2-layer models, ablations, and benchmarks live in **[`unified_tm/`](unified_tm/README.md)** (with the full chronological experiment log in **[`experiments.md`](experiments.md)**). The legacy v1–v6 CIFAR-10 prototype (`src/`) is preserved below for historical reference.

## Current Verified Highlights (`unified_tm/`)

- **Pure-Integer Kleene Ternary TM (`{-1, 0=⊥, +1}`):** Signed 1-TA per feature (`0.5×` TA RAM vs classic 2-TA), bit-exact Harley-Seal CSA evaluation, Combined-Vote TR, and stochastic `±1` pure-Tsetlin JR (`--jr-tm 1`, zero k-means/PCA/backprop in the main path).
- **CIFAR-10 2-Layer Pure-TM (`98k PureGreedy2TM`, `19.48 MB` stripped, Seed 42, trained on 45k / 5k val, pre-fixed final round Ep 36):**
  - **Untouched 10k Test:** **`82.53%` `1×` / `84.03%` `14×` TTA** (train-only centred; raw: `82.10%` `1×` / `83.25%` `14×`)
  - **Held-out 5k Val:** `83.46%` `1×` / `84.98%` `14×` TTA (raw: `82.90%` `1×` / `84.32%` `14×`)
  - Equal-size 2-layer win (`28k`, `5.58 MB`): **`80.68% / 82.94%`** val vs `78.96% / 80.90%` 1-layer baseline (`+1.72% / +2.04%`).
- **Binary vs Ternary Kleene Ablation (`K=14k` Dual-View, CIFAR-10 Val 5k, Seed 42):**
  - Classic Binary 2-TA CoTM (`S/T`-tuned, `26.12 MB` TA): `66.54%` `1×` / `69.80%` `14×` (lossless 2-bit `128ch`, `52.09 MB` TA: `64.92% / 68.82%`)
  - Lossless 2-bit Binary (`128ch` `[is_pos, is_neg]`) + Signed 1-TA + Graded CSA (`26.05 MB` TA): `75.66%` `1×` / `77.26%` `14×` (`297.5s`)
  - **Full Ternary Kleene TM (`64ch` `{-1, ⊥, +1}`, `13.06 MB` TA):** **`77.62%` `1×` / `79.26%` `14×`** (`210.5s`) — **`+11.08% / +9.46%`** over tuned Classic 2-TA (`0.5×` TA RAM), and **`+1.96% / +2.00%`** (`+6.86%` pre-JR) from Kleene `⊥` semantics alone over lossless 2-bit graded (`2×` less TA RAM, `1.41×` faster).
- **Quick Start:** See [`unified_tm/README.md`](unified_tm/README.md) for build steps, exact CLI commands (including running seeds `101` & `202` for 3-seed confirmation), source layout, pitfalls, and next steps.

---

## Legacy Archive: Deep Ternary Tsetlin Machine (DTTM v1–v6, `src/`)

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
| **v5** | `3layer_v5` (`73.63%`) + `2layer_wide_v5` (`73.49%`) + `specialist_v5` (`73.39%`) (96ch L0 with Hessian/ear-apex/thermometers, 8-bin Spatial Pyramid = 196k–203k features, direct `32×32` `HiRes32Head`, 25% native Drop-Clause, Hard-Margin Specialist, 14× Zoom TTA) | `73.63%` | `75.51%` (v5 3-model)<br>`75.80%` (v5+v4 5-model) |
| **v6 (in progress)** | **Orthogonal Representation Composite:** **`hog_v6` (`73.78%` solo — 32ch pure-integer HOG, zero color!, 34,768 clauses / 244k features)** + `edge_v6` (`68.93%` — 32ch Canny NMS + Adaptive/Otsu); plus `hog_color_v6` (64ch), `shog_v6` (48ch signed `0–360°` + chromatic HOG), pooled `color_v6` (48ch), and `--pair` Binary Pairwise Arbiters ready in `src/` | **`73.78%`** | **`79.14%`** (`v5_c + v6_hog`, 2 models!)<br>`79.12%` (`v5_a+b + v6_hog`)<br>`78.92%` (`v5_a+b+c + v6_hog`) |

### Per-Class Accuracy (`79.14%` Span-Balanced Pure-Integer Composite — Top-2 `90.85%` | Top-3 `95.61%`)

| Class | v5 Model A (`73.63%`) | v5 Specialist C (`73.39%`) | v6 HOG (`73.78%`, zero color!) | v6 Edge (`68.93%`) | **v5_c + v6_hog (`79.14%`)** | v5_a+b+c + v6_hog (`78.92%`) |
|---|---:|---:|---:|---:|---:|---:|
| `automobile` | 85.8% | 86.5% | 88.7% | 81.6% | **91.0%** | 90.8% |
| `ship` | 83.1% | 83.3% | 84.5% | 78.8% | **88.7%** | 87.7% |
| `truck` | 80.9% | 80.5% | 84.7% | 81.4% | **86.3%** | 85.7% |
| `frog` | 81.8% | 80.3% | 79.3% | 77.7% | **85.4%** | 86.0% |
| `airplane` | 77.5% | 77.9% | 78.7% | 72.6% | **84.2%** | 83.9% |
| `horse` | 75.0% | 76.7% | 73.7% | 72.0% | **81.0%** | 79.5% |
| `dog` | 70.1% | 66.3% | 67.9% | 66.0% | **74.0%** | 74.8% |
| `deer` | 66.3% | 66.0% | 67.4% | 59.3% | **73.3%** | 72.0% |
| `bird` | 58.8% | 56.8% | 58.4% | 50.8% | **63.9%** | 65.5% |
| `cat` | 57.0% | 59.9% | 54.5% | 49.1% | **63.6%** | 63.3% |

## Repository Contents

- `src/` — Complete C++17 / AVX2 / OpenMP DTTM v6 engine:
  - `vision_ternary.hpp`: Pure-integer multi-modality Layer 0 front-ends:
    - `FULL_96` (v5): 96ch hybrid LTP, Sobel, 5×5 gradients, Hessian curvature & apex detectors, 4-level thermometers, color opponents, spatial layout.
    - `HOG_SHAPE` (`hog32`, 32ch): Color-invariant pure-integer 8-orientation HOG (`4×4` & `8×8` integral-image cells, integer tangent boundaries) + geometric curvature — **73.78% solo**.
    - `EDGE_ADAPTIVE` (`edge32`, 32ch): Pure-integer 1px Canny-like NMS contours + hysteresis + multi-scale `3×3`/`7×7`/`11×11` Adaptive Gaussian/Mean + exact integer Otsu thresholding — **68.93% solo**.
    - `HOG_COLOR` (`hogcol64`, 64ch): Joint 32ch HOG + 32ch `4×4`/`8×8` pooled color-opponent & center-surround histograms (ready to train).
    - `SIGNED_HOG` (`shog48`, 48ch): Signed `0°–360°` multi-scale HOG (`3×3`/`6×6`/`12×12`) + chromatic-gradient HOG (`R−G`, `B−Y`) + `6×6` regional color (ready to train).
    - `COLOR_THERM` (`color48`, 48ch): Multi-scale `4×4`/`8×8` pooled color thermometers, chromatic center-surround, local RGB texture variance, and Otsu silhouettes (ready to train).
  - `y_automaton.hpp`: 3-way ternary Y-automaton, Graded Kleene Clipped-ReLU, 8-bin Spatial Pyramid AVX2 evaluator (`[TL, TR, BL, BR, Top, Mid, Bot, Global]`), SplitMix64 native Drop-Clause, and 32-byte AVX2 SIMD Type I/II feedback with Deterministic Type Ia & High-`S=128` geometric skip.
  - `conv_tm_layer.hpp`: Deep convolutional ternary blocks with Direct Local Quadrant-Pooled Supervised Probes + Near-Miss Target-Prop.
  - `conv_head_tm_layer.hpp` & `head_tm_layer.hpp`: 5-scale spatial pyramid heads (`HiRes32Head` `5×5 s2` directly on `32×32`, `FineHead16`, `CoarseHd8`, `Wide5x5Hd8`, `PyrFlatHd`) with 8-bin spatial pooling, Drop-Clause, cache-local clause-major weights, and exact sum-then-divide integer SWA.
  - `deep_ternary_tm.hpp`: End-to-end model, Kleene-`0` Cutout, Hard-Margin Specialist focus, Zero-Sum Crammer-Singer Joint Margin Refinement, 14-view Multi-Scale Pure-Int Zoom TTA, and binary checkpointing.
  - `cifar10.hpp`: CIFAR-10 binary loader, pure-integer augmentation (flip, shift, brightness/contrast jitter), and pure-integer fixed-point bilinear zoom (`zoom_image`).
  - `main.cpp`: CLI trainer, evaluator, `--pair <c0> <c1>` Binary Pairwise Arbiter mode, `--val-split`, and pure-integer `--merge-scores` + `--arbiters` composite evaluator.
- `scores_*.bin` — Exact `int32_t` CIFAR-10 test score tables (`400 KB` each) for instant pure-integer ensemble verification across v2–v6 (`scores_v6_hog.bin`, `scores_v6_edge.bin`, `scores_v5_{a,b,c}.bin`, `scores_v4_{a,b}.bin`, `scores_v3_{a,b}.bin`, `scores_v2.bin`).
- `checkpoints/*.ckpt.gz` — Gzip-compressed binary checkpoints for v6 (`dttm_v6_hog_best.ckpt.gz` `73.78%`, `dttm_v6_edge_best.ckpt.gz` `68.93%`), v5 Models A/B/C (`73.63%`, `73.49%`, `73.39%`), v4 Models A/B (`70.65%`, `70.21%`), v3 Models A/B (`66.57%`, `66.70%`), and v2 (`61.20%`). *(Note: v5 and v6 checkpoints load directly with the current `src/` binary.)*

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

### 1. Instant Pure-Integer Composite Evaluation (from saved `scores_*.bin`)

```bash
# 2-Model Orthogonal Pure-Integer Composite (v5 Specialist C + v6 Color-Invariant HOG) -> 79.14% (Top-2: 90.85%, Top-3: 95.61%)
./dttm --merge-scores scores_v5_c.bin scores_v6_hog.bin

# 3-Model Composite (v5_a + v5_b + v6_hog) -> 79.12% (Top-2: 91.03%)
./dttm --merge-scores scores_v5_a.bin scores_v5_b.bin scores_v6_hog.bin

# 4-Model Composite (v5_a + v5_b + v5_c + v6_hog) -> 78.92%
./dttm --merge-scores scores_v5_a.bin scores_v5_b.bin scores_v5_c.bin scores_v6_hog.bin
```

### 2. Re-evaluate v6 & v5 Checkpoints from Scratch (14× Multi-Scale Pure-Int Zoom TTA)

```bash
gunzip -k checkpoints/dttm_v6_hog_best.ckpt.gz checkpoints/dttm_v6_edge_best.ckpt.gz checkpoints/dttm_v5_c_best.ckpt.gz

# v6 Color-Invariant HOG Specialist (32ch, zero color) -> 73.78%
./dttm --arch hog_v6 --load checkpoints/dttm_v6_hog_best.ckpt --eval-only 1 --tta 14 --save-scores scores_v6_hog.bin --threads 4

# v6 Canny NMS + Adaptive/Otsu Edge Specialist (32ch) -> 68.93%
./dttm --arch edge_v6 --load checkpoints/dttm_v6_edge_best.ckpt --eval-only 1 --tta 14 --save-scores scores_v6_edge.bin --threads 4

# v5 Specialist C (96ch) -> 73.39%
./dttm --arch specialist_v5 --load checkpoints/dttm_v5_c_best.ckpt --eval-only 1 --tta 14 --save-scores scores_v5_c.bin --threads 4
```

### 3. Train v6 Specialists From Scratch

```bash
# Specialist 1: hog_v6 (32ch pure-integer HOG, 34,768 clauses / 244k 8-bin features, seed 601 -> 73.78%)
./dttm --arch hog_v6 --epochs 3 --start-epoch 1 --tta 1 --threads 4 --seed 601 --save dttm_v6_hog.ckpt
./dttm --arch hog_v6 --load dttm_v6_hog.ckpt --save dttm_v6_hog.ckpt --reset-swa 1 --epochs 6 --start-epoch 4 --tta 1 --threads 4 --seed 601
./dttm --arch hog_v6 --load dttm_v6_hog.ckpt --save dttm_v6_hog_best.ckpt --reset-swa 1 --joint-refine 1 --w-max 1024 --jt-margin 14000 --p-den 4 --epochs 4 --start-epoch 1 --tta 14 --save-scores scores_v6_hog.bin --threads 4 --seed 601

# Next-up v6.2 Specialists (ready in src/):
#   --arch hog_color_v6  (64ch Joint HOG + 4x4/8x8 Pooled Color-Opponent Histograms)
#   --arch shog_v6       (48ch Signed 0-360° Multi-Scale HOG + Chromatic-Gradient HOG)
#   --arch color_v6      (48ch Multi-Scale 4x4/8x8 Pooled Color Histograms + Otsu)
#   --arch arbiter_v6 --pair 3 5  (Binary Pairwise Ternary Arbiter for cat<->dog, etc.)
```
