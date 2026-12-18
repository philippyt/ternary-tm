# Unified Ternary Tsetlin Machine — Full Benchmark Report

- **Engine:** `unified_tm` (`UnifiedVisionTM` Dual-View 60/40 + Bit-Exact Harley-Seal CSA for vision; `SparseFuzzyTM` inverted-index for sparse text/tabular)
- **Hardware:** `AMD Ryzen 7 9800X3D 8-Core Processor` (`8` threads, `/arch:AVX2`, 100% pure integer)
- **Git Hash:** `2922c64`
- **Protocol:** 3 fixed seeds (`42, 101, 202`), held-out validation split, test evaluated once at pre-fixed final round (zero peak picking). All raw logs/scores in `results/raw/`, figures in `results/plots/`.

## 0. Bit-Exact Reproducibility Verification

| Smoke Test | Bit-Exact Across 2 Runs | Checkpoint SHA-256 | Scores SHA-256 |
|---|---|---|---|
| `vision_mnist_2ep` | **PASS** | `cc78539151f790ce...` | `7d24c0bfa13417b7...` |
| `sparse_amazon_2ep` | **PASS** | `fe2456a479b28da3...` | `5872e83e68360593...` |

## 1. Accuracy (Mean ± Std over 3 Seeds; Validation & Test Separate)

| Dataset | Model | Val 1× Top-1 (%) | Val TTA Top-1 (%) | Test 1× Top-1 (%) | Test TTA Top-1 (%) | Test Top-2 (%) | Test Top-5 (%) | Test Macro-F1 (%) | Per-Class Min/Max (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST | `Dual-View CSA` | 99.47 ± 0.01 | 99.49 ± 0.02 | 99.30 ± 0.02 | **99.36 ± 0.03** | 99.92 ± 0.02 | 100.00 ± 0.00 | 99.35 ± 0.03 | 98.3 / 99.8 |
| Kuzushiji-MNIST | `Dual-View CSA` | 99.15 ± 0.04 | 99.21 ± 0.01 | 96.29 ± 0.06 | **96.43 ± 0.04** | 98.29 ± 0.04 | 99.49 ± 0.02 | 96.42 ± 0.04 | 88.7 / 99.1 |
| Fashion-MNIST | `Dual-View CSA` | 91.67 ± 0.16 | 91.71 ± 0.17 | 91.19 ± 0.07 | **91.25 ± 0.10** | 97.66 ± 0.02 | 99.82 ± 0.02 | 91.12 ± 0.12 | 67.3 / 99.1 |
| IMDb Sentiment | `SparseFuzzyTM` | 91.35 ± 0.63 | — | 89.28 ± 0.10 | **89.28 ± 0.10** | 100.00 ± 0.00 | 100.00 ± 0.00 | 89.28 ± 0.10 | 88.8 / 89.7 |
| Amazon Sales (20% Train Noise, Clean Test) | `SparseFuzzyTM` | 81.63 ± 0.33 | — | 98.32 ± 0.23 | **98.32 ± 0.23** | 99.45 ± 0.10 | 100.00 ± 0.00 | 63.24 ± 2.03 | 0.0 / 99.4 |
| Amazon Sales (20% Train+Test Noise, FPTM Protocol) | `SparseFuzzyTM` | 82.50 ± 0.64 | — | 83.01 ± 0.40 | **83.01 ± 0.40** | 87.84 ± 0.20 | 100.00 ± 0.00 | 41.32 ± 0.97 | 2.5 / 97.2 |
| CIFAR-10 | `Dual-View CSA` | 80.93 ± 0.36 | 82.55 ± 0.23 | 79.90 ± 0.37 | **81.75 ± 0.13** | 92.21 ± 0.10 | 98.71 ± 0.04 | 81.51 ± 0.14 | 62.4 / 92.9 |

## 2. Efficiency & Footprint

| Dataset | Clauses (K) | Avg Lits / Clause | Train TA (MB) | Stripped Size (MB) | Stripped Bits | Peak RAM (MB) | Train Time (s) | s / Epoch | Inf 1× (img/s, ms) | Inf TTA (img/s, ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST | 28,000 | 43.4 ± 0.1 | 18.49 | 5.22 ± 0.01 | 43,752,581 | 235.4 ± 0.3 | 233.9 ± 14.9 | 11.70 ± 0.75 | 4665 (0.21 ms) | 509 (1.97 ms) |
| Kuzushiji-MNIST | 28,000 | 46.9 ± 0.0 | 18.49 | 5.40 ± 0.00 | 45,284,469 | 234.4 ± 0.6 | 263.6 ± 28.9 | 13.18 ± 1.44 | 4268 (0.24 ms) | 501 (2.00 ms) |
| Fashion-MNIST | 28,000 | 47.6 ± 0.0 | 18.49 | 5.44 ± 0.00 | 45,614,384 | 227.6 ± 4.9 | 346.0 ± 33.2 | 14.42 ± 1.38 | 4787 (0.21 ms) | 471 (2.12 ms) |
| IMDb Sentiment | 1,000 | 67.6 ± 0.4 | 62.50 | 0.20 ± 0.00 | 1,654,264 | 107.1 ± 0.1 | 18.5 ± 1.3 | 0.92 ± 0.07 | 1410734 (0.00 ms) | — |
| Amazon Sales (20% Train Noise, Clean Test) | 400 | 56.1 ± 0.6 | 1.05 | 0.07 ± 0.00 | 560,504 | 6.9 ± 0.0 | 0.3 ± 0.0 | 0.01 ± 0.00 | 7004821 (0.00 ms) | — |
| Amazon Sales (20% Train+Test Noise, FPTM Protocol) | 400 | 55.7 ± 0.4 | 1.05 | 0.07 ± 0.00 | 557,272 | 6.9 ± 0.0 | 0.3 ± 0.0 | 0.01 ± 0.00 | 8068676 (0.00 ms) | — |
| CIFAR-10 | 56,000 | 50.2 ± 0.0 | 53.35 | 11.16 ± 0.00 | 93,583,221 | 541.6 ± 0.5 | 777.8 ± 113.4 | 22.88 ± 3.33 | 2362 (0.43 ms) | 172 (5.87 ms) |

## 3. Inside the Model (Sparsity, Kleene-0 Unknown Rate, LOO Ablation & Abstention)

| Dataset | Active Clauses / Img (% of K) | Kleene-0 Rate (%) | View LOO Drop (V0 / V1) | Top Head LOO Drops | Acc @ 10% Abst. | Acc @ 20% Abst. | Acc @ 30% Abst. |
|---|---:|---:|---|---|---:|---:|---:|
| MNIST | 6530 (23.3%) | 46.5% | V0: +0.12% / V1: +0.12% | mid:+0.03%, hires2:+0.02%, coarse:+0.02% | 100.00 ± 0.00% | 100.00 ± 0.00% | 100.00 ± 0.00% |
| Kuzushiji-MNIST | 5656 (20.2%) | 41.0% | V0: +2.08% / V1: +0.26% | coarse:+0.39%, pyr:+0.21%, mid:+0.20% | 99.43 ± 0.03% | 99.76 ± 0.01% | 99.86 ± 0.01% |
| Fashion-MNIST | 6251 (22.3%) | 40.8% | V0: +5.11% / V1: +8.22% | hires:+2.12%, coarse:+1.26%, mid:+1.25% | 95.29 ± 0.16% | 97.60 ± 0.14% | 98.77 ± 0.07% |
| IMDb Sentiment | 346 (34.6%) | 99.7% | Single Sparse | avg_nnz=179.3 | 92.64 ± 0.11% | 95.04 ± 0.12% | 96.59 ± 0.14% |
| Amazon Sales (20% Train Noise, Clean Test) | 50 (12.5%) | 99.9% | Single Sparse | avg_nnz=3.0 | 99.84 ± 0.03% | 99.93 ± 0.10% | 100.00 ± 0.00% |
| Amazon Sales (20% Train+Test Noise, FPTM Protocol) | 49 (12.2%) | 99.9% | Single Sparse | avg_nnz=3.0 | 87.62 ± 0.21% | 90.23 ± 0.20% | 91.60 ± 0.32% |
| CIFAR-10 | 7717 (13.8%) | 48.9% | V0: +10.13% / V1: +3.15% | hires:+9.25%, mid:+2.69%, coarse:+1.32% | 86.04 ± 0.28% | 90.02 ± 0.19% | 93.30 ± 0.04% |

## 4. Reproducibility Ledger (Git Hash, Seeds, Model SHA-256, Full Config)

| Dataset | Seed | Git Hash | Val 1× / TTA (%) | Test 1× / TTA (%) | Checkpoint SHA-256 (prefix) | Config |
|---|---:|---|---:|---:|---|---|
| MNIST | 42 | `1065097` | 99.48 / 99.50 | 99.28 / 99.32 | `8f299c1cbae617fc` | `--preset small --clauses 28000 --view 2 --k5 1 --batch 32 --T 5200 --jt-margin 20800 --S 128 --max-inc 40 --drop-den 4 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --flip 0 --max-shift 1 --max-deg 6 --jitter 0 --cutout 4 --epochs 14 --jr-epochs 6 --tta 9` |
| MNIST | 101 | `1065097` | 99.48 / 99.52 | 99.32 / 99.39 | `72d498257850e32f` | `--preset small --clauses 28000 --view 2 --k5 1 --batch 32 --T 5200 --jt-margin 20800 --S 128 --max-inc 40 --drop-den 4 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --flip 0 --max-shift 1 --max-deg 6 --jitter 0 --cutout 4 --epochs 14 --jr-epochs 6 --tta 9` |
| MNIST | 202 | `1065097` | 99.46 / 99.46 | 99.31 / 99.37 | `58087ddd60ceca46` | `--preset small --clauses 28000 --view 2 --k5 1 --batch 32 --T 5200 --jt-margin 20800 --S 128 --max-inc 40 --drop-den 4 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --flip 0 --max-shift 1 --max-deg 6 --jitter 0 --cutout 4 --epochs 14 --jr-epochs 6 --tta 9` |
| Kuzushiji-MNIST | 42 | `bcec0c5` | 99.12 / 99.20 | 96.21 / 96.49 | `08ad174072fba645` | `--preset small --clauses 28000 --view 2 --k5 1 --batch 32 --T 5200 --jt-margin 20800 --S 128 --max-inc 40 --drop-den 4 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --flip 0 --max-shift 1 --max-deg 6 --jitter 0 --cutout 4 --epochs 14 --jr-epochs 6 --tta 9` |
| Kuzushiji-MNIST | 101 | `bcec0c5` | 99.12 / 99.22 | 96.33 / 96.39 | `3512a771c422827b` | `--preset small --clauses 28000 --view 2 --k5 1 --batch 32 --T 5200 --jt-margin 20800 --S 128 --max-inc 40 --drop-den 4 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --flip 0 --max-shift 1 --max-deg 6 --jitter 0 --cutout 4 --epochs 14 --jr-epochs 6 --tta 9` |
| Kuzushiji-MNIST | 202 | `bcec0c5` | 99.20 / 99.22 | 96.33 / 96.41 | `d6d36f3763751aee` | `--preset small --clauses 28000 --view 2 --k5 1 --batch 32 --T 5200 --jt-margin 20800 --S 128 --max-inc 40 --drop-den 4 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --flip 0 --max-shift 1 --max-deg 6 --jitter 0 --cutout 4 --epochs 14 --jr-epochs 6 --tta 9` |
| Fashion-MNIST | 42 | `5c896d8` | 91.70 / 91.58 | 91.14 / 91.34 | `1daa517b38c252ac` | `--preset small --clauses 28000 --view 2 --k5 1 --batch 32 --T 5200 --jt-margin 20800 --S 128 --max-inc 40 --drop-den 4 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --flip 1 --max-shift 2 --max-deg 6 --jitter 0 --cutout 4 --epochs 16 --jr-epochs 8 --tta 10` |
| Fashion-MNIST | 101 | `5c896d8` | 91.84 / 91.94 | 91.14 / 91.11 | `0437cc0a1ce27696` | `--preset small --clauses 28000 --view 2 --k5 1 --batch 32 --T 5200 --jt-margin 20800 --S 128 --max-inc 40 --drop-den 4 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --flip 1 --max-shift 2 --max-deg 6 --jitter 0 --cutout 4 --epochs 16 --jr-epochs 8 --tta 10` |
| Fashion-MNIST | 202 | `5c896d8` | 91.46 / 91.60 | 91.28 / 91.30 | `300f836c68d561f1` | `--preset small --clauses 28000 --view 2 --k5 1 --batch 32 --T 5200 --jt-margin 20800 --S 128 --max-inc 40 --drop-den 4 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --flip 1 --max-shift 2 --max-deg 6 --jitter 0 --cutout 4 --epochs 16 --jr-epochs 8 --tta 10` |
| IMDb Sentiment | 42 | `1a1a039` | 90.48 / — | 89.34 / — | `84b08fe860796d8b` | `--clauses 1000 --T 400 --S 32 --max-inc 1500 --grade-cap 64 --min-match 1 --drop-den 4 --fdrop-den 4 --w-max 128 --epochs 16 --jr-epochs 4` |
| IMDb Sentiment | 101 | `1a1a039` | 91.60 / — | 89.36 / — | `8f4fd480b0a9a843` | `--clauses 1000 --T 400 --S 32 --max-inc 1500 --grade-cap 64 --min-match 1 --drop-den 4 --fdrop-den 4 --w-max 128 --epochs 16 --jr-epochs 4` |
| IMDb Sentiment | 202 | `1a1a039` | 91.96 / — | 89.14 / — | `3ec5581f9207bc08` | `--clauses 1000 --T 400 --S 32 --max-inc 1500 --grade-cap 64 --min-match 1 --drop-den 4 --fdrop-den 4 --w-max 128 --epochs 16 --jr-epochs 4` |
| Amazon Sales (20% Train Noise, Clean Test) | 42 | `1a1a039` | 81.20 / — | 98.01 / — | `f1a09f9b401e095a` | `--clauses 400 --T 200 --S 32 --max-inc 200 --grade-cap 16 --min-match 1 --drop-den 4 --fdrop-den 8 --w-max 128 --epochs 16 --jr-epochs 4` |
| Amazon Sales (20% Train Noise, Clean Test) | 101 | `1a1a039` | 82.00 / — | 98.55 / — | `97c571ef01de9710` | `--clauses 400 --T 200 --S 32 --max-inc 200 --grade-cap 16 --min-match 1 --drop-den 4 --fdrop-den 8 --w-max 128 --epochs 16 --jr-epochs 4` |
| Amazon Sales (20% Train Noise, Clean Test) | 202 | `1a1a039` | 81.70 / — | 98.39 / — | `d135950894298ddd` | `--clauses 400 --T 200 --S 32 --max-inc 200 --grade-cap 16 --min-match 1 --drop-den 4 --fdrop-den 8 --w-max 128 --epochs 16 --jr-epochs 4` |
| Amazon Sales (20% Train+Test Noise, FPTM Protocol) | 42 | `1a1a039` | 82.00 / — | 82.46 / — | `1b6217bc96f3b9ca` | `--clauses 400 --T 200 --S 32 --max-inc 200 --grade-cap 16 --min-match 1 --drop-den 4 --fdrop-den 8 --w-max 128 --epochs 16 --jr-epochs 4` |
| Amazon Sales (20% Train+Test Noise, FPTM Protocol) | 101 | `1a1a039` | 83.40 / — | 83.14 / — | `e3ff5a94d589d127` | `--clauses 400 --T 200 --S 32 --max-inc 200 --grade-cap 16 --min-match 1 --drop-den 4 --fdrop-den 8 --w-max 128 --epochs 16 --jr-epochs 4` |
| Amazon Sales (20% Train+Test Noise, FPTM Protocol) | 202 | `1a1a039` | 82.10 / — | 83.42 / — | `9053173b4bf07111` | `--clauses 400 --T 200 --S 32 --max-inc 200 --grade-cap 16 --min-match 1 --drop-den 4 --fdrop-den 8 --w-max 128 --epochs 16 --jr-epochs 4` |
| CIFAR-10 | 42 | `f3f8048` | 81.44 / 82.88 | 79.69 / 81.63 | `41368b25b133f602` | `--preset small --clauses 56000 --view 2 --k5 1 --batch 32 --T 10400 --jt-margin 41600 --S 128 --max-inc 40 --drop-den 4 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --flip 1 --max-shift 2 --max-deg 6 --jitter 1 --cutout 6 --epochs 22 --jr-epochs 12 --tta 14` |
| CIFAR-10 | 101 | `f3f8048` | 80.64 / 82.42 | 79.60 / 81.69 | `f78a1b2c5467b3cd` | `--preset small --clauses 56000 --view 2 --k5 1 --batch 32 --T 10400 --jt-margin 41600 --S 128 --max-inc 40 --drop-den 4 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --flip 1 --max-shift 2 --max-deg 6 --jitter 1 --cutout 6 --epochs 22 --jr-epochs 12 --tta 14` |
| CIFAR-10 | 202 | `f3f8048` | 80.72 / 82.36 | 80.42 / 81.94 | `e143bf2799fe45eb` | `--preset small --clauses 56000 --view 2 --k5 1 --batch 32 --T 10400 --jt-margin 41600 --S 128 --max-inc 40 --drop-den 4 --comb-tr-ep 5 --comb-tr-pct 75 --comb-tr-mult 5 --w-max-jr 512 --jr-swa-mode 1 --jr-drop-den 8 --flip 1 --max-shift 2 --max-deg 6 --jitter 1 --cutout 6 --epochs 22 --jr-epochs 12 --tta 14` |

## 5. CIFAR-10 Scaling (Clauses & Training Fraction, Seed 42)

| Sweep | Setting | Val 1× / TTA (%) | Test 1× / TTA (%) | Stripped (MB) | Train Time (s) |
|---|---|---:|---:|---:|---:|
| Clauses (K) | K = 7,000 | 76.06 / 78.70 | 74.23 / 77.47 | 1.40 | 143.7 |
| Clauses (K) | K = 14,000 | 77.62 / 80.22 | 77.32 / 79.48 | 2.80 | 381.7 |
| Clauses (K) | K = 28,000 | 78.72 / 80.84 | 78.62 / 80.33 | 5.59 | 411.7 |
| Clauses (K) | K = 56,000 | 81.44 / 82.88 | 79.69 / 81.63 | 11.16 | 852.9 |
| Train Data (K=28k) | 10% (4,500 imgs) | 69.30 / 70.66 | 69.12 / 70.58 | 5.23 | 35.1 |
| Train Data (K=28k) | 25% (11,250 imgs) | 74.78 / 76.28 | 74.02 / 75.76 | 5.39 | 90.5 |
| Train Data (K=28k) | 50% (22,500 imgs) | 77.16 / 79.50 | 76.26 / 78.87 | 5.50 | 184.3 |
| Train Data (K=28k) | 100% (45,000 imgs) | 78.72 / 80.84 | 78.62 / 80.33 | 5.59 | 411.7 |

## 6. Out-of-Distribution Robustness (CIFAR-10.1 & CIFAR-10-C)

- **CIFAR-10.1 (v6, 2,000 images):** `1× = 66.82 ± 0.37%` (drop vs CIFAR-10 test: `13.09 ± 0.18%`), `14× TTA = 68.23 ± 0.30%` (drop: `13.52 ± 0.18%`).
- **CIFAR-10-C (mean across all 13 corruptions × 5 severities, 3 seeds):** `1× = 67.69%` (drop vs clean `1×`: `-12.21%`).

| Corruption | Sev 1 (%) | Sev 2 (%) | Sev 3 (%) | Sev 4 (%) | Sev 5 (%) | Mean (%) |
|---|---:|---:|---:|---:|---:|---:|
| `brightness` | 79.85 | 79.36 | 78.19 | 77.19 | 74.07 | **77.73** |
| `contrast` | 79.25 | 71.57 | 63.12 | 49.54 | 25.37 | **57.77** |
| `defocus_blur` | 80.24 | 80.41 | 79.73 | 78.68 | 74.99 | **78.81** |
| `elastic_transform` | 76.87 | 77.69 | 77.39 | 76.19 | 73.67 | **76.36** |
| `fog` | 79.46 | 74.71 | 67.92 | 58.33 | 40.50 | **64.18** |
| `frost` | 76.90 | 72.95 | 68.50 | 68.15 | 64.75 | **70.25** |
| `gaussian_noise` | 67.26 | 59.30 | 53.02 | 49.96 | 47.52 | **55.41** |
| `glass_blur` | 69.54 | 70.26 | 72.61 | 61.74 | 64.02 | **67.64** |
| `impulse_noise` | 71.16 | 58.29 | 46.76 | 34.06 | 28.92 | **47.84** |
| `motion_blur` | 79.24 | 77.04 | 73.93 | 74.06 | 70.02 | **74.86** |
| `shot_noise` | 71.85 | 67.23 | 57.78 | 54.65 | 49.01 | **60.10** |
| `snow` | 77.66 | 72.29 | 71.67 | 68.21 | 66.26 | **71.22** |
| `zoom_blur` | 79.39 | 79.16 | 78.32 | 77.28 | 75.14 | **77.86** |

## 7. Per-Class Accuracy Breakdown (Test Set, Mean Over 3 Seeds)

### MNIST
| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 99.73% | 99.82% | 99.52% | 99.63% | 99.42% | 99.37% | 99.16% | 99.19% | 99.35% | 98.35% |

### Kuzushiji-MNIST
| o | ki | su | tsu | na | ha | ma | ya | re | wo |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 97.70% | 95.03% | 88.67% | 98.43% | 94.27% | 95.53% | 98.87% | 98.40% | 99.10% | 98.30% |

### Fashion-MNIST
| T-shirt | Trouser | Pullover | Dress | Coat | Sandal | Shirt | Sneaker | Bag | Boot |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 86.87% | 98.30% | 88.63% | 93.90% | 87.87% | 98.10% | 67.33% | 97.27% | 99.13% | 95.10% |

### IMDb Sentiment
| Neg | Pos |
|---:|---:|
| 89.58% | 88.99% |

### Amazon Sales (20% Train Noise, Clean Test)
| 1-star | 2-star | 3-star | 4-star | 5-star |
|---:|---:|---:|---:|---:|
| 0.00% | 84.31% | 96.76% | 99.00% | 52.38% |

### Amazon Sales (20% Train+Test Noise, FPTM Protocol)
| 1-star | 2-star | 3-star | 4-star | 5-star |
|---:|---:|---:|---:|---:|
| 2.45% | 10.91% | 83.33% | 97.22% | 6.90% |

### CIFAR-10
| plane | car | bird | cat | deer | dog | frog | horse | ship | truck |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 84.97% | 92.60% | 70.73% | 62.43% | 77.17% | 69.93% | 92.53% | 85.60% | 90.37% | 91.20% |
