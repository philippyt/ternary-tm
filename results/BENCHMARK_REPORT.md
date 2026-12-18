# Unified Ternary Tsetlin Machine — Full Benchmark Report

- **Engine:** `unified_tm` (`UnifiedVisionTM` Dual-View 60/40 + Bit-Exact Harley-Seal CSA for vision; `SparseFuzzyTM` inverted-index for sparse text/tabular)
- **Hardware:** `AMD Ryzen 7 9800X3D 8-Core Processor` (`8` threads, `/arch:AVX2`, 100% pure integer)
- **Git Hash:** `5c896d8`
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

## 2. Efficiency & Footprint

| Dataset | Clauses (K) | Avg Lits / Clause | Train TA (MB) | Stripped Size (MB) | Stripped Bits | Peak RAM (MB) | Train Time (s) | s / Epoch | Inf 1× (img/s, ms) | Inf TTA (img/s, ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST | 28,000 | 43.4 ± 0.1 | 18.49 | 5.22 ± 0.01 | 43,752,581 | 235.4 ± 0.3 | 233.9 ± 14.9 | 11.70 ± 0.75 | 4665 (0.21 ms) | 509 (1.97 ms) |
| Kuzushiji-MNIST | 28,000 | 46.9 ± 0.0 | 18.49 | 5.40 ± 0.00 | 45,284,469 | 234.4 ± 0.6 | 263.6 ± 28.9 | 13.18 ± 1.44 | 4268 (0.24 ms) | 501 (2.00 ms) |
| Fashion-MNIST | 28,000 | 47.6 ± 0.0 | 18.49 | 5.44 ± 0.00 | 45,614,384 | 227.6 ± 4.9 | 346.0 ± 33.2 | 14.42 ± 1.38 | 4787 (0.21 ms) | 471 (2.12 ms) |

## 3. Inside the Model (Sparsity, Kleene-0 Unknown Rate, LOO Ablation & Abstention)

| Dataset | Active Clauses / Img (% of K) | Kleene-0 Rate (%) | View LOO Drop (V0 / V1) | Top Head LOO Drops | Acc @ 10% Abst. | Acc @ 20% Abst. | Acc @ 30% Abst. |
|---|---:|---:|---|---|---:|---:|---:|
| MNIST | 6530 (23.3%) | 46.5% | V0: +0.12% / V1: +0.12% | mid:+0.03%, hires2:+0.02%, coarse:+0.02% | 100.00 ± 0.00% | 100.00 ± 0.00% | 100.00 ± 0.00% |
| Kuzushiji-MNIST | 5656 (20.2%) | 41.0% | V0: +2.08% / V1: +0.26% | coarse:+0.39%, pyr:+0.21%, mid:+0.20% | 99.43 ± 0.03% | 99.76 ± 0.01% | 99.86 ± 0.01% |
| Fashion-MNIST | 6251 (22.3%) | 40.8% | V0: +5.11% / V1: +8.22% | hires:+2.12%, coarse:+1.26%, mid:+1.25% | 95.29 ± 0.16% | 97.60 ± 0.14% | 98.77 ± 0.07% |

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
