# unified_tm

Header-only C++17 library (`namespace ttm`) and CLI for ternary Tsetlin machines.

## 2-Layer Ternary Architecture

![2-layer ternary architecture](architecture.svg)

## Layout

- `include/ttm/` - core library headers (`ClauseBank`, `ConvHead`, `PyramidHead`, `VisionTM`, `StackedVisionTM`, `SparseTM`, feature encoders, whitening, datasets)
- `src/cli.cpp` - command-line runner (`stacked_vision`, `vision`, `text`)
- `tests/test_ttm.cpp` - unit tests
- `scripts/prepare_all_data.py` - downloads and packs datasets into `.utmi` / `.utms`
- `build.ps1` - Windows MSVC + OpenMP build script (AVX2 default, optional `-Avx512`)

## Build and Test

```powershell
powershell -ExecutionPolicy Bypass -File .\unified_tm\build.ps1
.\unified_tm\build\test_ttm.exe
```

On AVX-512 CPUs, pass `-Avx512`:

```powershell
powershell -ExecutionPolicy Bypass -File .\unified_tm\build.ps1 -Avx512
.\unified_tm\build\test_ttm.exe
```

## Prepare Datasets

```powershell
python unified_tm/scripts/prepare_all_data.py --dataset cifar10
python unified_tm/scripts/prepare_all_data.py --dataset mnist
python unified_tm/scripts/prepare_all_data.py --dataset imdb
python unified_tm/scripts/prepare_all_data.py --dataset amazon_sales
```

## Usage

2-layer stacked vision model (CIFAR-10, 98k clauses):

```powershell
.\unified_tm\build\ttm.exe --task stacked_vision `
  --train unified_tm/data/cifar10/train.utmi `
  --test unified_tm/data/cifar10/test.utmi `
  --val-split 5000 --threads 8 --seed 42
```

1-layer vision model (MNIST / K-MNIST / Fashion-MNIST / CIFAR-10):

```powershell
.\unified_tm\build\ttm.exe --task vision `
  --train unified_tm/data/mnist/train.utmi `
  --test unified_tm/data/mnist/test.utmi `
  --val-split 5000 --clauses 28000 --T 4000 --epochs 16 --refine-epochs 6 --tta 9
```

Sparse text / tabular model (IMDb / Amazon Sales):

```powershell
.\unified_tm\build\ttm.exe --task text `
  --train unified_tm/data/imdb/train.utms `
  --test unified_tm/data/imdb/test.utms `
  --val-split 2500 --clauses 1000 --T 200 --epochs 15 --refine-epochs 5
```

## Results

| Dataset | Model | Clauses | Stripped Size | Test | Test TTA |
|---|---|---:|---:|---:|---:|
| CIFAR-10 | `StackedVisionTM` | 98k | 19.52 MB | 83.15% | 84.25% (14x) |
| CIFAR-10 | `VisionTM` | 56k | 10.75 MB | 81.04% | 82.14% (14x) |
| MNIST | `VisionTM` | 28k | 4.80 MB | 99.30% | 99.36% (9x) |
| K-MNIST | `VisionTM` | 28k | 4.80 MB | 96.29% | 96.43% (9x) |
| Fashion-MNIST | `VisionTM` | 56k | 10.93 MB | 91.96% | 92.64% (9x) |
| IMDb | `SparseTM` | 1,000 | 0.20 MB | 89.28% | - |
| Amazon Sales (20% noise) | `SparseTM` | 400 | 0.07 MB | 98.32% | - |

## License

MIT
