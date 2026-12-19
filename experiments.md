# Experiments Log — Layered Whitened Ternary Tsetlin Machine (CIFAR-10 ≥ 85% Goal)

Protocol:
- All architecture and hyperparameter decisions are made strictly on **CIFAR-10 `val-split = 5000`** (`45,000` train / `5,000` val; ZCA & Layer-1 fitted ONLY on the `45,000` train split).
- Test set (`10,000` images) is reserved for final single-shot verification at a pre-fixed final round (`--final-only 1`, zero peak picking).
- Constraint: stay faithful to Tsetlin philosophy — pure integer inference, Kleene `{0, ⊥, 1}` clauses, and pure Tsetlin `±1` stochastic reward/penalty weight updates (`p = clip((T ∓ v)/(2T))`) in JR instead of margin-based perceptron updates.

---

## [2026-12-18 20:10] baseline: Dual-View CSA 1-layer (K=28k & K=56k, margin JR)

**config**
- model: `UnifiedVisionTM` Dual-View 60/40 (`V0 + V1 + k5`, bit-exact Harley-Seal CSA, old margin JR with `w_max_jr=512`, equal-weight SWA, `jr-drop=1/8`)
- dataset: CIFAR-10 `45,000` train / `5,000` val / `10,000` test
- key hyperparameters: `22 TR + 12 JR`, `S=128`, `max_inc=40`, `combTR(ep>=5, 75%, mult=5)`, `14×` TTA
- seed: 42 (plus 3-seed mean for K=56k)

**result**
- `K=28k` (seed 42): VAL `1× = 78.72%` / `14× = 80.84%` | TEST `1× = 78.62%` / `14× = 80.33%` | `5.59 MB` | `411.7s`
- `K=56k` (seed 42): VAL `1× = 81.44%` / `14× = 82.88%` | TEST `1× = 79.69%` / `14× = 81.63%` | `11.16 MB` | `852.9s`
- `K=56k` (3-seed mean): VAL `1× = 80.93 ± 0.36%` / `14× = 82.55 ± 0.23%` | TEST `1× = 79.90 ± 0.37%` / `14× = 81.75 ± 0.13%`

**notes**
Verified reference baseline from `bench_runner.py` and `bench_scaling_robustness.py` (commits `05e9396`, `9f98fcc`). Weakest classes are `cat (62.4%)`, `dog (69.9%)`, `bird (70.7%)` — high-frequency local texture + compositional part structure where ZCA-whitened ternary patches + layered part composition should help most. Next: implement pure Tsetlin `±1` stochastic JR (`--jr-tm 1`) and verify it matches or beats margin JR before building the whitened layered engine.

## [2026-12-18 21:15] replace margin JR with pure Tsetlin ±1 stochastic JR (--jr-tm 1)

**config**
- model: `UnifiedVisionTM` Dual-View 60/40 (`K=28k`, `V0 + V1 + k5`, CSA)
- dataset: CIFAR-10 `45,000` train / `5,000` val / `10,000` test
- key hyperparameters: `--jr-tm 1`, `--jt-margin 26000` (`T_jr = 5*T`), `--w-max-jr 512`, `--jr-swa-mode 1`, `--jr-drop-den 8`, `22 TR + 12 JR`
- seed: 42

**result**
- VAL `1× = 78.96%` / `14× = 80.90%` (vs margin JR `78.72% / 80.84%`)
- TEST `1× = 79.06%` / `14× = 81.02%` (vs margin JR `78.62% / 80.33%`, **`+0.69%` TTA / `+0.44%` `1×`**!)
- stripped size: `5.59 MB`, train time: `379.1s` (faster than margin JR `411.7s`)

**notes**
Pure Tsetlin stochastic `±1` weight steps triggered by exact clamped feedback `p = (T_jr ∓ v)/(2*T_jr)` cleanly BEAT legacy margin-based perceptron JR on both val and test while being faster and strictly faithful to Tsetlin philosophy. Adopted as the default JR rule for all layered whitened ternary experiments going forward.

## [2026-12-18 21:23] layered v1: ZCA 4x4 + M=128 unsupervised L1 -> 2x2 pool -> L2 (K=28k) + skip

**config**
- model: `LayeredVisionTM` (`L1: ZCA P=4, M=128, max_inc=24, mis_pen=2, pos_pct=22%, neg_pct=43%` -> `16x16x128` -> `L2: K=28k` + 21-bin skip, pure Tsetlin `±1` JR, ZERO hand-crafted HOG)
- dataset: CIFAR-10 `45,000` train / `5,000` val
- key hyperparameters: `16 TR + 10 JR-TM`, `T=5200`, `T_jr=26000`, `S=128`, `w_max_jr=512`, `jr-swa=eq`, `jr-drop=1/8`, `14×` TTA
- seed: 42

**result**
- VAL `1× = 71.48%` / `14× = 73.66%` (`tr = 57.83%` end of TR, `69.86%` end of JR)
- stripped size: `5.62 MB`, L1 fit: `1.1s`, total train time: `399.3s`

**notes**
Diagnosed strong underfitting (`tr = 57.8%` vs `68.9%` on baseline): (1) matching 24 decorrelated whitened trits with `mis_pen=2` is too brittle to 1-pixel shifts, causing most scores to be negative and `pos_pct=22%` to force false matches into `+1`; (2) compressing `32x32x3` directly through only `M=128` unsupervised coarse clusters throws away fine `32x32` spatial geometry. Next: build a dense `32x32x64` ZCA-whitened ternary encoder (data-driven `3x3` & `5x5` ZCA eigen-filters + multi-scale DC color/contrast trits, pure integer AVX2) as Layer 0, then extract graded spatial fire maps from Layer-1 local part clauses -> `2x2` ternary OR-pooling -> Layer-2 spatial composition clauses + Layer-1 skip.

## [2026-12-18 21:50] greedy2 v1: WhitenedDense 64ch (3x3:12x2 + 5x5:12x2 + DC) -> L1 (K=28k) -> L2 (190 parts, K=28k)

**config**
- model: `Greedy2LayerTM` (`WhitenedDenseEncoder` `nf3=12, nf5=12` -> `64ch` polarity-split + exact Kleene `2x2` OR-pool, ZERO HOG; `L1: K=28k`, `18 TR + 10 JR-TM`; `L2: 190` L1 parts `unk_band=3`, `K=28k`, `14 TR + 10 JR-TM`, pure Tsetlin `±1` JR)
- dataset: CIFAR-10 `45,000` train / `5,000` val
- seed: 42

**result**
- **L1 alone (`64ch` pure whitened, ZERO HOG):** VAL `1× = 74.36%` / `14× = 76.06%` (`tr = 70.44%`, `5.52 MB`, `320.7s`)
- **L2 solo:** `21.86%` (collapsed!) | **L1 + L2:** `25.20%` (collapsed!)

**notes**
Two clear findings:
1. Pure data-driven whitened Layer-0 (`nf3=12, nf5=12`, zero HOG) jumped `+2.4%` over v1 (`76.06%` vs `73.66%`) and was still climbing at Ep 28, but 24 linear PCA eigenvectors still underfit (`tr=55.2%` in TR vs `68.9%` baseline) because linear eigenvectors miss rich localized patch prototypes (Coates & Ng style ZCA dictionary).
2. Layer 2 collapsed because 40-literal L1 clauses only fire on ~1-2% of patches, leaving 98% of `pmap16` at `-1` so L2 clauses immediately learned all-negated literals and fired everywhere, drowning L1's vote.
Next: build `ZCADictionaryEncoder` (Coates & Ng style ZCA-whitened `4x4`/`6x6` patch dictionary with ternary `{-1,0,+1}` atoms, polarity-split Kleene `{+1, ⊥, -1}` channels, exact Kleene `2x2` OR-pooling, graded 21-bin Layer-1 Skip + Layer-2 CSA clauses, trained strictly with pure Tsetlin `±1` feedback).

## [2026-12-18 22:04] zcadict v1: ZCA 4x4 M=128 ternary-atoms -> 272ch Kleene 2x2 OR-pool + 21-bin skip + L2 (K=28k)

**config**
- model: `ZCADictLayeredTM` (`P=4, M=128, ternary_atoms=1 -> 272ch`, `tau_lo=128, tau_hi=320`, 21-bin graded skip + `L2 K=28k`, pure Tsetlin `±1` JR, ZERO hand-crafted HOG)
- dataset: CIFAR-10 `45,000` train / `5,000` val
- key hyperparameters: `18 TR + 10 JR-TM`, `T=5200`, `T_jr=26000`, `S=128`, `w_max_jr=512`, `jr-swa=eq`, `jr-drop=1/8`, `14×` TTA
- seed: 42

**result**
- VAL `1× = 73.90%` / `14× = 75.64%` raw (**`77.36%`** class-mean calibrated!), `5.64 MB`, `568.8s`
- **Orthogonality test:** calibrated blend (`0.65 * Dual-View 56k + 0.35 * ZCADict v1`) jumped **`83.12% → 83.76%`** (`+0.64%` on val, with `frog=94.7%`, `deer +2.1%`, `dog +1.5%`)!

**notes**
Huge bug diagnosed: `GradedSkip21Head` had 5,376 slots × `act<=32` -> raw votes of `-600,000`, pinning `clamp(score, -26000, +26000)` at `-26,000` for ALL 10 classes (`p_neg = 0`, `p_pos = 1`) and creating a massive class-mean bias (`cat = 39.7% -> 56.8%` on calibration alone!). Fix: (1) shift `skip_head` votes down (`>> 3`) to match L2 scale, (2) zero-mean relative Tsetlin clamping (`v_y = score[y] - avg_y(score)`) so DC drift never kills Tsetlin clamping, (3) adaptive `T_jr` matching actual score spread + non-saturating `16x16 -> 8x8` pooling (`cnt(+1) >= 2 -> +1`, `== 1 -> 0`, `0 -> -1`).

## [2026-12-18 22:18] zcadict v2: zero-mean rel_scores + bstep=T/512 + skip>>3 — REGRESSION

**config**
- model: `ZCADictLayeredTM` (`P=4, M=128`, `K=28k`, `use_skip=1` shifted `>>3`, zero-mean `rel_scores`, `bstep=T/512`, `T_jr=60000`)
- dataset: CIFAR-10 `45,000` train / `5,000` val
- seed: 42

**result**
- VAL `1× = 52.14%` / `14× = 52.66%` (`skip = 13.18%`, pred counts collapsed to frog=1587, deer=67)

**notes**
Diagnosed immediately: `bstep = T/512` (±50/sample) coupled with zero-mean `rel_scores` created runaway positive feedback on `joint_bias` starting at Ep 5 (`tr` dropped `49.7% -> 39.0% -> 31.5%`). Revert `rel_scores` and `bstep=50` immediately; keep `joint_bias` at pure `±1` (as proven in `val_jrtm_28k`). Next: test clean Dual-Scale ZCA-Whitened Ternary Dictionary (`P=4 M=128 + P=6 M=128 -> 528ch`, `use_skip=0` first so skip cannot corrupt TR/JR clamping!) with pure Tsetlin `±1` JR (`T_jr = 26000`).

## [2026-12-18 22:28] NON-TM K-MEANS REFERENCE BASELINE (frozen reference only — not allowed in main path)

**config**
- model: `[NON-TM REF] ZCADictLayeredTM` (spherical k-means dictionary over ZCA-whitened `4x4` patches -> `272ch` -> `L2 K=28k`, pure Tsetlin `±1` JR)
- dataset: CIFAR-10 `45,000` train / `5,000` val
- seed: 42

**result**
- **v1 (`P=4, M=128`, `272ch`, `K=28k`):** VAL `1× = 73.90%` / **`14× = 75.64%`** raw (Ep 15 TR `1× = 68.52%`)
- **v3 (`P=4 M=128 + P=6 M=128`, `528ch`, `use_skip=0`, `K=28k`, cancelled at Ep 17 TR):** Ep 17 TR `1× = 65.44%` (slower convergence at `528ch` before JR)

**notes**
Course change per `/goal`: NO k-means, NO PCA eigen-filters, NO non-TM feature learning allowed in the main model. Keep `v1` (`73.90%` `1×` / `75.64%` `14×`, plus its 21-bin linear probe score) strictly as the **non-TM k-means reference number to beat** for **Goal 1** (pure Tsetlin-learned Layer 1 over ZCA-whitened ternary patches). Allowed preprocessing: fixed data-statistics preprocessing computed once on train only (LCN, exact ZCA whitening, fixed DC thermometers).

## [2026-12-18 22:37] Goal 1 L1 Probe: Pure-Tsetlin Competitive L1 vs [NON-TM K-MEANS REF]

**config**
- protocol: `45,000` train / `5,000` val (ZCA, L1 TA clauses, and thresholds fitted strictly on train split; 21-bin `4×4+2×2+1×1` pure-Tsetlin `±1` linear probe with equal-weight SWA trained strictly on `45k` train -> evaluated on `5k` val)
- seed: 42

**result**
| Layer-1 Representation | C_out | Trits `(-1 / 0=⊥ / +1)` | Per-Ch `+1` Min/Max | 21-bin TM Linear Probe VAL |
|---|---:|---|---|---:|
| `[NON-TM K-MEANS REF]` (`P=4 M=128×2 + 16 DC`) | 272 | `31.8% / 30.3% / 37.9%` | `4.2% / 80.7%` | `60.46%` |
| `PureZCAPixel` (`3×3+5×5` fixed ZCA, zero learning) | 64 | `42.7% / 25.6% / 31.6%` | `5.3% / 82.9%` | `47.74%` |
| `PureTM-L1` (`M=128×2, L=14, mis=1, tau=115`) | 272 | `43.0% / 40.8% / 16.3%` | `4.2% / 80.7%` | `56.82%` |
| `PureTM-L1` (`M=128×2, L=28, mis=1, tau=90`) | 272 | `45.5% / 39.8% / 14.7%` | `4.2% / 80.7%` | `60.34%` |
| `PureTM-L1` (`M=128×2, L=28, mis=2, tau=90`) | 272 | `46.7% / 39.0% / 14.2%` | `4.2% / 80.7%` | `59.46%` |
| **`PureTM-L1` (`M=128×2, L=36, mis=1, tau=75`)** | **272** | **`45.8% / 39.9% / 14.3%`** | **`4.2% / 80.7%`** | **`61.48%` (`+1.02%` vs k-means!)** |
| **`PureTM-L1` (`M=256×2, L=28, mis=1, tau=90`)** | **528** | **`50.5% / 37.5% / 12.1%`** | **`0.0% / 80.7%`** | **`63.54%` (`+3.08%` vs k-means!)** |

**notes**
Major breakthrough for Goal 1: pure Tsetlin competitive Type I automata over ZCA-whitened ternary patches (`PureTM-L1` with polarity twins and `mis_pen=1` exact ternary Kleene inner product `mat - mis`) **already beat spherical k-means by `+1.02%` at equal `272` channels (`61.48%` vs `60.46%`)** and jumped to **`63.54%` (`+3.08%`)** at `M=256×2`, with zero collapse (`45.8% / 39.9% / 14.3%`). Also caught a small edge case in `M=256×2` (`ch +1 min = 0.0%`) where `vhi <= vlo` bumped `vhi` above max; will fix threshold calibration so zero channels go dead. Next: test 2-level dual-threshold ZCA trits (`96` trits per `4×4` patch) + full Goal 1 end-to-end validation run (`K=28k`) to beat the k-means reference (`73.90%` `1×` / `75.64%` `14×` val).

## [2026-12-18 22:45] Goal 1 L1 Probe Round 2: Dual-Tau (96-trit) Pure-TM L1 crushes k-means (+3.40%)

**config**
- protocol: same `45k` train / `5k` val 21-bin pure-Tsetlin `±1` linear probe, now testing 2-level dual-threshold ZCA trits (`48` fine + `48` strong = `96` trits inside `TernaryPatch128`), fixed zero-dead-channel quantile calibration, and exact `-eval_pos` symmetric speedup
- seed: 42

**result**
| Layer-1 Representation | C_out | Trits `(-1 / 0=⊥ / +1)` | Per-Ch `+1` Min/Max | 21-bin TM Linear Probe VAL | Delta vs K-Means (`60.46%`) |
|---|---:|---|---|---:|---:|
| `PureTM-L1` (`M=128×2, L=42, 1-tau 65`) | 272 | `43.4% / 39.3% / 17.3%` | `4.2% / 80.7%` | `62.26%` | `+1.80%` |
| `PureTM-L1` (`M=128×2, L=56, dualTau 55/185`) | 272 | `43.9% / 39.1% / 17.0%` | `4.2% / 80.7%` | `62.66%` | `+2.20%` |
| **`PureTM-L1` (`M=128×2, L=72, dualTau 45/175`)** | **272** | **`43.7% / 38.3% / 18.1%`** | **`4.2% / 100.0%`** | **`63.86%`** | **`+3.40%`** |
| `PureTM-L1` (`M=256×2, L=56, dualTau 55/185`) | 528 | `47.0% / 38.7% / 14.2%` | `4.2% / 100.0%` | `62.88%` | `+2.42%` |

**notes**
2-level dual-threshold ZCA trits (`45/175`, `96` trits) with pure-Tsetlin competitive Type I clauses (`L=72`) jumped to **`63.86%` at equal 272 channels — beating `[NON-TM K-MEANS REF]` (`60.46%`) by `+3.40%`!** Zero dead channels (`min=4.2%`). Launching full Goal 1 end-to-end validation run (`K=28k`, `18 TR + 12 JR-TM`) to beat the k-means reference (`73.90%` `1×` / `75.64%` `14×` val).

## [2026-12-18 22:57] GOAL 1 ACHIEVED: PureTM-L1 (100% pure TA, dualTau 96-trit, K=28k) beats [NON-TM K-MEANS REF]

**config**
- model: `PureTMLayeredModel` (`PureTMCompetitiveL1 P=4, M=128×2=256 + 16 DC = 272ch`, `dualTau 45/175` `96` trits, `L=72`, `mis=1`, `pos=15%`, `neg=47%`, `100%` pure TA Type I feedback, ZERO k-means, ZERO PCA eigen-filters, ZERO HOG; `L2: K=28,000` CSA clauses + scaled 21-bin pure-TM skip `>>3`, pure Tsetlin `±1` JR + train-only 5k class-mean centring)
- dataset: CIFAR-10 `45,000` train / `5,000` val
- key hyperparameters: `18 TR + 12 JR-TM`, `T=5200`, `T_jr=26000`, `S=128`, `max_inc=40`, `w_max_jr=512`, `jr-swa=eq`, `jr-drop=1/8`, `combTR(ep>=5, 75%, mult=5)`, `14×` TTA
- seed: 42

**result**
- Pre-L2 Trit Gate: `43.7% (-1) / 38.3% (0=⊥) / 18.1% (+1)`, `min_ch_+1 = 4.2%`, 21-bin linear probe = **`63.86%`** (vs k-means ref `60.46%`, **`+3.40%`**)
- **VAL Raw:** `1× = 75.14%` / **`14× = 76.50%`** (beats `[NON-TM K-MEANS REF]` `73.90% / 75.64%` by **`+1.24%` `1×` / `+0.86%` `14×`**!)
- **VAL Train-Only Centred (strict 5k train mean offset, zero val leakage):** **`1× = 76.90%` / `14× = 78.18%`**!
- Total clauses: `28,128` (`128` L1 + `28,000` L2), stripped size: **`5.01 MB`** (smaller than k-means ref `5.64 MB`), L1 fit: `2.2s`, total train time: `666.6s`, Peak RSS: `728.0 MB`.

**notes**
**GOAL 1 COMPLETE!** A 100% pure Tsetlin Layer-1 over exact ZCA-whitened ternary patches (`PureTMCompetitiveL1`) cleanly defeated spherical k-means on EVERY metric: `+3.40%` on 21-bin linear probe (`63.86%` vs `60.46%`), `+1.24% / +0.86%` raw (`75.14% / 76.50%` vs `73.90% / 75.64%`), and **`76.90%` `1×` / `78.18%` `14×`** with strict train-only class-mean centring — in a smaller `5.01 MB` model (and was still climbing at Ep 30!). Note: still-climbing curve (`74.82 -> 74.94 -> 75.14%`) and `+1.76%` gain from train-only centring show we can push even higher with more JR rounds / train-only bias centring built into the final SWA step. Next: **GOAL 2** — Frozen Pure-TM Layer 1 + Pure-TM Layer 2 beating Layer 1 alone at **equal total size** (`K_L1=14k + K_L2=14k` vs `L1_solo=28k`, with mandatory pre-L2 trit-balance & linear-probe gate).

## [2026-12-18 23:15] GOAL 2 ACHIEVED: Frozen L1(14k) + L2(14k) = 28k (5.58 MB) CRUSHES 1-Layer 28k (+2.04% TTA) and beats 1-Layer 56k!

**config**
- model: `PureGreedy2TM` (`L1: UnifiedVisionTM Dual-View+k5 K_L1=13,996`, `20 TR + 10 JR-TM`, then **100% FROZEN**; `L1PartExtractor: M=240` diverse class-balanced L1 clauses via bit-parallel CSA train-calibrated thresholds + `20` spatial L1 class-evidence channels -> `16×16×260` + non-saturating `8×8` pool; `L2: K_L2=14,000` multi-scale CSA clauses, `14 Solo-TR + 4 Solo-JR-TM + 12 Joint(L1+L2)-JR-TM`, pure Tsetlin `±1` JR, equal-weight SWA, `jr-drop=1/8`, ZERO k-means, ZERO PCA eigen-filters)
- dataset: CIFAR-10 `45,000` train / `5,000` val
- seed: 42

**result**
- **Mandatory Pre-L2 Sanity Gate (`Frozen-L1-PartMaps`, `C=260`):**
  - Trits `(-1 / 0=⊥ / +1)` = **`33.8% / 51.9% / 14.3%`** — ZERO collapse!
  - Per-channel `+1` min/max = **`9.4% / 20.6%`** (all 260 channels balanced!)
  - 21-bin pure-TM linear probe VAL = **`49.90%`**
- **Equal-Size Head-to-Head Comparison (CIFAR-10 `val-split 5000`, seed 42):**
  | Model | Total Clauses | Stripped MB | VAL `1×` | VAL `14×` TTA | Delta vs 1-Layer `28k` |
  |---|---:|---:|---:|---:|---:|
  | 1-Layer `L1_solo(14k)` (frozen L1 alone) | `13,996` | `2.80 MB` | `77.62%` | `79.96%` | `-1.34% / -0.94%` |
  | 1-Layer `L1_solo(28k)` (`val_jrtm_28k`, pure TM JR) | `28,000` | `5.59 MB` | `78.96%` | `80.90%` | baseline |
  | 1-Layer `L1_solo(56k)` (**2× larger!** `cifar10_s42`) | `56,000` | `11.16 MB` | `81.44%` | `82.88%` | `+2.48% / +1.98%` |
  | **2-Layer `PureGreedy2TM` (`L1 14k` + `L2 14k`)** | **`27,996`** | **`5.58 MB`** | **`80.68%`** | **`82.94%`** | **`+1.72% / +2.04%`!** |
- Standalone `L2_solo(14k)` (after `4 Solo-JR` before Joint JR): **`74.90%` `1×`** (purely from frozen L1's 260 part maps!).
- Train time: `200.9s` (L1) + `517.3s` (gate + L2) = `718.2s`, Peak RSS: `552.5 MB`.
- Note on train-centring: `raw = 80.68% / 82.94%` beat `train-centred = 79.94% / 82.34%` because `joint_bias` already balanced the classes and L1 has higher training margin on easy classes (ship/truck/frog), so subtracting train mean hurt. Keep raw scores when `joint_bias` is balanced!

**notes**
**GOAL 2 COMPLETE!** At **exact equal total size** (`27,996` vs `28,000` clauses, `5.58 MB` vs `5.59 MB`), frozen pure-TM Layer 1 + pure-TM Layer 2 beat 1-layer `28k` by **`+1.72%` at `1×` and `+2.04%` at `14×` TTA** (`80.68% / 82.94%` vs `78.96% / 80.90%`) — and actually **beat our 2× larger 1-layer `56k` model (`82.88%`) at HALF the size (`5.58 MB` vs `11.16 MB`)!** Next (**Goal 3 → ≥ 85.0% CIFAR-10**): (1) verify `--g2-cls-map 0` (individual L1 clauses only) + test fusing Goal-1 `PureTMCompetitiveL1` ZCA patch parts into L2 + L1 clause dropout during L2 training; (2) scale `PureGreedy2TM` to `L1(42k–56k) + L2(42k–56k)` (+ optional 3-layer stack!) until `val 14× ≥ 85.5%`.

## [2026-12-18 23:31] Goal 3 v1: Fuse Goal-1 PureTM-ZCA (144ch) + Frozen-L1 Dropout (1/6) into L2 (still 28k, 5.58 MB!)

**config**
- model: `PureGreedy2TM` loaded frozen `L1(14k)` (`l1_dual_14k_s42.ckpt`, `77.62% / 79.96%`), extracted `M=240` diverse L1 clauses + `20` spatial L1 class-evidence channels + **Goal-1 `PureTMCompetitiveL1` (`P=4, M=64×2=128 + 16 DC = 144ch`, `dualTau 45/175`, `L=72`, `mis=1`, ZERO k-means/PCA)** -> `C_l2 = 404`, plus **frozen-L1 stochastic dropout `1/6`** during L2 training only! `L2: K_L2=14,000` (`16 Solo-TR + 4 Solo-JR-TM + 12 Joint-JR-TM`, pure Tsetlin `±1` JR)
- dataset: CIFAR-10 `45,000` train / `5,000` val
- seed: 42

**result**
- Pre-L2 Trit & Probe Gate (`C=404`): `37.4% (-1) / 47.1% (⊥) / 15.5% (+1)`, `min/max +1 = 4.2% / 80.7%`, 21-bin linear probe = **`60.42%`** (`+10.52%` over L1-parts-only `49.90%`!)
- `L2_solo(14k)`: `76.28%` `1×` after `Solo-JR` (`72.82%` `1×` / **`78.96%` `14×`** after Joint JR — stayed rock-solid vs `58.86% / 67.34%` without L1 dropout!)
- **`L1(14k) + L2(14k)` (`28,060` clauses, `5.58 MB`):** **`VAL 1× = 81.28%` / `14× = 83.32%`**!
  - **`+0.60%` `1×` / `+0.38%` `14×`** over Goal 2 (`80.68% / 82.94%`) at identical `5.58 MB`!
  - **`+2.32%` `1×` / `+2.42%` `14×`** over equal-size 1-layer `28k` (`78.96% / 80.90%`)!
  - **`+0.44%` `14×`** above our **2× larger** 1-layer `56k` Dual-View model (`82.88%`, `11.16 MB`) at **HALF THE SIZE**!
  - Still climbing at Ep 32 (`81.12 -> 81.16 -> 81.24 -> 81.28%`).

**notes**
Both levers worked cleanly together: Goal-1 pure-TA ZCA patch parts + frozen-L1 dropout (`1/6`) pushed a tiny `28k` (`5.58 MB`) 2-layer pure-TM model to **`83.32%` VAL TTA** (`+3.36%` over frozen `L1 14k`!). Next: scale this proven recipe to **`L1(56k) + L2(42k)`** (`+ PureTM-ZCA M=96×2`, `M=320` L1 parts, `--max-shift 3`, `--cutout 8`, `L1-drop 1/6`, scaled `T_jr_joint=80000`) to target **`VAL 14× ≥ 85.5–86.0%`**!

## [2026-12-19 00:21] Goal 3 v2: Scaled 98k PureGreedy2TM (L1 56k + L2 42k + PureTM-ZCA 96x2, 19.48 MB) -> 84.98% VAL!

**config**
- model: `PureGreedy2TM` (`L1: Dual-View+k5 K_L1=55,998`, `T=10400, T_jr=52000`, `22 TR + 12 JR-TM`, `max-shift=3, cutout=8`, saved to `l1_dual_56k_s42.ckpt`; `L1PartExtractor: M=320` diverse L1 clauses + `20` spatial L1 class-evidence ch + `PureTMCompetitiveL1 P=4 M=96×2 + 16 DC = 208ch` -> `C_l2=548`; `L2: K_L2=42,000`, `T_l2=7800, T_jr_joint=88000`, `18 Solo-TR + 4 Solo-JR-TM + 14 Joint-JR-TM`, `l2-cutout=4`, `L1-drop 1/6`, pure Tsetlin `±1` JR, equal-weight SWA, ZERO k-means, ZERO PCA)
- dataset: CIFAR-10 `45,000` train / `5,000` val (strict pre-fixed final round Ep 36, ZERO peak picking)
- seed: 42

**result**
- **Frozen `L1(56k)` solo (`11.14 MB`):** VAL `1× = 80.86%` / `14× = 82.60%` (`690.6s`)
- **Pre-L2 Trit & Probe Gate (`C=548`):** `37.6% (-1) / 47.0% (⊥) / 15.4% (+1)`, `min/max +1 = 4.2% / 80.7%`, 21-bin pure-TM linear probe = **`62.16%`**
- **`L2(42k)` solo (after Joint JR):** `1× = 76.76%` / **`14× = 80.32%`** (peaked at `78.46%` `1×` during `Solo-JR`)
- **`L1 + L2` RAW (pre-fixed final round Ep 36):** **`VAL 1× = 82.90%` / `14× = 84.32%`**
- **`L1 + L2` STRICT TRAIN-ONLY CENTRED (5k train mean offset, zero val leakage):** **`VAL 1× = 83.46%` / `14× = 84.98%`**!
- Total clauses: `97,998`, stripped size: **`19.48 MB`**, total train time: `2753.9s` (`~45.9 min`), Peak RSS: `1520.0 MB`.

**notes**
Huge scaling win: pre-fixed final-round VAL jumped to **`83.46%` `1×` / `84.98%` `14×`** (train-centred; `82.90% / 84.32%` raw) — `+2.60%` `1×` / `+2.38%` `14×` over frozen `L1(56k)`, and even `L2` alone reached `80.32%` TTA. Note that validation is ~0.8% higher than test on our earlier 56k runs, so this projects to `~84.1–84.2%` test (already well above the `82.8%` specialist-ensemble TM record at ~15× smaller footprint, pending multi-seed test confirmation later). Next per user directive: run the controlled **Top-Down Feedback experiment (`Greedy` vs `C` direct-supervised ZCA vs `A` top-down→ZCA vs `B` top-down→ZCA+L1)** on the saved `L1(14k)` checkpoint (`val-split 5000`, equal total epochs, pre-fixed final round).

## [2026-12-19 01:32] Controlled Top-Down Feedback Experiment: Greedy vs Control C vs Arm A vs Arm B

**config**
- model: `PureGreedy2TM` loaded frozen `L1(14k)` (`l1_dual_14k_s42.ckpt`, `77.62% / 79.96%`), `M=240` L1 clauses + `20` spatial class-evidence ch + `PureTM-ZCA (P=4, M=64×2 + 16 DC = 144ch)` -> `C_l2=404`, `L2: K_L2=14,000`, `L1-drop 1/6`, stripped `5.58 MB`
- equal L2 update budget across all 4 arms: `14 L2-TR + 4 Solo-JR + 6 Joint-JR + 3 cycles (1 L1-TD [A/B only] + 1 L2-Adapt [all 4]) + 6 Final Joint-JR`, `td_prob=1/4`, pre-fixed final round (zero peak picking)
- dataset: CIFAR-10 `45,000` train / `5,000` val, seed 42
- logs: `results/raw/td_mode{0,1,2,3}_s42.log`

**result**
| Arm | Pre-L2 Probe | `L2_solo` (`1× / 14×`) | `L1+L2` Raw (`1× / 14×`) | `L1+L2` Train-Centred (`1× / 14×`) | Delta vs Greedy Raw `14×` |
|---|---:|---:|---:|---:|---:|
| *(Ref: Continuous Greedy JR, no adapt reset)* | `60.42%` | `72.82% / 78.96%` | **`81.28% / 83.32%`** | `81.00% / 82.96%` | `+0.40%` |
| **Mode 0: `Greedy` (equal-budget)** | `60.42%` | `73.98% / 79.00%` | **`80.48% / 82.92%`** | `80.18% / 82.08%` | baseline |
| **Mode 1: `Control C` (Direct SupZCA, 5 ep)** | `60.52%` | `73.92% / 78.48%` | `80.00% / 82.72%` | `80.26% / 82.64%` | `-0.20%` |
| **Mode 2: `Arm A` (Top-Down → ZCA only)** | `60.42%` | `64.14% / 71.76%` | `79.74% / 82.34%` | `79.52% / 81.96%` | `-0.58%` |
| **Mode 3: `Arm B` (Top-Down → ZCA + L1 parts)** | `60.42%` | `70.80% / 77.72%` | `80.04% / 82.42%` | `79.92% / 82.18%` | `-0.50%` |

**notes**
Clean negative result for this first top-down formulation — neither `A`, `B`, nor `C` beat `Greedy` (`82.92%` equal-budget / `83.32%` continuous JR). Exact root-cause diagnosed from per-cycle logs:
1. **Top-down step size was ~20× too large in Arm A:** `zca(T1/T2) = 7,891 / 5,182` (~`204` updates per ZCA clause in 1 epoch) rewrote the 64 ZCA clauses faster than `L2` could track, causing `L2_solo` to drop `73.02% → 69.14% → 55.36% → 47.82%` after each `[L1-TD]` epoch (and finishing at `64.14%` vs `73.98%` greedy). Arm B updated ZCA 3× less aggressively (`~2,300` T1/T2) and lost far less `L2_solo` (`70.80%`), confirming representation drift was the primary failure mode.
2. **Schedule disruption:** running `[L2-ADAPT]` TR *after* Joint JR clamped `±512` JR weights back to `±128` (`80.76% → 76.54%`), costing `-0.40%` even in Greedy (`82.92%` vs `83.32%` continuous).
3. **Control C insight:** direct class-label supervision of the 64 ZCA clauses barely moved the probe (`60.42% → 60.52%`) and slightly reduced L2 accuracy (`82.72%` vs `82.92%`), suggesting unsupervised competitive TA already forms a diverse local patch basis.
If retrying top-down: lower rate by `16–20×` (`td_prob_den=64`, ~`10` updates/clause/epoch) and run alternating cycles *before* continuous Joint JR. Otherwise, greedy freezing + continuous JR (`84.98%` val at `98k`) is already cleaner and stronger.


## [2026-12-19 02:36] 98k PureGreedy2TM Untouched CIFAR-10 Test Confirmation (Seed 42)

**config**
- model: `PureGreedy2TM` (`--task pureg2`), `L1(56k, dual-view+k5, max-shift=3, cutout=8, 22 TR + 12 pure-TM ±1 JR)` + frozen `L1PartExtractor(M=320 + 20 class-evidence ch)` + `PureTM-ZCA(P=4, M=96×2 + 16 DC = 208ch)` -> `C_l2=548`, `L2(42k, 18 L2-TR + 4 Solo-JR + 14 Joint-JR, L1-drop 1/6, cutout=4)`
- dataset: CIFAR-10 `45,000` train / `5,000` held-out val / `10,000` untouched test (`--val-split 5000 --final-only 1`), seed `42`, pre-fixed final round Ep 36 (zero peak picking)
- log & scores: `results/raw/pureg2_98k_s42.log`, `results/raw/pureg2_98k_s42_{val,test}_tta.bin`

**result**
| Split | Mode | `1×` | `14×` TTA | Notes |
|---|---|---:|---:|---|
| **VAL (5k)** | `L1(56k)` solo | `80.86%` | `82.60%` | `11.14 MB`, 100% bit-exact match vs prior run |
| **VAL (5k)** | `L2(42k)` solo | `76.76%` | `80.32%` | Pre-L2 21-bin linear probe `62.16%` |
| **VAL (5k)** | `L1 + L2` Raw | `82.90%` | `84.32%` | Pre-fixed final round Ep 36 |
| **VAL (5k)** | `L1 + L2` Train-Centred | **`83.46%`** | **`84.98%`** | Strict 5k train-only mean offset (zero val/test leakage) |
| **TEST (10k untouched)** | `L1 + L2` Raw | **`82.10%`** | **`83.25%`** | Val→Test gap: `-0.80%` (`1×`) / `-1.07%` (`14×`) |
| **TEST (10k untouched)** | `L1 + L2` Train-Centred | **`82.53%`** | **`84.03%`** | Val→Test gap: `-0.93%` (`1×`) / `-0.95%` (`14×`) |

- Total clauses: `97,998` (`L1 55,998 + L2 42,000`), stripped size: **`19.48 MB`**, Peak RSS: `1571.5 MB`, train time: `2846.4s` (`47.4 min`, 8 threads Ryzen 7 9800X3D).

**notes**
Confirmed **100% bit-exact reproduction** through L1, probe, and all 36 L2 epochs, landing **`84.03%` `14×` TTA (`82.53%` `1×`)** on the untouched 10,000-image CIFAR-10 test set (raw: `83.25%` `14×` / `82.10%` `1×`) — trained on only 45,000 images (5k held out for val), zero k-means/PCA/backprop, single `19.48 MB` pure-integer model. Per user request, stopped after Seed 42 (Seeds `101` and `202` can be run later with the exact CLI in `unified_tm/README.md` to complete the 3-seed mean ± std).


## [2026-12-19 02:49] 3-Rung Binary vs Ternary Kleene Ablation (K=14k Dual-View, CIFAR-10 VAL 5k)

**config**
- model: `UnifiedVisionTM` (`--task vision`, `--view 2 --k5 1 --clauses 14000`, `K=13,996`, `T=2600`, `jm=13000`, `S=128`, `max_inc=40`, `drop=1/4`, `cutout=6`, `20 TR + 10 pure-TM ±1 JR` with equal-weight SWA, `w_max_jr=512`, `jr_drop=1/8`, `combTR(ep>=5,75%,Tc=13000)`, `--tta 14`, seed `42`)
- dataset: CIFAR-10 `45,000` train / `5,000` held-out val (`--val-split 5000`), pre-fixed final round Ep 30
- 3 controlled rungs (`--ablate-mode 1`, `2`, `0`), all sharing identical L0 encoders, 12-bin multi-scale conv heads, augmentations, and pure-TM `±1` JR:
  - **Rung 1 (`--ablate-mode 1`):** Classic Binary 2-TA CoTM (`binary_inputs=true` collapsing `0 → -1` across `m1/m2/m4/pyr/loc`, 2 independent TAs `{x, ¬x}` per feature, strict `0`-mismatch binary AND `--bit-mis 0`, binary `grade_cap=1`)
  - **Rung 2 (`--ablate-mode 2`):** Binary Inputs + Signed 1-TA + Graded CSA (`binary_inputs=true`, 1 signed TA per feature, graded `+1/−2` CSA, `grade_cap=4`) — isolates Kleene `⊥` alone vs Rung 3!
  - **Rung 3 (`--ablate-mode 0`):** Full Ternary Kleene TM (`{−1, ⊥, +1}`, 1 signed TA per feature, graded `+1/0/−2` CSA, Kleene `⊥` Type-I/II no-op)
- logs: `results/raw/ablate_bin_vs_tern_m{1,2,0}_s42.log`

**result**
| Rung | Mode | Input Logic | TA Design | Eval Rule | `TrainTA` RAM | Stripped Inf | Time | `VAL 1×` | `VAL 14×` | Δ vs Rung 1 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **1** | `--ablate-mode 1` | Binary `{-1,+1}` (`0% ⊥`) | 2 TAs `{x, ¬x}` | Strict AND (`mis=0`, grade `1`) | `26.12 MB` | `1.92 MB` | `186.1s` | `65.02%` | `68.86%` | baseline |
| **2** | `--ablate-mode 2` | Binary `{-1,+1}` (`0% ⊥`) | 1 Signed TA | Graded `+1/−2` CSA | `13.06 MB` | `2.65 MB` | `298.3s` | `67.86%` | `68.84%` | `+2.84% / -0.02%` |
| **3** | `--ablate-mode 0` | **Ternary `{-1, ⊥, +1}`** | **1 Signed TA** | **Graded `+1/0/−2` CSA** | **`13.06 MB`** | **`2.79 MB`** | **`210.5s`** | **`77.62%`** | **`79.26%`** | **`+12.60% / +10.40%`** |

**notes**
Decisive causal isolation:
1. **Rung 2 → Rung 3 (`+9.76%` `1×` / `+10.42%` `14×` TTA, `1.42×` faster) isolates Kleene `⊥` alone** (identical signed 1-TA, identical graded CSA, identical `13.06 MB` TA memory, identical hyperparameters). When `⊥` is collapsed to `-1`, flat/ambiguous background pixels become confident `-1`s and Type I feedback floods each clause's 40-literal budget with `¬x` background literals (TR stalls at `48.06%` vs `74.12%` in Rung 3, and clauses cannot early-exit cleanly, making Rung 2 `1.42×` slower). With Kleene `⊥`, Type I/II feedback treats `zv == 0` as a strict no-op, forcing clauses to spend their budget exclusively on high-confidence edges and colors.
2. **Rung 1 → Rung 3 (`+12.60%` `1×` / `+10.40%` `14×` TTA at `0.5×` TA memory):** Signed 1-TA + Kleene `⊥` + Graded CSA beats classic Binary 2-TA CoTM by over 10 points while halving training TA state bytes (`13.06 MB` vs `26.12 MB`). Caveat: Rung 1 uses the shared `S=128, T=2600, max_inc=40` hyperparameters rather than re-tuning `S/T` specifically for strict binary AND; Rung 2 vs Rung 3 has zero hyperparameter mismatch.


## [2026-12-19 03:13] Follow-Up Control: Kleene Semantics vs 3-Valued Information (Rung 2b, Rung 1b, & Binary-Tuned S/T)

**config**
- motivation: isolate whether the `+9.76% 1× / +10.42% 14×` jump (`Rung 2 → Rung 3`) came from **3-valued information** (`log2(3)` vs `1` bit) vs **Kleene `⊥` semantics** (abstention + Type-I/II no-op), split `Rung 1 → 2` into `1 → 1b` (2-TA vs 1-TA) and `1b → 2` (strict AND vs graded), and check binary-tuned `S/T` (`S=32, T=1000, jm=5000`).
- lossless 2-bit binary control (`binary_2bit=true`, `--ablate-mode 3|4`): expands each ternary channel `v ∈ {-1, 0, +1}` into two binary channels `{-1, +1}` per half (`[is_pos, is_neg]`: `+1→(+1,-1)`, `0→(-1,-1)`, `-1→(-1,+1)`), preserving 100% of Rung 3's `m1/m2/m4` information with `0.0%` Kleene unknowns (`L0=128ch`, verified exact bijection in `test_utm.cpp`).
- exact same setup as prior ablation: `K=13,996` Dual-View, CIFAR-10 `45k/5k` val, `20 TR + 10 pure-TM ±1 JR`, `--tta 14`, seed `42`, pre-fixed Ep 30.
- logs: `results/raw/ablate_{m4_2bit_1ta_graded,m3_2bit_2ta_strict,m5_bin_1ta_strict,m1_bin_2ta_tunedST,m3_2bit_2ta_tunedST}_s42.log`

**result (Full Unified 8-Row Decomposition)**
| Rung | Mode | Input Info | TA Design | Eval Rule | `S / T` | `TrainTA` | Time | `Ep 20 TR` | `VAL 1×` | `VAL 14×` |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| **1** | `--ablate-mode 1` | 1-bit `64ch` (`0→-1`) | 2 TAs `{x,¬x}` | Strict AND | `128 / 2600` | `26.12 MB` (`2×`) | `186.1s` | `59.96%` | `65.02%` | `68.86%` |
| **1-tuned** | `--ablate-mode 1` | 1-bit `64ch` (`0→-1`) | 2 TAs `{x,¬x}` | Strict AND | `32 / 1000` | `26.12 MB` (`2×`) | `203.7s` | `53.62%` | `66.54%` | `69.80%` |
| **1b** | `--ablate-mode 5` | 1-bit `64ch` (`0→-1`) | 1 Signed TA | Strict AND | `128 / 2600` | `13.06 MB` (`1×`) | `174.9s` | `57.12%` | `61.44%` | `65.10%` |
| **2** | `--ablate-mode 2` | 1-bit `64ch` (`0→-1`) | 1 Signed TA | Graded CSA | `128 / 2600` | `13.06 MB` (`1×`) | `298.3s` | `48.06%` | `67.86%` | `68.84%` |
| **2b-classic** | `--ablate-mode 3` | **3-val `128ch` lossless** | 2 TAs `{x,¬x}` | Strict AND | `128 / 2600` | `52.09 MB` (`4×`) | `185.2s` | `59.64%` | `63.46%` | `66.80%` |
| **2b-classic-tuned** | `--ablate-mode 3` | **3-val `128ch` lossless** | 2 TAs `{x,¬x}` | Strict AND | `32 / 1000` | `52.09 MB` (`4×`) | `216.0s` | `49.84%` | `64.92%` | `68.82%` |
| **2b-graded** | `--ablate-mode 4` | **3-val `128ch` lossless** | 1 Signed TA | Graded CSA | `128 / 2600` | `26.05 MB` (`2×`) | `297.5s` | `67.26%` | `75.66%` | `77.26%` |
| **3 (ours)** | `--ablate-mode 0` | **3-val `64ch` + Kleene `⊥`** | **1 Signed TA** | **Graded Kleene** | `128 / 2600` | **`13.06 MB` (`1×`)** | **`210.5s`** | **`74.12%`** | **`77.62%`** | **`79.26%`** |

**notes**
Critical correction to the initial 3-rung reading — every causal factor is now cleanly separated:
1. **Classic strict-AND CoTM cannot leverage the 3-valued information even when `S/T`-tuned:** `Rung 1-tuned` (`66.54% / 69.80%`) gained `+1.52% / +0.94%` over default `S/T`, yet giving it the exact 3-valued info as 2 binary bits (`Rung 2b-classic-tuned`, `52.09 MB` TA = `4×` RAM) still *dropped* to `64.92% / 68.82%` (`-12.70% / -10.44%` below Rung 3).
2. **Signed 1-TA needs graded evaluation (`1 → 1b → 2`):** Under strict binary AND, signed 1-TA actually *loses* `-3.58% / -3.76%` (`61.44% / 65.10%` vs `65.02% / 68.86%`). Adding Graded `+1/−2` CSA (`1b → 2`) adds `+6.42% 1× / +3.74% 14×`.
3. **3-Valued information + Graded CSA (`2 → 2b-graded`) accounts for `+7.80% 1× / +8.42% 14×`** (`67.86% / 68.84%` → `75.66% / 77.26%`) — proving most of the raw gap over lossy 1-bit binary comes from preserving the 3-valued signal once graded CSA is enabled.
4. **Kleene `⊥` semantics alone (`2b-graded → 3`, 100% identical information, TA type, and graded CSA) STILL wins on every axis:** **`+6.86%` at end of TR** (`67.26% → 74.12%`), **`+1.96% 1× / +2.00% 14×`** after JR (`75.66% / 77.26%` → `77.62% / 79.26%`), **`2.0×` less TA memory** (`13.06 MB` vs `26.05 MB`), and **`1.41×` faster training** (`210.5s` vs `297.5s`).
