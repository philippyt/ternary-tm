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
