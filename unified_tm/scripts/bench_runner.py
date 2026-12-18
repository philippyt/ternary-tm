"""Unified Ternary TM Publication Benchmark Runner & Report Generator.

Protocol:
  - 3 fixed seeds per dataset (42, 101, 202), all decisions made strictly on held-out val.
  - Test set evaluated once at pre-fixed final round (--final-only 1, zero peak picking).
  - Raw logs, score matrices, curves, diagnostics, and rules saved under results/raw/.
  - Multi-table report written to results/BENCHMARK_REPORT.md after every dataset.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import struct
import subprocess
import sys
import time
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UTM_EXE = os.path.join(REPO_ROOT, "unified_tm", "build", "utm.exe")
CKPT_DIR = os.path.join(REPO_ROOT, "unified_tm", "build", "bench_ckpts")
RAW_DIR = os.path.join(REPO_ROOT, "results", "raw")
PLOTS_DIR = os.path.join(REPO_ROOT, "results", "plots")
REPORT_MD = os.path.join(REPO_ROOT, "results", "BENCHMARK_REPORT.md")
SUMMARY_JSON = os.path.join(REPO_ROOT, "results", "raw", "benchmark_summary.json")

SEEDS = [42, 101, 202]
THREADS = 8
CPU_NAME = "AMD Ryzen 7 9800X3D 8-Core Processor"

DATASETS = {
    "mnist": {
        "display": "MNIST",
        "task": "vision",
        "train": "unified_tm/data/mnist/train.utmi",
        "test": "unified_tm/data/mnist/test.utmi",
        "val_split": 5000,
        "num_classes": 10,
        "class_names": [str(i) for i in range(10)],
        "args": [
            "--preset", "small", "--clauses", "28000", "--view", "2", "--k5", "1",
            "--batch", "32", "--T", "5200", "--jt-margin", "20800", "--S", "128",
            "--max-inc", "40", "--drop-den", "4",
            "--comb-tr-ep", "5", "--comb-tr-pct", "75", "--comb-tr-mult", "5",
            "--w-max-jr", "512", "--jr-swa-mode", "1", "--jr-drop-den", "8",
            "--flip", "0", "--max-shift", "1", "--max-deg", "6", "--jitter", "0", "--cutout", "4",
            "--epochs", "14", "--jr-epochs", "6", "--tta", "9",
        ],
    },
    "kmnist": {
        "display": "Kuzushiji-MNIST",
        "task": "vision",
        "train": "unified_tm/data/kmnist/train.utmi",
        "test": "unified_tm/data/kmnist/test.utmi",
        "val_split": 5000,
        "num_classes": 10,
        "class_names": ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"],
        "args": [
            "--preset", "small", "--clauses", "28000", "--view", "2", "--k5", "1",
            "--batch", "32", "--T", "5200", "--jt-margin", "20800", "--S", "128",
            "--max-inc", "40", "--drop-den", "4",
            "--comb-tr-ep", "5", "--comb-tr-pct", "75", "--comb-tr-mult", "5",
            "--w-max-jr", "512", "--jr-swa-mode", "1", "--jr-drop-den", "8",
            "--flip", "0", "--max-shift", "1", "--max-deg", "6", "--jitter", "0", "--cutout", "4",
            "--epochs", "14", "--jr-epochs", "6", "--tta", "9",
        ],
    },
    "fmnist": {
        "display": "Fashion-MNIST",
        "task": "vision",
        "train": "unified_tm/data/fmnist/train.utmi",
        "test": "unified_tm/data/fmnist/test.utmi",
        "val_split": 5000,
        "num_classes": 10,
        "class_names": ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                        "Sandal", "Shirt", "Sneaker", "Bag", "Boot"],
        "args": [
            "--preset", "small", "--clauses", "28000", "--view", "2", "--k5", "1",
            "--batch", "32", "--T", "5200", "--jt-margin", "20800", "--S", "128",
            "--max-inc", "40", "--drop-den", "4",
            "--comb-tr-ep", "5", "--comb-tr-pct", "75", "--comb-tr-mult", "5",
            "--w-max-jr", "512", "--jr-swa-mode", "1", "--jr-drop-den", "8",
            "--flip", "1", "--max-shift", "2", "--max-deg", "6", "--jitter", "0", "--cutout", "4",
            "--epochs", "16", "--jr-epochs", "8", "--tta", "10",
        ],
    },
    "imdb": {
        "display": "IMDb Sentiment",
        "task": "sparse",
        "train": "unified_tm/data/imdb/train.utms",
        "test": "unified_tm/data/imdb/test.utms",
        "val_split": 2500,
        "num_classes": 2,
        "class_names": ["Neg", "Pos"],
        "args": [
            "--clauses", "1000", "--T", "400", "--S", "32", "--max-inc", "1500",
            "--grade-cap", "64", "--min-match", "1", "--drop-den", "4", "--fdrop-den", "4",
            "--w-max", "128", "--epochs", "16", "--jr-epochs", "4",
        ],
    },
    "amazon_clean": {
        "display": "Amazon Sales (20% Train Noise, Clean Test)",
        "task": "sparse",
        "train": "unified_tm/data/amazon_sales/train_noisy20_cleantest.utms",
        "test": "unified_tm/data/amazon_sales/test_clean.utms",
        "val_split": 1000,
        "num_classes": 5,
        "class_names": ["1-star", "2-star", "3-star", "4-star", "5-star"],
        "args": [
            "--clauses", "400", "--T", "200", "--S", "32", "--max-inc", "200",
            "--grade-cap", "16", "--min-match", "1", "--drop-den", "4", "--fdrop-den", "8",
            "--w-max", "128", "--epochs", "16", "--jr-epochs", "4",
        ],
    },
    "amazon_noisy": {
        "display": "Amazon Sales (20% Train+Test Noise, FPTM Protocol)",
        "task": "sparse",
        "train": "unified_tm/data/amazon_sales/train_noisy20.utms",
        "test": "unified_tm/data/amazon_sales/test_noisy20.utms",
        "val_split": 1000,
        "num_classes": 5,
        "class_names": ["1-star", "2-star", "3-star", "4-star", "5-star"],
        "args": [
            "--clauses", "400", "--T", "200", "--S", "32", "--max-inc", "200",
            "--grade-cap", "16", "--min-match", "1", "--drop-den", "4", "--fdrop-den", "8",
            "--w-max", "128", "--epochs", "16", "--jr-epochs", "4",
        ],
    },
    "cifar10": {
        "display": "CIFAR-10",
        "task": "vision",
        "train": "unified_tm/data/cifar10/train.utmi",
        "test": "unified_tm/data/cifar10/test.utmi",
        "val_split": 5000,
        "num_classes": 10,
        "class_names": ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
        "args": [
            "--preset", "small", "--clauses", "56000", "--view", "2", "--k5", "1",
            "--batch", "32", "--T", "10400", "--jt-margin", "41600", "--S", "128",
            "--max-inc", "40", "--drop-den", "4",
            "--comb-tr-ep", "5", "--comb-tr-pct", "75", "--comb-tr-mult", "5",
            "--w-max-jr", "512", "--jr-swa-mode", "1", "--jr-drop-den", "8",
            "--flip", "1", "--max-shift", "2", "--max-deg", "6", "--jitter", "1", "--cutout", "6",
            "--epochs", "22", "--jr-epochs", "12", "--tta", "14",
        ],
    },
    "cifar100": {
        "display": "CIFAR-100",
        "task": "vision",
        "train": "unified_tm/data/cifar100/train.utmi",
        "test": "unified_tm/data/cifar100/test.utmi",
        "val_split": 5000,
        "num_classes": 100,
        "class_names": [f"c{i}" for i in range(100)],
        "args": [
            "--preset", "small", "--clauses", "56000", "--view", "2", "--k5", "1",
            "--batch", "32", "--T", "5200", "--jt-margin", "20800", "--S", "128",
            "--max-inc", "40", "--drop-den", "4",
            "--comb-tr-ep", "5", "--comb-tr-pct", "75", "--comb-tr-mult", "5",
            "--w-max-jr", "512", "--jr-swa-mode", "1", "--jr-drop-den", "8",
            "--flip", "1", "--max-shift", "2", "--max-deg", "6", "--jitter", "1", "--cutout", "6",
            "--epochs", "22", "--jr-epochs", "10", "--tta", "14",
        ],
    },
    "tiny_imagenet": {
        "display": "Tiny-ImageNet-200",
        "task": "vision",
        "train": "unified_tm/data/tiny_imagenet/train.utmi",
        "test": "unified_tm/data/tiny_imagenet/test.utmi",
        "val_split": 5000,
        "num_classes": 200,
        "class_names": [f"c{i}" for i in range(200)],
        "args": [
            "--preset", "small", "--clauses", "56000", "--view", "2", "--k5", "1",
            "--batch", "64", "--T", "4000", "--jt-margin", "16000", "--S", "128",
            "--max-inc", "40", "--drop-den", "4",
            "--comb-tr-ep", "5", "--comb-tr-pct", "75", "--comb-tr-mult", "5",
            "--w-max-jr", "512", "--jr-swa-mode", "1", "--jr-drop-den", "8",
            "--flip", "1", "--max-shift", "2", "--max-deg", "6", "--jitter", "1", "--cutout", "8",
            "--epochs", "16", "--jr-epochs", "6", "--tta", "10",
        ],
    },
}


def get_git_hash():
    return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_labels(path, is_sparse, tail_n=None):
    with open(os.path.join(REPO_ROOT, path), "rb") as f:
        magic = f.read(4)
        if is_sparse:
            assert magic == b"UTMS"
            N, D, nc, nnz = struct.unpack("<3iq", f.read(20))
            y = np.frombuffer(f.read(4 * N), dtype=np.int32).copy()
        else:
            assert magic == b"UTMI"
            N, H, W, C, nc = struct.unpack("<5i", f.read(20))
            y = np.frombuffer(f.read(N), dtype=np.uint8).astype(np.int32)
    return y[-tail_n:] if tail_n else y


def load_score_table(path):
    with open(path, "rb") as f:
        N, C = struct.unpack("<2i", f.read(8))
        arr = np.frombuffer(f.read(4 * N * C), dtype=np.int32).reshape(N, C).copy()
    return arr


def score_metrics(scores, labels):
    N, C = scores.shape
    order = np.argsort(-scores, axis=1)
    preds = order[:, 0]
    top1 = 100.0 * np.mean(preds == labels)
    top2 = 100.0 * np.mean(np.any(order[:, :min(2, C)] == labels[:, None], axis=1))
    top5 = 100.0 * np.mean(np.any(order[:, :min(5, C)] == labels[:, None], axis=1))

    # Confusion matrix & per-class accuracy & Macro-F1
    cm = np.zeros((C, C), dtype=np.int64)
    np.add.at(cm, (labels, preds), 1)
    per_cls_acc = []
    f1s = []
    for c in range(C):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        denom_acc = tp + fn
        per_cls_acc.append(100.0 * tp / denom_acc if denom_acc > 0 else 0.0)
        denom_f1 = 2 * tp + fp + fn
        f1s.append(100.0 * (2 * tp) / denom_f1 if denom_f1 > 0 else 0.0)
    macro_f1 = float(np.mean(f1s))

    # Abstention via margin = s_top1 - s_top2
    s_sorted = np.take_along_axis(scores, order, axis=1)
    margins = s_sorted[:, 0] - s_sorted[:, 1]
    correct = (preds == labels)
    # Report answered accuracy at 10%, 20%, 30% abstention
    abst = {}
    for ab_pct in (10, 20, 30):
        thresh = np.percentile(margins, ab_pct)
        answered = margins >= thresh
        cov = 100.0 * np.mean(answered)
        acc_ans = 100.0 * np.mean(correct[answered]) if np.any(answered) else 0.0
        abst[f"ab{ab_pct}"] = {"abstention_pct": 100.0 - cov, "coverage_pct": cov, "answered_acc": acc_ans}

    return {
        "top1": float(top1),
        "top2": float(top2),
        "top5": float(top5),
        "macro_f1": macro_f1,
        "per_class_acc": [round(x, 2) for x in per_cls_acc],
        "per_class_min": float(np.min(per_cls_acc)),
        "per_class_max": float(np.max(per_cls_acc)),
        "abstention": abst,
        "cm": cm.tolist() if C <= 10 else None,
    }


def load_summary():
    if os.path.exists(SUMMARY_JSON):
        with open(SUMMARY_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"meta": {"cpu": CPU_NAME, "threads": THREADS, "git_hash": get_git_hash()}, "datasets": {}, "scaling": {}, "robustness": {}, "repro_check": {}}


def save_summary(data):
    os.makedirs(RAW_DIR, exist_ok=True)
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_bit_exact_check():
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(RAW_DIR, exist_ok=True)
    results = {}
    for tag, cmd_base in [
        ("vision_mnist_2ep", [
            UTM_EXE, "--task", "vision",
            "--train", "unified_tm/data/mnist/train.utmi",
            "--test", "unified_tm/data/mnist/test.utmi",
            "--val-split", "5000", "--train-frac", "0.05", "--final-only", "1",
            "--preset", "tiny", "--clauses", "4000", "--view", "2", "--k5", "1",
            "--T", "1000", "--epochs", "2", "--jr-epochs", "1", "--tta", "1",
            "--threads", str(THREADS), "--seed", "42",
        ]),
        ("sparse_amazon_2ep", [
            UTM_EXE, "--task", "sparse",
            "--train", "unified_tm/data/amazon_sales/train_noisy20_cleantest.utms",
            "--test", "unified_tm/data/amazon_sales/test_clean.utms",
            "--val-split", "1000", "--final-only", "1",
            "--clauses", "200", "--T", "150", "--epochs", "2", "--jr-epochs", "1",
            "--threads", str(THREADS), "--seed", "42",
        ]),
    ]:
        hashes, score_hashes = [], []
        for rep in (1, 2):
            ck = os.path.join(CKPT_DIR, f"repro_{tag}_r{rep}.ckpt")
            sc = os.path.join(RAW_DIR, f"repro_{tag}_r{rep}_scores.bin")
            cmd = cmd_base + ["--save", ck, "--save-scores-1x", sc]
            subprocess.run(cmd, cwd=REPO_ROOT, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            hashes.append(sha256_file(ck))
            score_hashes.append(sha256_file(sc))
            os.remove(ck)
            os.remove(sc)
        exact = (hashes[0] == hashes[1]) and (score_hashes[0] == score_hashes[1])
        results[tag] = {"bit_exact": exact, "ckpt_sha256": hashes[0], "scores_sha256": score_hashes[0]}
        print(f"[REPRO] {tag}: bit_exact={exact} sha256={hashes[0][:16]}...")
    return results


def run_dataset(ds_key, seeds=SEEDS):
    cfg = DATASETS[ds_key]
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(RAW_DIR, exist_ok=True)
    is_sparse = (cfg["task"] == "sparse")
    y_val = load_labels(cfg["train"], is_sparse, tail_n=cfg["val_split"])
    y_te = load_labels(cfg["test"], is_sparse)

    summary = load_summary()
    summary["meta"]["git_hash"] = get_git_hash()
    ds_entry = summary["datasets"].get(ds_key, {
        "display": cfg["display"],
        "task": cfg["task"],
        "num_classes": cfg["num_classes"],
        "val_split": cfg["val_split"],
        "config": " ".join(cfg["args"]),
        "runs": {},
    })

    for seed in seeds:
        skey = str(seed)
        prefix = os.path.join(RAW_DIR, f"{ds_key}_s{seed}")
        ckpt_path = os.path.join(CKPT_DIR, f"{ds_key}_s{seed}.ckpt")
        log_path = f"{prefix}.log"
        curve_path = f"{prefix}_curve.csv"
        bench_path = f"{prefix}_bench.json"
        diag_path = f"{prefix}_diag.json"
        rules_path = f"{prefix}_rules.json"
        val_1x_path = f"{prefix}_val_1x.bin"
        val_tta_path = f"{prefix}_val_tta.bin"
        te_1x_path = f"{prefix}_test_1x.bin"
        te_tta_path = f"{prefix}_test_tta.bin"

        cmd = [
            UTM_EXE,
            "--task", cfg["task"],
            "--train", cfg["train"],
            "--test", cfg["test"],
            "--val-split", str(cfg["val_split"]),
            "--final-only", "1",
            "--threads", str(THREADS),
            "--seed", str(seed),
            "--save", ckpt_path,
            "--curve-csv", curve_path,
            "--bench-json", bench_path,
            "--diag", diag_path,
            "--save-val-scores-1x", val_1x_path,
            "--save-scores-1x", te_1x_path,
        ] + cfg["args"]
        if not is_sparse:
            cmd += ["--save-val-scores", val_tta_path, "--save-scores", te_tta_path]
        if seed == seeds[0]:
            cmd += ["--dump-rules", rules_path]

        print(f"\n[RUN] {ds_key} seed={seed} -> {log_path}", flush=True)
        t0 = time.time()
        try:
            with open(log_path, "w", encoding="utf-8") as lf:
                proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=lf, stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                raise RuntimeError(f"utm.exe exited with code {proc.returncode}")

            with open(bench_path, "r", encoding="utf-8") as f:
                bench = json.load(f)
            with open(diag_path, "r", encoding="utf-8") as f:
                diag = json.load(f)

            val_1x_m = score_metrics(load_score_table(val_1x_path), y_val)
            te_1x_m = score_metrics(load_score_table(te_1x_path), y_te)
            if not is_sparse and os.path.exists(te_tta_path):
                val_tta_m = score_metrics(load_score_table(val_tta_path), y_val)
                te_tta_m = score_metrics(load_score_table(te_tta_path), y_te)
            else:
                val_tta_m = val_1x_m
                te_tta_m = te_1x_m

            run_rec = {
                "status": "ok",
                "seed": seed,
                "git_hash": get_git_hash(),
                "ckpt_sha256": sha256_file(ckpt_path),
                "wall_s": round(time.time() - t0, 2),
                "bench": bench,
                "diag": diag,
                "val_1x": val_1x_m,
                "val_tta": val_tta_m,
                "test_1x": te_1x_m,
                "test_tta": te_tta_m,
            }
            ds_entry["runs"][skey] = run_rec
            print(
                f"  [OK] {ds_key} s={seed} | VAL 1x={val_1x_m['top1']:.2f}% TTA={val_tta_m['top1']:.2f}% "
                f"| TEST 1x={te_1x_m['top1']:.2f}% TTA={te_tta_m['top1']:.2f}% (Top5={te_tta_m['top5']:.2f}%, F1={te_tta_m['macro_f1']:.2f}%) "
                f"| {bench['stripped_bytes']/1048576.0:.2f} MB | {bench['total_train_s']:.1f}s | sha={run_rec['ckpt_sha256'][:12]}",
                flush=True,
            )
        except Exception as e:
            ds_entry["runs"][skey] = {"status": "failed", "seed": seed, "error": str(e)}
            print(f"  [FAIL] {ds_key} s={seed}: {e}", flush=True)

        summary["datasets"][ds_key] = ds_entry
        save_summary(summary)
        write_markdown_report(summary)


def fmt_ms(vals, dec=2):
    if not vals:
        return "—"
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 1:
        return f"{arr[0]:.{dec}f}"
    return f"{arr.mean():.{dec}f} ± {arr.std(ddof=0):.{dec}f}"


def write_markdown_report(summary):
    meta = summary.get("meta", {})
    lines = [
        "# Unified Ternary Tsetlin Machine — Full Benchmark Report",
        "",
        f"- **Engine:** `unified_tm` (`UnifiedVisionTM` Dual-View 60/40 + Bit-Exact Harley-Seal CSA for vision; `SparseFuzzyTM` inverted-index for sparse text/tabular)",
        f"- **Hardware:** `{meta.get('cpu', CPU_NAME)}` (`{meta.get('threads', THREADS)}` threads, `/arch:AVX2`, 100% pure integer)",
        f"- **Git Hash:** `{meta.get('git_hash', '')}`",
        f"- **Protocol:** 3 fixed seeds (`42, 101, 202`), held-out validation split, test evaluated once at pre-fixed final round (zero peak picking). All raw logs/scores in `results/raw/`, figures in `results/plots/`.",
        "",
    ]

    # Bit-exact reproducibility check
    repro = summary.get("repro_check", {})
    if repro:
        lines += [
            "## 0. Bit-Exact Reproducibility Verification",
            "",
            "| Smoke Test | Bit-Exact Across 2 Runs | Checkpoint SHA-256 | Scores SHA-256 |",
            "|---|---|---|---|",
        ]
        for k, v in repro.items():
            lines.append(f"| `{k}` | **{'PASS' if v['bit_exact'] else 'FAIL'}** | `{v['ckpt_sha256'][:16]}...` | `{v['scores_sha256'][:16]}...` |")
        lines.append("")

    ds_order = ["mnist", "kmnist", "fmnist", "imdb", "amazon_clean", "amazon_noisy", "cifar10", "cifar100", "tiny_imagenet"]
    present = [k for k in ds_order if k in summary.get("datasets", {})]

    # Table 1: Accuracy
    lines += [
        "## 1. Accuracy (Mean ± Std over 3 Seeds; Validation & Test Separate)",
        "",
        "| Dataset | Model | Val 1× Top-1 (%) | Val TTA Top-1 (%) | Test 1× Top-1 (%) | Test TTA Top-1 (%) | Test Top-2 (%) | Test Top-5 (%) | Test Macro-F1 (%) | Per-Class Min/Max (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dk in present:
        d = summary["datasets"][dk]
        ok_runs = [r for r in d["runs"].values() if r.get("status") == "ok"]
        if not ok_runs:
            lines.append(f"| {d['display']} | `{d['task']}` | FAILED | — | — | — | — | — | — | — |")
            continue
        mname = "Dual-View CSA" if d["task"] == "vision" else "SparseFuzzyTM"
        v1 = fmt_ms([r["val_1x"]["top1"] for r in ok_runs])
        vt = fmt_ms([r["val_tta"]["top1"] for r in ok_runs]) if d["task"] == "vision" else "—"
        t1 = fmt_ms([r["test_1x"]["top1"] for r in ok_runs])
        tt = fmt_ms([r["test_tta"]["top1"] for r in ok_runs]) if d["task"] == "vision" else "—"
        t2 = fmt_ms([r["test_tta"]["top2"] for r in ok_runs])
        t5 = fmt_ms([r["test_tta"]["top5"] for r in ok_runs])
        mf1 = fmt_ms([r["test_tta"]["macro_f1"] for r in ok_runs])
        pmin = np.mean([r["test_tta"]["per_class_min"] for r in ok_runs])
        pmax = np.mean([r["test_tta"]["per_class_max"] for r in ok_runs])
        lines.append(f"| {d['display']} | `{mname}` | {v1} | {vt} | {t1} | **{tt if d['task']=='vision' else t1}** | {t2} | {t5} | {mf1} | {pmin:.1f} / {pmax:.1f} |")
    lines.append("")

    # Table 2: Efficiency
    lines += [
        "## 2. Efficiency & Footprint",
        "",
        "| Dataset | Clauses (K) | Avg Lits / Clause | Train TA (MB) | Stripped Size (MB) | Stripped Bits | Peak RAM (MB) | Train Time (s) | s / Epoch | Inf 1× (img/s, ms) | Inf TTA (img/s, ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dk in present:
        d = summary["datasets"][dk]
        ok_runs = [r for r in d["runs"].values() if r.get("status") == "ok"]
        if not ok_runs:
            continue
        b0 = ok_runs[0]["bench"]
        K = b0["K"]
        avgl = fmt_ms([r["bench"]["avg_lits"] for r in ok_runs], 1)
        ta_mb = b0["train_ta_bytes"] / 1048576.0
        st_mb = fmt_ms([r["bench"]["stripped_bytes"] / 1048576.0 for r in ok_runs], 2)
        st_bits = int(np.mean([r["bench"]["stripped_bits"] for r in ok_runs]))
        rss = fmt_ms([r["bench"]["peak_rss_mb"] for r in ok_runs], 1)
        ttot = fmt_ms([r["bench"]["total_train_s"] for r in ok_runs], 1)
        spe = fmt_ms([r["bench"]["sec_per_ep"] for r in ok_runs], 2)
        ips1 = np.mean([r["bench"]["inf_1x_ips"] for r in ok_runs])
        ms1 = np.mean([r["bench"]["inf_1x_ms"] for r in ok_runs])
        if d["task"] == "vision":
            ipst = np.mean([r["bench"]["inf_tta_ips"] for r in ok_runs])
            mst = np.mean([r["bench"]["inf_tta_ms"] for r in ok_runs])
            tta_str = f"{ipst:.0f} ({mst:.2f} ms)"
        else:
            tta_str = "—"
        lines.append(f"| {d['display']} | {K:,} | {avgl} | {ta_mb:.2f} | {st_mb} | {st_bits:,} | {rss} | {ttot} | {spe} | {ips1:.0f} ({ms1:.2f} ms) | {tta_str} |")
    lines.append("")

    # Table 3: Inside the Model
    lines += [
        "## 3. Inside the Model (Sparsity, Kleene-0 Unknown Rate, LOO Ablation & Abstention)",
        "",
        "| Dataset | Active Clauses / Img (% of K) | Kleene-0 Rate (%) | View LOO Drop (V0 / V1) | Top Head LOO Drops | Acc @ 10% Abst. | Acc @ 20% Abst. | Acc @ 30% Abst. |",
        "|---|---:|---:|---|---|---:|---:|---:|",
    ]
    for dk in present:
        d = summary["datasets"][dk]
        ok_runs = [r for r in d["runs"].values() if r.get("status") == "ok"]
        if not ok_runs:
            continue
        act_m = np.mean([r["diag"]["active_clauses_mean"] for r in ok_runs])
        act_p = np.mean([r["diag"]["active_clauses_pct"] for r in ok_runs])
        kz = np.mean([r["diag"]["kleene_zero_pct"] for r in ok_runs])
        ab10 = fmt_ms([r["test_tta"]["abstention"]["ab10"]["answered_acc"] for r in ok_runs])
        ab20 = fmt_ms([r["test_tta"]["abstention"]["ab20"]["answered_acc"] for r in ok_runs])
        ab30 = fmt_ms([r["test_tta"]["abstention"]["ab30"]["answered_acc"] for r in ok_runs])
        if d["task"] == "vision" and "views" in ok_runs[0]["diag"]:
            v0d = np.mean([r["diag"]["views"]["v0"]["loo_drop"] for r in ok_runs])
            v1d = np.mean([r["diag"]["views"].get("v1", {}).get("loo_drop", 0.0) for r in ok_runs])
            v_str = f"V0: {v0d:+.2f}% / V1: {v1d:+.2f}%"
            h_drops = {}
            for h in ("hires", "hires2", "mid", "coarse", "wide", "pyr"):
                h_drops[h] = float(np.mean([r["diag"]["heads"][h]["loo_drop"] for r in ok_runs]))
            top_h = sorted(h_drops.items(), key=lambda x: -x[1])[:3]
            h_str = ", ".join(f"{k}:{v:+.2f}%" for k, v in top_h)
        else:
            v_str = "Single Sparse"
            h_str = f"avg_nnz={np.mean([r['diag'].get('avg_active_features', 0.0) for r in ok_runs]):.1f}"
        lines.append(f"| {d['display']} | {act_m:.0f} ({act_p:.1f}%) | {kz:.1f}% | {v_str} | {h_str} | {ab10}% | {ab20}% | {ab30}% |")
    lines.append("")

    # Table 4: Per-Seed Reproducibility & Checksums
    lines += [
        "## 4. Reproducibility Ledger (Git Hash, Seeds, Model SHA-256, Full Config)",
        "",
        "| Dataset | Seed | Git Hash | Val 1× / TTA (%) | Test 1× / TTA (%) | Checkpoint SHA-256 (prefix) | Config |",
        "|---|---:|---|---:|---:|---|---|",
    ]
    for dk in present:
        d = summary["datasets"][dk]
        for sk, r in sorted(d["runs"].items(), key=lambda x: int(x[0])):
            if r.get("status") != "ok":
                lines.append(f"| {d['display']} | {sk} | — | FAILED | {r.get('error','')} | — | `{d['config']}` |")
                continue
            vt = f"{r['val_1x']['top1']:.2f} / {r['val_tta']['top1']:.2f}" if d["task"] == "vision" else f"{r['val_1x']['top1']:.2f} / —"
            tt = f"{r['test_1x']['top1']:.2f} / {r['test_tta']['top1']:.2f}" if d["task"] == "vision" else f"{r['test_1x']['top1']:.2f} / —"
            lines.append(f"| {d['display']} | {sk} | `{r['git_hash']}` | {vt} | {tt} | `{r['ckpt_sha256'][:16]}` | `{d['config']}` |")
    lines.append("")

    # Scaling table (if populated)
    sc = summary.get("scaling", {})
    if sc:
        lines += [
            "## 5. CIFAR-10 Scaling (Clauses & Training Fraction, Seed 42)",
            "",
            "| Sweep | Setting | Val 1× / TTA (%) | Test 1× / TTA (%) | Stripped (MB) | Train Time (s) |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for k, v in sc.items():
            lines.append(f"| {v['group']} | {v['label']} | {v['val_1x']:.2f} / {v['val_tta']:.2f} | {v['test_1x']:.2f} / {v['test_tta']:.2f} | {v['stripped_mb']:.2f} | {v['train_s']:.1f} |")
        lines.append("")

    # Robustness table (if populated)
    rob = summary.get("robustness", {})
    if rob:
        lines += [
            "## 6. Out-of-Distribution Robustness (CIFAR-10.1 & CIFAR-10-C)",
            "",
        ]
        if "cifar10_1" in rob:
            c101 = rob["cifar10_1"]
            lines.append(f"- **CIFAR-10.1 (v6, 2,000 images):** `1× = {fmt_ms(c101['acc_1x'])}%` (drop vs CIFAR-10 test: `{fmt_ms(c101['drop_1x'])}%`), `14× TTA = {fmt_ms(c101['acc_tta'])}%` (drop: `{fmt_ms(c101['drop_tta'])}%`).")
        if "cifar10_c" in rob:
            c10c = rob["cifar10_c"]
            lines.append(f"- **CIFAR-10-C (mean across all {c10c.get('n_corruptions', 15)} corruptions × 5 severities, 3 seeds):** `1× = {c10c['mean_all_1x']:.2f}%` (drop vs clean `1×`: `-{c10c['mean_drop_1x']:.2f}%`).")
            lines += [
                "",
                "| Corruption | Sev 1 (%) | Sev 2 (%) | Sev 3 (%) | Sev 4 (%) | Sev 5 (%) | Mean (%) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for cname, svals in sorted(c10c["by_corruption"].items()):
                lines.append(f"| `{cname}` | {svals[0]:.2f} | {svals[1]:.2f} | {svals[2]:.2f} | {svals[3]:.2f} | {svals[4]:.2f} | **{np.mean(svals):.2f}** |")
        lines.append("")

    # Per-Class Accuracy Appendix (for 10-class and sparse sets)
    lines += ["## 7. Per-Class Accuracy Breakdown (Test Set, Mean Over 3 Seeds)", ""]
    for dk in present:
        d = summary["datasets"][dk]
        ok_runs = [r for r in d["runs"].values() if r.get("status") == "ok"]
        if not ok_runs or d["num_classes"] > 10:
            continue
        names = DATASETS[dk]["class_names"]
        arr = np.mean([r["test_tta"]["per_class_acc"] for r in ok_runs], axis=0)
        lines.append(f"### {d['display']}")
        lines.append("| " + " | ".join(names) + " |")
        lines.append("|" + "|".join(["---:"] * len(names)) + "|")
        lines.append("| " + " | ".join(f"{v:.2f}%" for v in arr) + " |")
        lines.append("")

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro", action="store_true")
    ap.add_argument("--datasets", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--regen-md", action="store_true")
    args = ap.parse_args()

    if args.repro:
        res = run_bit_exact_check()
        s = load_summary()
        s["repro_check"] = res
        save_summary(s)
        write_markdown_report(s)

    for dk in args.datasets:
        run_dataset(dk, seeds=args.seeds)

    if args.regen_md:
        write_markdown_report(load_summary())


if __name__ == "__main__":
    main()
