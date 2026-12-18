"""CIFAR-10 Scaling (Clauses & Train Fraction) and OOD Robustness (CIFAR-10.1 & CIFAR-10-C).

Populates `scaling` and `robustness` in results/raw/benchmark_summary.json and
regenerates results/BENCHMARK_REPORT.md via bench_runner.write_markdown_report.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import bench_runner as br  # noqa: E402
from prepare_all_data import write_utm_img_bin  # noqa: E402

REPO_ROOT = br.REPO_ROOT
DATA_DIR = os.path.join(REPO_ROOT, "unified_tm", "data")
UTM_EXE = br.UTM_EXE
RAW_DIR = br.RAW_DIR
CKPT_DIR = br.CKPT_DIR
SEEDS = br.SEEDS

CIFAR10_C_STANDARD = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]


def download_file(url, dst, timeout=180):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"  [DL] {url} -> {dst}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dst, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    return dst


def run_scaling():
    summary = br.load_summary()
    sc = summary.get("scaling", {})
    tr_path = os.path.join(REPO_ROOT, "unified_tm", "data", "cifar10", "train.utmi")
    te_path = os.path.join(REPO_ROOT, "unified_tm", "data", "cifar10", "test.utmi")

    base_args = [
        "--task", "vision", "--train", tr_path, "--test", te_path,
        "--val-split", "5000", "--threads", str(br.THREADS), "--seed", "42",
        "--preset", "small", "--view", "2", "--k5", "1", "--batch", "32",
        "--S", "128", "--max-inc", "40", "--drop-den", "4",
        "--comb-tr-ep", "5", "--comb-tr-pct", "75", "--comb-tr-mult", "5",
        "--w-max-jr", "512", "--jr-swa-mode", "1", "--jr-drop-den", "8",
        "--flip", "1", "--max-shift", "2", "--max-deg", "6", "--jitter", "1", "--cutout", "6",
        "--epochs", "22", "--jr-epochs", "12", "--tta", "14", "--final-only", "1",
    ]

    # 1. Clause sweep: K in {7000, 14000, 28000, 56000} (T proportional to K)
    clause_specs = [
        ("K_7k",  "K = 7,000",  7000,  1300,  5200),
        ("K_14k", "K = 14,000", 14000, 2600, 10400),
        ("K_28k", "K = 28,000", 28000, 5200, 20800),
    ]
    for key, label, K, T, jm in clause_specs:
        if key in sc and sc[key].get("status") == "ok":
            print(f"[SKIP] scaling {key} already done.", flush=True)
            continue
        log_p = os.path.join(RAW_DIR, f"scale_{key}.log")
        bjson = os.path.join(RAW_DIR, f"scale_{key}_bench.json")
        cmd = [UTM_EXE] + base_args + [
            "--clauses", str(K), "--T", str(T), "--jt-margin", str(jm),
            "--bench-json", bjson,
        ]
        print(f"\n[SCALE] {label} -> {log_p}", flush=True)
        with open(log_p, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"Scaling {key} failed with rc={proc.returncode}")
        with open(bjson, "r", encoding="utf-8") as f:
            b = json.load(f)
        sc[key] = {
            "status": "ok",
            "group": "Clauses (K)",
            "label": label,
            "K": K,
            "train_frac": 1.0,
            "val_1x": b["val_1x"],
            "val_tta": b["val_tta"],
            "test_1x": b["test_1x"],
            "test_tta": b["test_tta"],
            "stripped_mb": b["stripped_bytes"] / 1048576.0,
            "train_s": b["total_train_s"],
        }
        print(f"  [OK] {label} | VAL={b['val_1x']:.2f}/{b['val_tta']:.2f}% | TEST={b['test_1x']:.2f}/{b['test_tta']:.2f}% | {sc[key]['stripped_mb']:.2f} MB | {b['total_train_s']:.1f}s", flush=True)
        summary["scaling"] = sc
        br.save_summary(summary)
        br.write_markdown_report(summary)

    # Add K=56,000 directly from verified cifar10 seed=42 run
    c10_s42 = summary["datasets"]["cifar10"]["runs"]["42"]
    sc["K_56k"] = {
        "status": "ok",
        "group": "Clauses (K)",
        "label": "K = 56,000",
        "K": 56000,
        "train_frac": 1.0,
        "val_1x": c10_s42["bench"]["val_1x"],
        "val_tta": c10_s42["bench"]["val_tta"],
        "test_1x": c10_s42["bench"]["test_1x"],
        "test_tta": c10_s42["bench"]["test_tta"],
        "stripped_mb": c10_s42["bench"]["stripped_bytes"] / 1048576.0,
        "train_s": c10_s42["bench"]["total_train_s"],
    }

    # 2. Training data fraction sweep at K=28,000: {10%, 25%, 50%, 100%}
    frac_specs = [
        ("frac_10", "10% (4,500 imgs)",  0.10),
        ("frac_25", "25% (11,250 imgs)", 0.25),
        ("frac_50", "50% (22,500 imgs)", 0.50),
    ]
    for key, label, frac in frac_specs:
        if key in sc and sc[key].get("status") == "ok":
            print(f"[SKIP] scaling {key} already done.", flush=True)
            continue
        log_p = os.path.join(RAW_DIR, f"scale_{key}.log")
        bjson = os.path.join(RAW_DIR, f"scale_{key}_bench.json")
        cmd = [UTM_EXE] + base_args + [
            "--clauses", "28000", "--T", "5200", "--jt-margin", "20800",
            "--train-frac", f"{frac:.4f}",
            "--bench-json", bjson,
        ]
        print(f"\n[SCALE] {label} (K=28k) -> {log_p}", flush=True)
        with open(log_p, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"Scaling {key} failed with rc={proc.returncode}")
        with open(bjson, "r", encoding="utf-8") as f:
            b = json.load(f)
        sc[key] = {
            "status": "ok",
            "group": "Train Data (K=28k)",
            "label": label,
            "K": 28000,
            "train_frac": frac,
            "val_1x": b["val_1x"],
            "val_tta": b["val_tta"],
            "test_1x": b["test_1x"],
            "test_tta": b["test_tta"],
            "stripped_mb": b["stripped_bytes"] / 1048576.0,
            "train_s": b["total_train_s"],
        }
        print(f"  [OK] {label} | VAL={b['val_1x']:.2f}/{b['val_tta']:.2f}% | TEST={b['test_1x']:.2f}/{b['test_tta']:.2f}% | {sc[key]['stripped_mb']:.2f} MB | {b['total_train_s']:.1f}s", flush=True)
        summary["scaling"] = sc
        br.save_summary(summary)
        br.write_markdown_report(summary)

    # Reuse K_28k for 100% data fraction
    sc["frac_100"] = dict(sc["K_28k"])
    sc["frac_100"]["group"] = "Train Data (K=28k)"
    sc["frac_100"]["label"] = "100% (45,000 imgs)"
    summary["scaling"] = sc
    br.save_summary(summary)
    br.write_markdown_report(summary)
    print("\n[DONE] CIFAR-10 scaling sweeps complete.", flush=True)


def run_cifar10_1():
    summary = br.load_summary()
    rob = summary.get("robustness", {})
    c101_dir = os.path.join(DATA_DIR, "cifar10_1")
    utmi_path = os.path.join(c101_dir, "test.utmi")
    if not os.path.exists(utmi_path):
        d_npy = download_file(
            "https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_data.npy",
            os.path.join(c101_dir, "cifar10.1_v6_data.npy"),
        )
        l_npy = download_file(
            "https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_labels.npy",
            os.path.join(c101_dir, "cifar10.1_v6_labels.npy"),
        )
        imgs = np.load(d_npy)
        lbls = np.load(l_npy).astype(np.uint8)
        assert imgs.shape == (2000, 32, 32, 3), f"Unexpected CIFAR-10.1 shape: {imgs.shape}"
        assert lbls.shape == (2000,), f"Unexpected CIFAR-10.1 labels: {lbls.shape}"
        write_utm_img_bin(utmi_path, imgs, lbls, 10)

    acc_1x_list, acc_tta_list = [], []
    drop_1x_list, drop_tta_list = [], []
    per_seed = {}

    for seed in SEEDS:
        ckpt = os.path.join(CKPT_DIR, f"cifar10_s{seed}.ckpt")
        bjson = os.path.join(RAW_DIR, f"rob_cifar10_1_s{seed}_bench.json")
        log_p = os.path.join(RAW_DIR, f"rob_cifar10_1_s{seed}.log")
        cmd = [
            UTM_EXE, "--task", "vision", "--train", utmi_path, "--test", utmi_path,
            "--load", ckpt, "--preset", "small", "--clauses", "56000", "--view", "2", "--k5", "1",
            "--flip", "1", "--epochs", "0", "--jr-epochs", "0", "--tta", "14",
            "--final-only", "1", "--threads", str(br.THREADS), "--bench-json", bjson,
        ]
        print(f"[ROB] CIFAR-10.1 seed={seed}", flush=True)
        with open(log_p, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"CIFAR-10.1 eval failed for seed={seed}, rc={proc.returncode}")
        with open(bjson, "r", encoding="utf-8") as f:
            b = json.load(f)
        clean_r = summary["datasets"]["cifar10"]["runs"][str(seed)]
        c_1x = clean_r["test_1x"]["top1"]
        c_tta = clean_r["test_tta"]["top1"]
        a1 = b["test_1x"]
        at = b["test_tta"]
        acc_1x_list.append(a1)
        acc_tta_list.append(at)
        drop_1x_list.append(c_1x - a1)
        drop_tta_list.append(c_tta - at)
        per_seed[str(seed)] = {"acc_1x": a1, "acc_tta": at, "drop_1x": c_1x - a1, "drop_tta": c_tta - at}
        print(f"  [OK] s={seed}: 1x={a1:.2f}% (drop {c_1x-a1:+.2f}%) | 14x={at:.2f}% (drop {c_tta-at:+.2f}%)", flush=True)

    rob["cifar10_1"] = {
        "n_images": 2000,
        "acc_1x": acc_1x_list,
        "acc_tta": acc_tta_list,
        "drop_1x": drop_1x_list,
        "drop_tta": drop_tta_list,
        "per_seed": per_seed,
    }
    summary["robustness"] = rob
    br.save_summary(summary)
    br.write_markdown_report(summary)
    print("[DONE] CIFAR-10.1 evaluation complete.", flush=True)


def run_cifar10_c():
    summary = br.load_summary()
    rob = summary.get("robustness", {})
    c10c_dir = os.path.join(DATA_DIR, "cifar10_c")
    os.makedirs(c10c_dir, exist_ok=True)
    hf_base = "https://huggingface.co/datasets/YashP54/cifar10-c/resolve/main"

    lbl_path = download_file(f"{hf_base}/labels.npy", os.path.join(c10c_dir, "labels.npy"))
    labels = np.load(lbl_path).astype(np.uint8)
    assert labels.shape == (50000,), f"Unexpected CIFAR-10-C labels shape: {labels.shape}"

    existing = rob.get("cifar10_c", {})
    by_corr = existing.get("by_corruption", {})
    by_corr_std = existing.get("by_corruption_std", {})
    per_seed_all = existing.get("per_seed", {})

    clean_1x_mean = float(np.mean([summary["datasets"]["cifar10"]["runs"][str(s)]["test_1x"]["top1"] for s in SEEDS]))

    for cname in CIFAR10_C_STANDARD:
        if cname in by_corr and len(by_corr[cname]) == 5 and cname in by_corr_std:
            print(f"[SKIP] CIFAR-10-C {cname} already done.", flush=True)
            continue

        npy_p = download_file(f"{hf_base}/{cname}.npy", os.path.join(c10c_dir, f"{cname}.npy"))
        imgs = np.load(npy_p)
        assert imgs.shape == (50000, 32, 32, 3), f"Unexpected shape for {cname}: {imgs.shape}"
        utmi_p = os.path.join(c10c_dir, f"{cname}.utmi")
        write_utm_img_bin(utmi_p, imgs, labels, 10)
        del imgs

        seed_sevs = []
        per_seed_all[cname] = {}
        for seed in SEEDS:
            ckpt = os.path.join(CKPT_DIR, f"cifar10_s{seed}.ckpt")
            sc_p = os.path.join(c10c_dir, f"tmp_{cname}_s{seed}.bin")
            log_p = os.path.join(RAW_DIR, f"rob_c10c_{cname}_s{seed}.log")
            cmd = [
                UTM_EXE, "--task", "vision", "--train", utmi_p, "--test", utmi_p,
                "--load", ckpt, "--preset", "small", "--clauses", "56000", "--view", "2", "--k5", "1",
                "--flip", "1", "--epochs", "0", "--jr-epochs", "0", "--tta", "1",
                "--final-only", "1", "--threads", str(br.THREADS),
                "--save-scores-1x", sc_p,
            ]
            with open(log_p, "w", encoding="utf-8") as lf:
                proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                raise RuntimeError(f"CIFAR-10-C {cname} seed={seed} failed rc={proc.returncode}")
            scores = br.load_score_table(sc_p)
            preds = np.argmax(scores, axis=1)
            sevs = []
            for sev in range(5):
                s0, s1 = sev * 10000, (sev + 1) * 10000
                acc = 100.0 * float(np.mean(preds[s0:s1] == labels[s0:s1]))
                sevs.append(acc)
            seed_sevs.append(sevs)
            per_seed_all[cname][str(seed)] = sevs
            if os.path.exists(sc_p):
                os.remove(sc_p)

        arr = np.array(seed_sevs)  # (3, 5)
        by_corr[cname] = [float(x) for x in np.mean(arr, axis=0)]
        by_corr_std[cname] = [float(x) for x in np.std(arr, axis=0)]
        print(f"  [OK] {cname:18s} | sev1..5 = {[round(x, 2) for x in by_corr[cname]]} | mean = {np.mean(by_corr[cname]):.2f}%", flush=True)

        # Clean up large temporary files after evaluating all 3 seeds to keep disk lean
        for p in (utmi_p, npy_p):
            if os.path.exists(p):
                os.remove(p)

        all_vals = [v for vals in by_corr.values() for v in vals]
        mean_all = float(np.mean(all_vals))
        rob["cifar10_c"] = {
            "n_corruptions": len(by_corr),
            "seeds": SEEDS,
            "clean_1x_mean": clean_1x_mean,
            "mean_all_1x": mean_all,
            "mean_drop_1x": clean_1x_mean - mean_all,
            "by_corruption": by_corr,
            "by_corruption_std": by_corr_std,
            "per_seed": per_seed_all,
        }
        summary["robustness"] = rob
        br.save_summary(summary)
        br.write_markdown_report(summary)

    print(f"\n[DONE] CIFAR-10-C complete: mean 1x = {rob['cifar10_c']['mean_all_1x']:.2f}% (drop {rob['cifar10_c']['mean_drop_1x']:+.2f}%).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaling", action="store_true")
    ap.add_argument("--c101", action="store_true")
    ap.add_argument("--c10c", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.all or args.scaling:
        run_scaling()
    if args.all or args.c101:
        run_cifar10_1()
    if args.all or args.c10c:
        run_cifar10_c()


if __name__ == "__main__":
    main()
