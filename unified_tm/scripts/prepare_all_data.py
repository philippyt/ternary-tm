"""Reproducible downloader & binary formatter for all 7 Unified-TM benchmarks:
  1. MNIST           (28x28x1, 10 classes, 60k/10k)
  2. Kuzushiji-MNIST (28x28x1, 10 classes, 60k/10k)
  3. Fashion-MNIST   (28x28x1, 10 classes, 60k/10k)
  4. CIFAR-10        (32x32x3, 10 classes, 50k/10k)
  5. CIFAR-100       (32x32x3, 100 classes, 50k/10k)
  6. IMDb Sentiment  (25k/25k, 1-4 grams SelectKBest(chi2) fit strictly on train -> sparse CSR binary)
  7. Amazon Sales    (exact GraphTM/FPTM karkavelrajaj/amazon-sales-dataset, 10x expanded, 20% noise,
                      saved under BOTH Protocol A [noisy test, exact FPTM] and Protocol B [clean test, 20% train noise])

All outputs live in unified_tm/data/ (gitignored).
"""
import argparse
import gzip
import os
import struct
import tarfile
import urllib.request
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)


def download_file(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"  Downloading {url} -> {dst}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    return dst


def write_utm_img_bin(path, images_nhwc_u8, labels_u8, num_classes):
    """Unified pure-binary image format:
       Header: magic='UTMI' (4B), N (i32), H (i32), W (i32), C (i32), num_classes (i32)
       Body:   labels[N] (uint8), pixels[N * C * H * W] (uint8, CHW per image!)
    """
    N, H, W, C = images_nhwc_u8.shape
    imgs_nchw = np.ascontiguousarray(np.transpose(images_nhwc_u8, (0, 3, 1, 2)), dtype=np.uint8)
    lbls = np.ascontiguousarray(labels_u8, dtype=np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"UTMI")
        f.write(struct.pack("<5i", N, H, W, C, num_classes))
        f.write(lbls.tobytes())
        f.write(imgs_nchw.tobytes())
    print(f"  Wrote {path}: N={N} ({H}x{W}x{C}, {num_classes} cls)")


def write_utm_sparse_bin(path, csr_mat, labels_i32, num_classes):
    """Unified pure-binary sparse CSR format:
       Header: magic='UTMS' (4B), N (i32), D (i32), num_classes (i32), nnz (i64)
       Body:   labels[N] (int32), indptr[N+1] (int64), indices[nnz] (uint32)
    """
    csr = csr_mat.tocsr()
    N, D = csr.shape
    indptr = np.ascontiguousarray(csr.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(csr.indices, dtype=np.uint32)
    lbls = np.ascontiguousarray(labels_i32, dtype=np.int32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"UTMS")
        f.write(struct.pack("<3iq", N, D, num_classes, len(indices)))
        f.write(lbls.tobytes())
        f.write(indptr.tobytes())
        f.write(indices.tobytes())
    print(f"  Wrote {path}: N={N}, D={D}, cls={num_classes}, avg_nnz={len(indices)/max(1,N):.1f}")


def read_idx_images(gz_path):
    with gzip.open(gz_path, "rb") as f:
        magic, n, h, w = struct.unpack(">4I", f.read(16))
        assert magic == 2051
        arr = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, h, w, 1)
    return arr


def read_idx_labels(gz_path):
    with gzip.open(gz_path, "rb") as f:
        magic, n = struct.unpack(">2I", f.read(8))
        assert magic == 2049
        arr = np.frombuffer(f.read(), dtype=np.uint8)
    return arr


def prepare_idx_dataset(name, base_url):
    out_tr = os.path.join(DATA, name, "train.utmi")
    out_te = os.path.join(DATA, name, "test.utmi")
    if os.path.exists(out_tr) and os.path.exists(out_te):
        print(f"[OK] {name} already prepared.")
        return
    print(f"[PREP] {name}...")
    raw = os.path.join(DATA, name, "raw")
    files = [
        "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz",
    ]
    for fn in files:
        download_file(base_url + fn, os.path.join(raw, fn))
    write_utm_img_bin(out_tr, read_idx_images(os.path.join(raw, files[0])), read_idx_labels(os.path.join(raw, files[1])), 10)
    write_utm_img_bin(out_te, read_idx_images(os.path.join(raw, files[2])), read_idx_labels(os.path.join(raw, files[3])), 10)


def prepare_cifar10():
    out_tr = os.path.join(DATA, "cifar10", "train.utmi")
    out_te = os.path.join(DATA, "cifar10", "test.utmi")
    if os.path.exists(out_tr) and os.path.exists(out_te):
        print("[OK] cifar10 already prepared.")
        return
    print("[PREP] cifar10...")
    raw = os.path.join(DATA, "cifar10", "raw")
    tgz = download_file("https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz", os.path.join(raw, "cifar-10-binary.tar.gz"))
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(raw)
    bdir = os.path.join(raw, "cifar-10-batches-bin")
    def load_bin(paths):
        xs, ys = [], []
        for p in paths:
            buf = np.fromfile(p, dtype=np.uint8).reshape(-1, 3073)
            ys.append(buf[:, 0])
            xs.append(np.transpose(buf[:, 1:].reshape(-1, 3, 32, 32), (0, 2, 3, 1)))
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)
    xtr, ytr = load_bin([os.path.join(bdir, f"data_batch_{i}.bin") for i in range(1, 6)])
    xte, yte = load_bin([os.path.join(bdir, "test_batch.bin")])
    write_utm_img_bin(out_tr, xtr, ytr, 10)
    write_utm_img_bin(out_te, xte, yte, 10)


def prepare_cifar100():
    out_tr = os.path.join(DATA, "cifar100", "train.utmi")
    out_te = os.path.join(DATA, "cifar100", "test.utmi")
    if os.path.exists(out_tr) and os.path.exists(out_te):
        print("[OK] cifar100 already prepared.")
        return
    print("[PREP] cifar100...")
    raw = os.path.join(DATA, "cifar100", "raw")
    tgz = download_file("https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz", os.path.join(raw, "cifar-100-binary.tar.gz"))
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(raw)
    bdir = os.path.join(raw, "cifar-100-binary")
    def load_bin(p):
        buf = np.fromfile(p, dtype=np.uint8).reshape(-1, 3074)
        ys = buf[:, 1]  # fine label (0..99)
        xs = np.transpose(buf[:, 2:].reshape(-1, 3, 32, 32), (0, 2, 3, 1))
        return xs, ys
    xtr, ytr = load_bin(os.path.join(bdir, "train.bin"))
    xte, yte = load_bin(os.path.join(bdir, "test.bin"))
    write_utm_img_bin(out_tr, xtr, ytr, 100)
    write_utm_img_bin(out_te, xte, yte, 100)


def prepare_imdb(max_features=65535):
    out_tr = os.path.join(DATA, "imdb", "train.utms")
    out_te = os.path.join(DATA, "imdb", "test.utms")
    if os.path.exists(out_tr) and os.path.exists(out_te):
        print("[OK] imdb already prepared.")
        return
    print(f"[PREP] imdb (stanfordnlp/imdb -> 1..4 grams + SelectKBest(chi2, k={max_features}) fit strictly on train)...")
    from datasets import load_dataset
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.feature_selection import SelectKBest, chi2
    ds = load_dataset("stanfordnlp/imdb")
    tr_text = list(ds["train"]["text"])
    tr_y = np.array(ds["train"]["label"], dtype=np.int32)
    te_text = list(ds["test"]["text"])
    te_y = np.array(ds["test"]["label"], dtype=np.int32)
    # Shuffle train deterministically so any tail --val-split is cleanly 50/50 balanced!
    perm = np.random.RandomState(42).permutation(len(tr_y))
    tr_text = [tr_text[i] for i in perm]
    tr_y = tr_y[perm]
    # Exact tmu / FPTM-style tokenization: keep 1-char tokens ('1'..'9', 'i') and 1..3-grams before SelectKBest(chi2)!
    vec = CountVectorizer(ngram_range=(1, 3), min_df=2, binary=True, lowercase=True, token_pattern=r"(?u)\b\w+\b")
    X_tr = vec.fit_transform(tr_text)
    X_te = vec.transform(te_text)
    skb = SelectKBest(chi2, k=min(max_features, X_tr.shape[1]))
    X_tr = skb.fit_transform(X_tr, tr_y)
    X_te = skb.transform(X_te)
    write_utm_sparse_bin(out_tr, X_tr, tr_y, 2)
    write_utm_sparse_bin(out_te, X_te, te_y, 2)


def prepare_amazon_sales(noise_ratio=0.20):
    out_tr_a = os.path.join(DATA, "amazon_sales", "train_noisy20.utms")
    out_te_a = os.path.join(DATA, "amazon_sales", "test_noisy20.utms")
    out_tr_b = os.path.join(DATA, "amazon_sales", "train_noisy20_cleantest.utms")
    out_te_b = os.path.join(DATA, "amazon_sales", "test_clean.utms")
    if all(os.path.exists(p) for p in [out_tr_a, out_te_a, out_tr_b, out_te_b]):
        print("[OK] amazon_sales already prepared.")
        return
    print("[PREP] amazon_sales (karkavelrajaj/amazon-sales-dataset, exact 10x expanded 20% noise)...")
    raw_csv = os.path.join(DATA, "amazon_sales", "raw", "amazon.csv")
    if not os.path.exists(raw_csv):
        # Try public mirrors of karkavelrajaj/amazon-sales-dataset amazon.csv
        urls = [
            "https://raw.githubusercontent.com/datasets-org/amazon-sales-dataset/main/amazon.csv",
            "https://huggingface.co/datasets/mahmoud-elsherif/amazon-sales-dataset/resolve/main/amazon.csv",
            "https://raw.githubusercontent.com/Karkavelraja/Amazon-Sales-Dataset/main/amazon.csv",
            "https://raw.githubusercontent.com/amankharwal/Website-data/master/amazon.csv",
        ]
        ok = False
        for u in urls:
            try:
                download_file(u, raw_csv)
                df_check = pd.read_csv(raw_csv, nrows=5)
                if {"product_id", "category", "user_id", "rating"}.issubset(df_check.columns):
                    ok = True
                    break
                os.remove(raw_csv)
            except Exception as e:
                if os.path.exists(raw_csv):
                    os.remove(raw_csv)
                print(f"    mirror failed ({u}): {e}")
        if not ok:
            print("  Searching HuggingFace API for amazon-sales-dataset...")
            import json
            api = urllib.request.urlopen("https://huggingface.co/api/datasets?search=amazon-sales&limit=10").read()
            for item in json.loads(api):
                did = item["id"]
                try:
                    u = f"https://huggingface.co/datasets/{did}/resolve/main/amazon.csv"
                    download_file(u, raw_csv)
                    df_check = pd.read_csv(raw_csv, nrows=5)
                    if {"product_id", "category", "user_id", "rating"}.issubset(df_check.columns):
                        ok = True
                        break
                    os.remove(raw_csv)
                except Exception:
                    if os.path.exists(raw_csv):
                        os.remove(raw_csv)
            if not ok:
                raise RuntimeError("Could not download amazon.csv from public mirrors")

    from scipy.sparse import csr_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    org = pd.read_csv(raw_csv)[["product_id", "category", "user_id", "rating"]].copy()
    org["rating"] = pd.to_numeric(org["rating"], errors="coerce")
    org.dropna(subset=["rating"], inplace=True)
    org["rating"] = org["rating"].astype(int)
    print(f"  Original amazon.csv rows={len(org)}, rating dist={org['rating'].value_counts().to_dict()}")

    # Protocol A: EXACT GraphTM / FPTM prepare_dataset.py (10x expand -> 20% noise on rating+category -> 75/25 split)
    rng = np.random.RandomState(42)
    data_a = pd.concat([org] * 10, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    n_noisy = int(noise_ratio * len(data_a))
    noisy_idx = rng.choice(data_a.index, size=n_noisy, replace=False)
    data_a.loc[noisy_idx, "rating"] = rng.choice(range(1, 6), size=n_noisy)
    uniq_cats = data_a["category"].unique()
    data_a.loc[noisy_idx, "category"] = rng.choice(uniq_cats, size=n_noisy)

    le_u, le_p, le_c, le_r = LabelEncoder(), LabelEncoder(), LabelEncoder(), LabelEncoder()
    u_a = le_u.fit_transform(data_a["user_id"])
    p_a = le_p.fit_transform(data_a["product_id"])
    c_a = le_c.fit_transform(data_a["category"])
    y_a = le_r.fit_transform(data_a["rating"]).astype(np.int32)
    n_u, n_p, n_c = len(le_u.classes_), len(le_p.classes_), len(le_c.classes_)
    D = n_u + n_p + n_c
    n_cls = len(le_r.classes_)
    print(f"  Amazon Sales encoded: N={len(data_a)}, users={n_u}, products={n_p}, cats={n_c}, D={D}, classes={n_cls}")

    def to_csr(u, p, c):
        n = len(u)
        rows = np.repeat(np.arange(n, dtype=np.int32), 3)
        cols = np.empty(3 * n, dtype=np.int32)
        cols[0::3] = u
        cols[1::3] = n_u + p
        cols[2::3] = n_u + n_p + c
        return csr_matrix((np.ones(3 * n, dtype=np.uint8), (rows, cols)), shape=(n, D))

    idx_all = np.arange(len(data_a))
    # Use a distinct split seed (123) from noise seed (42) so noisy_idx distributes evenly 20% in train and 20% in test!
    idx_tr, idx_te = train_test_split(idx_all, test_size=0.25, random_state=123)
    write_utm_sparse_bin(out_tr_a, to_csr(u_a[idx_tr], p_a[idx_tr], c_a[idx_tr]), y_a[idx_tr], n_cls)
    write_utm_sparse_bin(out_te_a, to_csr(u_a[idx_te], p_a[idx_te], c_a[idx_te]), y_a[idx_te], n_cls)

    # Protocol B: Clean test set + 20% noise injected ONLY into training set (true label+feature noise robustness!)
    data_b = pd.concat([org] * 10, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    b_tr, b_te = train_test_split(data_b, test_size=0.25, random_state=42)
    b_tr = b_tr.reset_index(drop=True)
    b_te = b_te.reset_index(drop=True)
    rng_b = np.random.RandomState(42)
    n_noisy_b = int(noise_ratio * len(b_tr))
    ni_b = rng_b.choice(b_tr.index, size=n_noisy_b, replace=False)
    b_tr.loc[ni_b, "rating"] = rng_b.choice(range(1, 6), size=n_noisy_b)
    b_tr.loc[ni_b, "category"] = rng_b.choice(uniq_cats, size=n_noisy_b)

    write_utm_sparse_bin(
        out_tr_b,
        to_csr(le_u.transform(b_tr["user_id"]), le_p.transform(b_tr["product_id"]), le_c.transform(b_tr["category"])),
        le_r.transform(b_tr["rating"]).astype(np.int32),
        n_cls,
    )
    write_utm_sparse_bin(
        out_te_b,
        to_csr(le_u.transform(b_te["user_id"]), le_p.transform(b_te["product_id"]), le_c.transform(b_te["category"])),
        le_r.transform(b_te["rating"]).astype(np.int32),
        n_cls,
    )


def prepare_tiny_imagenet():
    out_tr = os.path.join(DATA, "tiny_imagenet", "train.utmi")
    out_te = os.path.join(DATA, "tiny_imagenet", "test.utmi")
    if os.path.exists(out_tr) and os.path.exists(out_te):
        print("[OK] tiny_imagenet already prepared.")
        return
    print("[PREP] tiny_imagenet (zh-plus/tiny-imagenet: 100k train / 10k val, 64x64x3, 200 ImageNet-1k classes)...")
    from datasets import load_dataset
    ds = load_dataset("zh-plus/tiny-imagenet")
    def convert_split(split_ds):
        n = len(split_ds)
        xs = np.empty((n, 64, 64, 3), dtype=np.uint8)
        ys = np.empty(n, dtype=np.uint8)
        for i, ex in enumerate(split_ds):
            img = ex["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            xs[i] = np.asarray(img, dtype=np.uint8)
            ys[i] = int(ex["label"])
        return xs, ys
    xtr, ytr = convert_split(ds["train"])
    xte, yte = convert_split(ds["valid"])
    # Deterministically shuffle train so any --val-split is cleanly class-balanced!
    perm = np.random.RandomState(42).permutation(len(ytr))
    xtr, ytr = xtr[perm], ytr[perm]
    write_utm_img_bin(out_tr, xtr, ytr, 200)
    write_utm_img_bin(out_te, xte, yte, 200)


DATASETS = {
    "mnist": lambda: prepare_idx_dataset("mnist", "https://storage.googleapis.com/cvdf-datasets/mnist/"),
    "kmnist": lambda: prepare_idx_dataset("kmnist", "http://codh.rois.ac.jp/kmnist/dataset/kmnist/"),
    "fmnist": lambda: prepare_idx_dataset("fmnist", "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"),
    "cifar10": prepare_cifar10,
    "cifar100": prepare_cifar100,
    "imdb": lambda: prepare_imdb(max_features=65535),
    "amazon_sales": lambda: prepare_amazon_sales(noise_ratio=0.20),
    "tiny_imagenet": prepare_tiny_imagenet,
}
ALIASES = {
    "fashion_mnist": "fmnist",
    "fashion-mnist": "fmnist",
    "tiny-imagenet": "tiny_imagenet",
}


if __name__ == "__main__":
    valid = ["all"] + list(DATASETS.keys()) + list(ALIASES.keys())
    parser = argparse.ArgumentParser(description="Download and pack unified_tm datasets.")
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["all"],
        choices=valid,
        help="Dataset(s) to prepare (default: all).",
    )
    args = parser.parse_args()
    targets = list(DATASETS.keys()) if "all" in args.dataset else [ALIASES.get(d, d) for d in args.dataset]
    seen = set()
    for name in targets:
        if name in seen:
            continue
        seen.add(name)
        DATASETS[name]()
    print(f"Prepared: {', '.join(seen)}")
