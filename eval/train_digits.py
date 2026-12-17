"""Train the optional handwritten-digit recogniser.

Data: public MNIST (60k train / 10k test), from the PyTorch S3 mirror.
Model: HOG (324-d) -> PCA (48-d) -> k-NN (k=7). CPU-only, ~6 MB on disk.
No student data is used.

    python -m eval.train_digits          # writes models/digits_knn.npz
"""
from __future__ import annotations

import gzip
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np

from gradify.processing.digits import describe, knn_predict

MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
CACHE = Path(__file__).parent / "dataset" / "mnist"
OUT = Path(__file__).resolve().parent.parent / "models" / "digits_knn.npz"
PCA_DIM = 48


def fetch() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES.items():
        p = CACHE / name
        if not p.exists():
            print("downloading", name)
            urllib.request.urlretrieve(MIRROR + name, p)
        if hashlib.md5(p.read_bytes()).hexdigest() != md5:
            p.unlink()
            sys.exit(f"checksum mismatch for {name}")


def load(prefix: str) -> tuple[np.ndarray, np.ndarray]:
    with gzip.open(CACHE / f"{prefix}-images-idx3-ubyte.gz") as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(CACHE / f"{prefix}-labels-idx1-ubyte.gz") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    return X, y


def main() -> None:
    fetch()
    Xtr, ytr = load("train")
    Xte, yte = load("t10k")
    print("HOG features...")
    Ftr, Fte = describe(Xtr), describe(Xte)
    mean = Ftr.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(Ftr - mean, full_matrices=False)
    vecs = vt[:PCA_DIM]
    Ptr = ((Ftr - mean) @ vecs.T).astype(np.float32)
    Pte = ((Fte - mean) @ vecs.T).astype(np.float32)
    # evaluate with the same float16 storage used at inference
    res, _ = knn_predict(Ptr.astype(np.float16).astype(np.float32), ytr.astype(np.int64), Pte, 7)
    acc = float((res == yte).mean())
    print(f"MNIST test accuracy: {acc:.4f}  (held-out 10k test set, never used for training)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, X=Ptr.astype(np.float16), y=ytr.astype(np.uint8), mean=mean.astype(np.float32),
                        vecs=vecs.astype(np.float32), test_accuracy=np.float32(acc))
    print("saved", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
