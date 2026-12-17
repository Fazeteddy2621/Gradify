"""Local handwritten-digit recogniser (optional backend).

* Model: HOG features -> PCA -> k-nearest-neighbours, pure NumPy, CPU only.
* Training data: the public MNIST dataset ONLY (see eval/train_digits.py).
  Student submissions are never used for training.
* Scope: numeric answers written as separate characters: digits plus
  '.', '-', '/' and '%' recognised from simple geometry.

If the model file is missing the backend reports itself unavailable and
Gradify falls back to Tesseract.
"""
from __future__ import annotations

import threading
from typing import Optional

import cv2
import numpy as np

from .ocr import Recognition, Recognizer

_lock = threading.Lock()


def _hog_batch(imgs: np.ndarray, cell: int = 7, bins: int = 9) -> np.ndarray:
    """Vectorised HOG for a batch of 28x28 images: 4x4 cells, 9 unsigned
    orientation bins, L2-Hys normalised over overlapping 2x2 blocks (324-d)."""
    x = imgs.astype(np.float32) / 255.0
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    gx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
    gy[:, 1:-1, :] = x[:, 2:, :] - x[:, :-2, :]
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0) / (180.0 / bins)
    b0 = np.floor(ang).astype(np.int64) % bins
    b1 = (b0 + 1) % bins
    w1 = ang - np.floor(ang)
    n, S = x.shape[0], x.shape[1]
    nc = S // cell
    cidx = (np.arange(S) // cell).clip(0, nc - 1)
    cell_of = (cidx[:, None] * nc + cidx[None, :])[None, :, :]  # (1,S,S)
    hist = np.zeros(n * nc * nc * bins, np.float32)
    base = (np.arange(n) * nc * nc * bins)[:, None, None]
    for bb, ww in ((b0, 1 - w1), (b1, w1)):
        np.add.at(hist, (base + cell_of * bins + bb).ravel(), (mag * ww).ravel())
    hist = hist.reshape(n, nc, nc, bins)
    blocks = []
    for by in range(nc - 1):
        for bx in range(nc - 1):
            v = hist[:, by:by + 2, bx:bx + 2, :].reshape(n, -1)
            v = v / np.sqrt((v ** 2).sum(1, keepdims=True) + 1e-6)
            v = np.minimum(v, 0.2)
            v = v / np.sqrt((v ** 2).sum(1, keepdims=True) + 1e-6)
            blocks.append(v)
    return np.concatenate(blocks, axis=1).astype(np.float32)


def deskew_digit(img: np.ndarray) -> np.ndarray:
    m = cv2.moments(img)
    if abs(m["mu02"]) < 1e-2:
        return img
    skew = m["mu11"] / m["mu02"]
    M = np.float32([[1, skew, -0.5 * 28 * skew], [0, 1, 0]])
    return cv2.warpAffine(img, M, (28, 28), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)


def to_mnist(char_ink: np.ndarray) -> np.ndarray:
    """Normalise a single-character ink mask (white on black) MNIST-style:
    fit into 20x20 preserving aspect, centre by mass in 28x28."""
    ys, xs = np.where(char_ink > 0)
    if len(ys) == 0:
        return np.zeros((28, 28), np.uint8)
    c = char_ink[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = c.shape
    s = 20.0 / max(h, w)
    c = cv2.resize(c, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), np.uint8)
    h, w = c.shape
    y0, x0 = (28 - h) // 2, (28 - w) // 2
    out[y0:y0 + h, x0:x0 + w] = c
    m = cv2.moments(out)
    if m["m00"] > 0:
        dx, dy = 14 - m["m10"] / m["m00"], 14 - m["m01"] / m["m00"]
        out = cv2.warpAffine(out, np.float32([[1, 0, dx], [0, 1, dy]]), (28, 28))
    return out


def describe(imgs28: np.ndarray) -> np.ndarray:
    imgs = np.array([deskew_digit(i) for i in imgs28], np.uint8)
    out = [_hog_batch(imgs[k:k + 5000]) for k in range(0, len(imgs), 5000)]
    return np.concatenate(out, axis=0) if out else np.zeros((0, 324), np.float32)


def knn_predict(train_X: np.ndarray, train_y: np.ndarray, Q: np.ndarray, k: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, vote fraction) for queries Q."""
    labels, votes = [], []
    tx2 = (train_X ** 2).sum(1)
    for i in range(0, len(Q), 500):
        q = Q[i:i + 500]
        d = tx2[None, :] - 2 * q @ train_X.T + (q ** 2).sum(1)[:, None]
        nn = np.argpartition(d, k, axis=1)[:, :k]
        ny = train_y[nn]
        for row in ny:
            c = np.bincount(row, minlength=10)
            lab = int(c.argmax())
            labels.append(lab)
            votes.append(c[lab] / k)
    return np.array(labels), np.array(votes, np.float32)


class DigitCNNRecognizer(Recognizer):
    """Name kept generic for config ("digits"); implementation is HOG + kNN."""
    name = "digits"
    _knn = None
    _pca = None
    K = 7

    def _path(self):
        from ..config import settings

        return settings.models_dir / "digits_knn.npz"

    def available(self) -> bool:
        return self._path().exists()

    def _load(self):
        with _lock:
            if DigitCNNRecognizer._knn is None:
                d = np.load(self._path())
                DigitCNNRecognizer._knn = (d["X"].astype(np.float32), d["y"].astype(np.int64))
                DigitCNNRecognizer._pca = (d["mean"].astype(np.float32), d["vecs"].astype(np.float32))
        return DigitCNNRecognizer._knn

    def classify(self, chars28: list[np.ndarray]) -> list[tuple[int, float]]:
        X, y = self._load()
        mean, vecs = DigitCNNRecognizer._pca
        feats = (describe(np.array(chars28)) - mean) @ vecs.T
        labs, votes = knn_predict(X, y, feats.astype(np.float32), self.K)
        return [(int(a), float(b)) for a, b in zip(labs, votes)]

    kinds = {"number"}

    def recognize(self, gray: np.ndarray, kind: str = "text") -> Optional[Recognition]:
        if kind != "number":
            return None
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        ink = (gray < 150).astype(np.uint8) * 255
        n, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
        comps = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 6]
        if not comps:
            return Recognition("", 0.0, self.name)
        H = float(max(stats[i, cv2.CC_STAT_HEIGHT] for i in comps))
        bottom = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in comps)
        # group components overlapping horizontally (e.g. broken strokes, '=' parts)
        comps.sort(key=lambda i: stats[i, cv2.CC_STAT_LEFT])
        groups: list[list[int]] = []
        spans: list[list[int]] = []
        for i in comps:
            x0 = stats[i, cv2.CC_STAT_LEFT]
            x1 = x0 + stats[i, cv2.CC_STAT_WIDTH]
            if spans and x0 < spans[-1][1] - 0.4 * (x1 - x0):
                groups[-1].append(i)
                spans[-1][1] = max(spans[-1][1], x1)
            else:
                groups.append([i])
                spans.append([x0, x1])
        tokens: list[tuple[str, float, Optional[np.ndarray]]] = []
        for g in groups:
            mask = np.isin(lab, g).astype(np.uint8) * 255
            ys, xs = np.where(mask > 0)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            h, w = y1 - y0, x1 - x0
            sub = mask[y0:y1, x0:x1]
            if h < 0.3 * H and w < 0.35 * H and y1 > bottom - 0.4 * H:
                tokens.append((".", 0.9, None))
                continue
            if h < 0.3 * H and w >= 0.3 * H:
                tokens.append(("-", 0.85, None))
                continue
            if w < 0.75 * h:
                # slanted thin stroke = '/', near-vertical = '1' (left to the classifier)
                top = xs[ys < y0 + 0.2 * h]
                bot = xs[ys > y1 - 0.2 * h]
                if len(top) and len(bot) and (top.mean() - bot.mean()) > 0.35 * h and w < 0.6 * h:
                    tokens.append(("/", 0.75, None))
                    continue
            if w > 1.05 * h:
                # probably two touching digits: split at the thinnest column in the middle
                prof = (sub > 0).sum(0)
                lo, hi = int(0.3 * w), int(0.7 * w)
                cut = lo + int(np.argmin(prof[lo:hi])) if hi > lo else w // 2
                tokens.append(("#", 0.0, sub[:, :cut]))
                tokens.append(("#", 0.0, sub[:, cut:]))
                continue
            tokens.append(("#", 0.0, sub))
        to_cls = [(k, t[2]) for k, t in enumerate(tokens) if t[0] == "#"]
        chars = [t[0] for t in tokens]
        confs = [t[1] for t in tokens]
        if to_cls:
            res = self.classify([to_mnist(m) for _, m in to_cls])
            for (k, _), (digit, c) in zip(to_cls, res):
                chars[k] = str(digit)
                confs[k] = c * (0.8 if tokens[k][2] is not None and len(to_cls) > 1 and tokens[k][2].shape[1] < 0.6 * tokens[k][2].shape[0] else 1.0)
        text = "".join(chars)
        if text.startswith("."):
            text = "0" + text
        return Recognition(text, float(min(confs)) if confs else 0.0, self.name)
