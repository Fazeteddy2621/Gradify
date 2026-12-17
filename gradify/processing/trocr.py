"""TrOCR handwriting recognizer, run locally with ONNX Runtime (no PyTorch, no external API).

TrOCR (Microsoft, MIT license) is a transformer trained to read handwritten text lines. We use the
ONNX exports published on Hugging Face (`Xenova/trocr-{small,base}-handwritten`, quantized). The only
run-time dependency is `onnxruntime`; tokens are decoded directly from tokenizer.json.

Download once (≈63 MB):

    python -m gradify.processing.trocr --download small

Decoding is greedy and *constrained* by the answer type: a numeric field may only produce digits
and math symbols, a matching field only letters. Confidence is the lowest per-token probability,
so one doubtful character makes the whole reading doubtful.
"""
from __future__ import annotations

import argparse
import json
import logging
import threading
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .ocr import CHARSETS, Recognition, Recognizer

log = logging.getLogger(__name__)

REPO = "Xenova/trocr-{size}-handwritten"
FILES = ["onnx/encoder_model_quantized.onnx", "onnx/decoder_model_quantized.onnx", "tokenizer.json", "config.json"]
START, EOS = 2, 2
MAX_TOKENS = {"number": 12, "letter": 3, "truefalse": 4, "text": 24}


def model_dir(size: str) -> Path:
    from ..config import settings

    return settings.models_dir / f"trocr-{size}-handwritten"


def download(size: str) -> Path:
    out = model_dir(size)
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        dest = out / Path(f).name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        url = f"https://huggingface.co/{REPO.format(size=size)}/resolve/main/{f}"
        log.info("downloading %s", url)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as fh:
            while chunk := r.read(1 << 20):
                fh.write(chunk)
        tmp.rename(dest)
    return out


def _byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2's bytes_to_unicode table (byte-level BPE)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class Vocab:
    """Token-id -> text, read from a Hugging Face tokenizer.json (Unigram/Metaspace or byte-level BPE)."""

    def __init__(self, path: Path):
        j = json.loads(path.read_text(encoding="utf-8"))
        model = j["model"]
        if isinstance(model["vocab"], list):  # Unigram: [[piece, score], ...]
            pieces = {i: p for i, (p, _) in enumerate(model["vocab"])}
        else:  # BPE: {piece: id}
            pieces = {i: p for p, i in model["vocab"].items()}
        self.special = {a["id"] for a in j.get("added_tokens", []) if a.get("special")}
        self.pieces = pieces
        self.byte_level = (model.get("type") == "BPE")
        self._bd = _byte_decoder() if self.byte_level else {}

    def piece_text(self, i: int) -> str:
        """Text a single token contributes (leading space kept)."""
        if i in self.special or i not in self.pieces:
            return ""
        p = self.pieces[i]
        if self.byte_level:
            return bytes(self._bd.get(ch, 32) for ch in p).decode("utf-8", errors="replace")
        return p.replace("▁", " ")

    def decode(self, ids: list[int]) -> str:
        if self.byte_level:
            raw = bytes(self._bd.get(ch, 32) for i in ids if i not in self.special and i in self.pieces for ch in self.pieces[i])
            return raw.decode("utf-8", errors="replace").strip()
        return "".join(self.piece_text(i) for i in ids).strip()


class TrOCRRecognizer(Recognizer):
    # Measured on development data: TrOCR clearly improves handwritten words and letters, but for
    # numbers it adds confident errors without improving accuracy, so numbers use the digit model.
    kinds = {"text", "letter", "truefalse"}

    def __init__(self, size: str = "small"):
        self.size = size
        self.name = f"trocr-{size}"
        self._lock = threading.Lock()
        self._loaded = False
        self._masks: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ loading
    def available(self) -> bool:
        d = model_dir(self.size)
        if not all((d / Path(f).name).exists() for f in FILES):
            return False
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            log.warning("TrOCR model found but onnxruntime is not installed")
            return False
        return True

    def _load(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            import onnxruntime as ort

            d = model_dir(self.size)
            so = ort.SessionOptions()
            # Parallelism comes from grading several pages at once; one thread per call avoids oversubscription.
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            prov = ["CPUExecutionProvider"]
            self.encoder = ort.InferenceSession(str(d / "encoder_model_quantized.onnx"), so, providers=prov)
            self.decoder = ort.InferenceSession(str(d / "decoder_model_quantized.onnx"), so, providers=prov)
            self.tok = Vocab(d / "tokenizer.json")
            self.vocab = self.decoder.get_outputs()[0].shape[-1]
            self._loaded = True

    def _mask(self, kind: str) -> Optional[np.ndarray]:
        """Boolean vector of tokens allowed for this answer kind (None = all)."""
        allowed = CHARSETS.get(kind)
        if allowed is None:
            return None
        if kind not in self._masks:
            ok = set(allowed) | {" "}
            m = np.zeros(self.vocab, bool)
            for i in range(self.vocab):
                s = self.tok.piece_text(i)
                if s.strip() and all(c in ok for c in s):
                    m[i] = True
            m[EOS] = True
            self._masks[kind] = m
        return self._masks[kind]

    # ------------------------------------------------------------------ inference
    @staticmethod
    def preprocess(gray: np.ndarray) -> np.ndarray:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        # white margin like the training lines; keep very short crops from being stretched into blobs
        pad = max(4, h // 6)
        g = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        h, w = g.shape
        if w < 2 * h:  # a single character or short number: widen so it isn't stretched horizontally
            extra = (2 * h - w) // 2
            g = cv2.copyMakeBorder(g, 0, 0, extra, extra, cv2.BORDER_CONSTANT, value=255)
        img = cv2.resize(g, (384, 384), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        return np.repeat(img[None, None], 3, axis=1)

    def recognize(self, gray: np.ndarray, kind: str = "text") -> Optional[Recognition]:
        if gray is None or gray.size == 0:
            return None
        self._load()
        enc = self.encoder.run(None, {"pixel_values": self.preprocess(gray)})[0]
        mask = self._mask(kind)
        ids = [START]
        probs: list[float] = []
        for _ in range(MAX_TOKENS.get(kind, 24)):
            logits = self.decoder.run(["logits"], {"input_ids": np.array([ids], np.int64), "encoder_hidden_states": enc})[0][0, -1]
            logits = logits.astype(np.float64)
            if mask is not None:
                logits = np.where(mask[: len(logits)], logits, -np.inf)
            p = np.exp(logits - logits.max())
            p /= p.sum()
            nxt = int(p.argmax())
            if nxt == EOS:
                probs.append(float(p[nxt]))
                break
            ids.append(nxt)
            probs.append(float(p[nxt]))
        text = self.tok.decode(ids[1:])
        conf = float(min(probs)) if probs else 0.0
        if not text:
            return Recognition("", 0.0, self.name)
        return Recognition(text, conf, self.name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Download the TrOCR handwriting model for Gradify.")
    ap.add_argument("--download", choices=["small"], default="small",
                    help="'small' is the supported model (the quantized 'base' export produced unusable output in testing)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    print("TrOCR model ready in", download(args.download))


if __name__ == "__main__":
    main()
