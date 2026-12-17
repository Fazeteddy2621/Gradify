"""OCR / handwriting recognition backends.

`Recognizer` is a small interface so recognition engines can be swapped or
combined without touching layout, extraction or grading code:

* TesseractRecognizer  – always available; strong on print, weak on handwriting.
* DigitCNNRecognizer   – optional local CNN for single handwritten digit
                          strings (see gradify/processing/digits.py).
* EasyOCRRecognizer    – optional, if the `easyocr` package and its weights are
                          installed locally.

Confidences are normalised to 0..1 and describe *recognition* reliability
only — never whether the answer is correct.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading

# Tesseract spawns OpenMP threads per call; with several workers that oversubscribes the CPU badly.
# One thread per call and parallelism across pages is much faster overall.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Word:
    text: str
    conf: float  # 0..1
    x: int
    y: int
    w: int
    h: int
    block: int = 0
    par: int = 0
    line: int = 0
    word_num: int = 0

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def line_key(self) -> tuple[int, int, int]:
        return (self.block, self.par, self.line)


@dataclass
class Recognition:
    text: str
    confidence: float
    backend: str
    candidates: list[tuple[str, float, str]] = field(default_factory=list)


# Character sets for constrained recognition
CHARSETS = {
    "number": "0123456789.-/%,+ ",
    "letter": "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
    "truefalse": "TFtfRUEALSruals",
}


class _LRU:
    def __init__(self, size: int = 4096):
        self.size = size
        self.data: OrderedDict = OrderedDict()
        self.lock = threading.Lock()

    def get(self, k):
        with self.lock:
            if k in self.data:
                self.data.move_to_end(k)
                return self.data[k]
        return None

    def put(self, k, v):
        with self.lock:
            self.data[k] = v
            self.data.move_to_end(k)
            while len(self.data) > self.size:
                self.data.popitem(last=False)


_cache = _LRU()


def _key(img: np.ndarray, *parts: str) -> str:
    h = hashlib.sha1(img.tobytes())
    h.update(str(img.shape).encode())
    for p in parts:
        h.update(p.encode())
    return h.hexdigest()


def prepare_crop(gray: np.ndarray, target_height: int = 48) -> np.ndarray:
    """Pad and scale a crop so text height suits Tesseract (~30-50 px)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    ink = gray < 160
    rows = np.where(ink.any(axis=1))[0]
    if len(rows) > 0:
        text_h = rows[-1] - rows[0] + 1
        if text_h < target_height * 0.6 or text_h > target_height * 3:
            s = float(np.clip(target_height / max(text_h, 1), 0.3, 4.0))
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    return cv2.copyMakeBorder(gray, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)


class Recognizer:
    name = "base"
    kinds: Optional[set[str]] = None  # answer kinds this engine is used for (None = all)

    def available(self) -> bool:
        return True

    def recognize(self, gray: np.ndarray, kind: str = "text") -> Optional[Recognition]:
        raise NotImplementedError


class TesseractRecognizer(Recognizer):
    name = "tesseract"

    def available(self) -> bool:
        try:
            import pytesseract

            pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False

    def _run(self, img: np.ndarray, psm: int, whitelist: str | None) -> tuple[str, float]:
        import pytesseract

        cfg = f"--psm {psm} --oem 1"
        if whitelist:
            # Tesseract config cannot take spaces inside the whitelist argument easily
            cfg += " -c tessedit_char_whitelist=" + whitelist.replace(" ", "")
            cfg += " -c preserve_interword_spaces=1"
        d = pytesseract.image_to_data(img, config=cfg, output_type=pytesseract.Output.DICT)
        words, confs, lens = [], [], []
        for t, c in zip(d["text"], d["conf"]):
            t = (t or "").strip()
            try:
                c = float(c)
            except (TypeError, ValueError):
                c = -1
            if t and c >= 0:
                words.append(t)
                confs.append(c / 100.0)
                lens.append(len(t))
        if not words:
            return "", 0.0
        conf = float(np.average(confs, weights=lens))
        return " ".join(words), conf

    def recognize(self, gray: np.ndarray, kind: str = "text") -> Optional[Recognition]:
        k = _key(gray, "tess", kind)
        hit = _cache.get(k)
        if hit is not None:
            return hit
        img = prepare_crop(gray)
        wl = CHARSETS.get(kind)
        cands: list[tuple[str, float, str]] = []
        psms = (7, 8) if kind in ("letter", "truefalse", "number") else (7, 6)
        for psm in psms:
            try:
                t, c = self._run(img, psm, wl)
            except Exception as e:  # pragma: no cover - tesseract crash
                log.warning("tesseract failed: %s", e)
                continue
            if t:
                cands.append((t, c, f"tesseract-psm{psm}"))
        if not cands:
            res = Recognition("", 0.0, self.name, [])
        else:
            best = max(cands, key=lambda x: x[1])
            res = Recognition(best[0], best[1], best[2], cands)
        _cache.put(k, res)
        return res


class EasyOCRRecognizer(Recognizer):
    """Optional. Requires `pip install easyocr` and locally cached weights
    (downloaded from GitHub releases on first use)."""
    name = "easyocr"
    _reader = None
    _lock = threading.Lock()

    def available(self) -> bool:
        try:
            import easyocr  # noqa: F401
            return True
        except Exception:
            return False

    def recognize(self, gray: np.ndarray, kind: str = "text") -> Optional[Recognition]:
        import easyocr

        with self._lock:
            if EasyOCRRecognizer._reader is None:
                EasyOCRRecognizer._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        allow = CHARSETS.get(kind)
        res = EasyOCRRecognizer._reader.readtext(prepare_crop(gray), detail=1, allowlist=allow, paragraph=False)
        if not res:
            return Recognition("", 0.0, self.name)
        res.sort(key=lambda r: min(p[0] for p in r[0]))
        text = " ".join(r[1] for r in res)
        conf = float(np.mean([r[2] for r in res]))
        return Recognition(text, conf, self.name)


_recognizers: list[Recognizer] | None = None


def get_recognizers() -> list[Recognizer]:
    global _recognizers
    if _recognizers is None:
        from ..config import settings
        from .digits import DigitCNNRecognizer

        pool: dict[str, Recognizer] = {
            "tesseract": TesseractRecognizer(),
            "digits": DigitCNNRecognizer(),
            "easyocr": EasyOCRRecognizer(),
        }
        from .trocr import TrOCRRecognizer

        pool["trocr"] = TrOCRRecognizer("small")
        order = [s.strip() for s in settings.handwriting_backends.split(",") if s.strip()]
        if "tesseract" not in order:
            order.append("tesseract")
        _recognizers = [pool[n] for n in order if n in pool and pool[n].available()]
    return _recognizers


def recognize_field(gray: np.ndarray, kind: str = "text") -> Recognition:
    """Run all applicable recognizers and combine.

    When several engines agree, confidence increases; when they disagree, the
    result is capped so it lands in teacher review.
    """
    results: list[Recognition] = []
    for r in get_recognizers():
        if r.kinds is not None and kind not in r.kinds:
            continue
        try:
            out = r.recognize(gray, kind)
        except Exception as e:
            log.warning("recognizer %s failed: %s", r.name, e)
            continue
        if out is not None:
            results.append(out)
    results = [r for r in results if r.text.strip()] or results
    if not results:
        return Recognition("", 0.0, "none")
    if len(results) == 1:
        return results[0]
    norm = lambda s: re.sub(r"\s+", "", s).lower()  # noqa: E731
    best = max(results, key=lambda r: r.confidence)
    agree = [r for r in results if norm(r.text) == norm(best.text)]
    cands = [c for r in results for c in (r.candidates or [(r.text, r.confidence, r.backend)])]
    if len(agree) >= 2:
        conf = min(1.0, 1 - np.prod([1 - r.confidence for r in agree]))
        return Recognition(best.text, float(conf), "+".join(r.backend for r in agree), cands)
    # Disagreement: keep the most confident reading but cap its confidence so
    # the answer is always reviewed by the teacher.
    return Recognition(best.text, min(best.confidence, 0.55), best.backend + " (engines disagree)", cands)


def ocr_page_words(gray: np.ndarray, psm: int = 3) -> list[Word]:
    """Full-page OCR returning word boxes in the coordinates of `gray`."""
    import pytesseract

    d = pytesseract.image_to_data(gray, config=f"--psm {psm} --oem 1", output_type=pytesseract.Output.DICT)
    out: list[Word] = []
    for i, t in enumerate(d["text"]):
        t = (t or "").strip()
        if not t:
            continue
        try:
            c = float(d["conf"][i])
        except (TypeError, ValueError):
            c = -1
        if c < 0:
            continue
        out.append(Word(t, c / 100.0, int(d["left"][i]), int(d["top"][i]), int(d["width"][i]), int(d["height"][i]),
                        int(d["block_num"][i]), int(d["par_num"][i]), int(d["line_num"][i]), int(d["word_num"][i])))
    return out
