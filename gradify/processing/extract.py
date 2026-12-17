"""Extract a student's response for one question from an aligned page.

Recognition confidence (0..1) describes how sure we are about *what the
student wrote or marked*. It says nothing about correctness; the grading
engine handles that separately.

Confidence levels:
  high       >= 0.85   auto-accepted
  medium     >= 0.65   graded, highlighted for a quick look
  low        <  0.65   must be reviewed before finalising
  unreadable           ink present but nothing reliable could be read
  blank                no response found
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from .ocr import recognize_field

HIGH = 0.85
MEDIUM = 0.65

# Mark-detection thresholds on *adjusted* fill (option fill minus the
# question's emptiest option). Calibrated on eval/ synthetic marks.
THRESH = {
    "circle": (0.16, 0.30),  # (ambiguous_from, marked_from)
    "square": (0.07, 0.14),
    "word": (0.025, 0.06),
}
INK_LEVEL = 150  # gray value below which a pixel counts as ink


def level_for(conf: float) -> str:
    if conf >= HIGH:
        return "high"
    if conf >= MEDIUM:
        return "medium"
    return "low"


@dataclass
class Extraction:
    value: Any  # str | list[str] | None
    display: str
    confidence: float
    level: str
    method: str
    detail: dict[str, Any] = field(default_factory=dict)


def px_box(box: list[float], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    H, W = shape[:2]
    x, y, w, h = box
    x0, y0 = int(round(x * W)), int(round(y * H))
    x1, y1 = int(round((x + w) * W)), int(round((y + h) * H))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)


def crop(gray: np.ndarray, box: list[float], pad: float = 0.0) -> np.ndarray:
    H, W = gray.shape[:2]
    x, y, w, h = box
    return gray[slice(*_span(y - pad * h, y + h + pad * h, H)), slice(*_span(x - pad * w, x + w + pad * w, W))]


def _span(a: float, b: float, n: int) -> tuple[int, int]:
    lo, hi = max(0, int(round(a * n))), min(n, int(round(b * n)))
    return lo, max(lo + 1, hi)


# ------------------------------------------------------------------ choices

def _fill(gray: np.ndarray, box: list[float], shape: str) -> float:
    x0, y0, x1, y1 = px_box(box, gray.shape)
    w, h = x1 - x0, y1 - y0
    if shape == "word":
        # ink in a ring around the word (circling / underlining marks)
        ex, ey = int(0.45 * h + 6), int(0.5 * h + 4)
        X0, Y0 = max(0, x0 - ex), max(0, y0 - ey)
        X1, Y1 = min(gray.shape[1], x1 + ex), min(gray.shape[0], y1 + ey)
        region = gray[Y0:Y1, X0:X1]
        mask = np.ones(region.shape, bool)
        mask[max(0, y0 - Y0 - 2): y1 - Y0 + 2, max(0, x0 - X0 - 2): x1 - X0 + 2] = False
        ink = region < INK_LEVEL
        return float(ink[mask].mean()) if mask.any() else 0.0
    # bubbles / boxes: interior, shrunk to avoid the printed outline
    sx, sy = int(0.2 * w), int(0.2 * h)
    inner = gray[y0 + sy: y1 - sy, x0 + sx: x1 - sx]
    if inner.size == 0:
        return 0.0
    if shape == "circle":
        ih, iw = inner.shape
        yy, xx = np.ogrid[:ih, :iw]
        m = ((xx - iw / 2 + 0.5) / (iw / 2)) ** 2 + ((yy - ih / 2 + 0.5) / (ih / 2)) ** 2 <= 1.0
        return float((inner[m] < INK_LEVEL).mean())
    return float((inner < INK_LEVEL).mean())


def extract_choice(gray: np.ndarray, region: dict[str, Any], multi: bool = False,
                   template: Optional[np.ndarray] = None) -> Extraction:
    opts = region.get("options") or []
    if not opts:
        return Extraction(None, "", 0.0, "unreadable", "choice", {"error": "no options defined"})
    shape = opts[0].get("shape", "circle")
    amb, marked = THRESH.get(shape, THRESH["circle"])
    fills = {o["label"]: _fill(gray, o["box"], o.get("shape", "circle")) for o in opts}
    # Per-option reference = ink printed inside that option on the template
    # (e.g. the letter inside a bubble). Options the template itself has
    # marked (a filled-in answer key) fall back to the median reference.
    ref = {k: 0.0 for k in fills}
    if template is not None and template.shape == gray.shape:
        tf = {o["label"]: _fill(template, o["box"], o.get("shape", "circle")) for o in opts}
        tmin = min(tf.values())
        unmarked = [v for v in tf.values() if v - tmin < marked]
        med = float(np.median(unmarked)) if unmarked else tmin
        ref = {k: (v if v - tmin < marked else med) for k, v in tf.items()}
    rel = {k: fills[k] - ref[k] for k in fills}
    base = min(rel.values()) if len(rel) > 1 else 0.0  # global darkening (lighting, blur)
    adj = {k: v - base for k, v in rel.items()}
    selected = sorted([k for k, v in adj.items() if v >= marked])
    ambiguous = sorted([k for k, v in adj.items() if amb <= v < marked])
    # confidence: how far every option is from the decision boundary
    margins = []
    for v in adj.values():
        if v >= marked:
            margins.append(min(1.0, (v - marked) / marked + 0.5))
        elif v < amb:
            margins.append(min(1.0, (amb - v) / amb + 0.5))
        else:
            margins.append(0.3 * min(v - amb, marked - v) / max(1e-6, (marked - amb) / 2))
    conf = float(np.clip(min(margins), 0.0, 1.0))
    detail = {"fills": {k: round(v, 3) for k, v in fills.items()}, "baseline": round(base, 3),
              "selected": selected, "ambiguous": ambiguous, "shape": shape}
    if ambiguous:
        conf = min(conf, 0.45)
        detail["note"] = "Light or partial mark (possible erasure or stray mark): " + ", ".join(ambiguous)
    if not selected:
        if ambiguous:
            return Extraction(None, "?", conf, "low", "choice", detail)
        return Extraction(None, "", max(conf, 0.9), "blank", "choice", detail)
    if len(selected) > 1 and not multi:
        detail["note"] = (detail.get("note", "") + " Multiple options marked.").strip()
        conf = min(conf, 0.9)
    value: Any = selected if (multi or len(selected) > 1) else selected[0]
    return Extraction(value, ", ".join(selected), conf, level_for(conf), "choice", detail)


# ------------------------------------------------------------------ text

def _remove_form_lines(gray: np.ndarray) -> np.ndarray:
    """Erase printed answer lines/box edges but keep handwriting strokes that cross or sit on them."""
    bw = (gray < INK_LEVEL).astype(np.uint8) * 255
    w = gray.shape[1]
    k = max(15, w // 6)
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, gray.shape[0] * 3 // 4))))
    # box edges sit near the sides of the crop; a tall stroke in the middle is handwriting (e.g. "1")
    m = int(0.15 * w)
    vert[:, m:w - m] = 0
    lines = cv2.dilate(cv2.bitwise_or(horiz, vert), np.ones((3, 3), np.uint8))
    # Strokes that leave the line band are handwriting: keep the line pixels directly above/below them.
    off_line = ((bw > 0) & (lines == 0)).astype(np.uint8)
    keep_h = cv2.dilate(off_line, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9)))
    keep_v = cv2.dilate(off_line, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
    k3 = np.ones((3, 3), np.uint8)
    keep = np.where(cv2.dilate(horiz, k3) > 0, keep_h, 0) | np.where(cv2.dilate(vert, k3) > 0, keep_v, 0)
    out = gray.copy()
    out[(lines > 0) & (keep == 0)] = 255
    return out


def clean_text_crop(student: np.ndarray, template: Optional[np.ndarray]) -> np.ndarray:
    out = _remove_form_lines(student)
    if template is not None and template.shape == student.shape:
        t_ink = (template < INK_LEVEL).astype(np.uint8)
        t_ink = cv2.dilate(t_ink, np.ones((5, 5), np.uint8))
        out = out.copy()
        out[t_ink > 0] = 255
    # remove isolated specks
    ink = (out < INK_LEVEL).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 12:
            out[lab == i] = 255
    return out


def has_stroke(gray: np.ndarray) -> bool:
    """True if the crop holds at least one pen-stroke-sized mark (e.g. a small "1" or "-"), however little ink."""
    ink = (gray < INK_LEVEL).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    h = gray.shape[0]
    for i in range(1, n):
        x, y, w, hh, area = stats[i]
        if area >= 20 and (hh >= max(8, 0.2 * h) or w >= max(10, 0.1 * h * 2)):
            return True
    return False


def ink_amount(gray: np.ndarray) -> float:
    return float((gray < INK_LEVEL).mean()) if gray.size else 0.0


def trim_to_ink(gray: np.ndarray, pad: int = 6) -> np.ndarray:
    ys, xs = np.where(gray < INK_LEVEL)
    if len(ys) == 0:
        return gray
    return gray[max(0, ys.min() - pad): ys.max() + pad + 1, max(0, xs.min() - pad): xs.max() + pad + 1]


KIND_FOR_TYPE = {
    "numeric": "number",
    "true_false": "truefalse",
    "multiple_choice": "letter",
    "matching": "letter",
}


def extract_text(gray: np.ndarray, region: dict[str, Any], qtype: str,
                 template: Optional[np.ndarray] = None) -> Extraction:
    blanks = region.get("blanks") or ([region["box"]] if region.get("box") else [])
    if not blanks:
        return Extraction(None, "", 0.0, "unreadable", "text", {"error": "no answer area defined"})
    kind = KIND_FOR_TYPE.get(qtype, "text")
    values: list[Optional[str]] = []
    confs: list[float] = []
    details: list[dict[str, Any]] = []
    for b in blanks:
        s = crop(gray, b)
        t = crop(template, b) if template is not None else None
        c = clean_text_crop(s, t)
        ink = ink_amount(c)
        stroke = has_stroke(c)
        if ink < 0.004 and not stroke:
            values.append(None)
            confs.append(0.95 if ink < 0.002 else 0.7)
            details.append({"ink": round(ink, 4), "blank": True})
            continue
        r = recognize_field(trim_to_ink(c), kind)
        txt = " ".join(r.text.split())
        if kind == "letter":
            txt = txt.upper()
        if not txt:
            values.append("")
            confs.append(0.0)
            details.append({"ink": round(ink, 4), "unreadable": True, "backend": r.backend})
            continue
        values.append(txt)
        confs.append(r.confidence)
        details.append({"ink": round(ink, 4), "backend": r.backend,
                        "candidates": [(c_[0], round(c_[1], 3)) for c_ in (r.candidates or [])][:4]})
    detail: dict[str, Any] = {"blanks": details}
    if all(v is None for v in values):
        return Extraction(None, "", min(confs), "blank", "text", detail)
    if any(v == "" for v in values):
        disp = " | ".join(v if v else "?" for v in values)
        return Extraction(values if len(values) > 1 else None, disp, 0.0, "unreadable", "ocr", detail)
    conf = float(min(c for v, c in zip(values, confs) if v is not None)) if any(v is not None for v in values) else 0.0
    if any(v is None for v in values):
        conf = min(conf, 0.8)  # some blanks empty: plausible but worth a look
    value: Any = values if len(values) > 1 else values[0]
    disp = " | ".join(v if v is not None else "—" for v in values)
    return Extraction(value, disp, conf, level_for(conf), "ocr", detail)


def extract_answer(gray: np.ndarray, region: Optional[dict[str, Any]], qtype: str,
                   template: Optional[np.ndarray] = None, multi: bool = False) -> Extraction:
    if not region:
        return Extraction(None, "", 0.0, "unreadable", "none", {"error": "No answer region is defined for this question."})
    if region.get("kind") == "choice":
        return extract_choice(gray, region, multi=multi, template=template)
    return extract_text(gray, region, qtype, template)


# ------------------------------------------------------------------ page-level trust

def apply_page_trust(ex: Extraction, align_method: str | None, quality: dict | None) -> Extraction:
    """Lower confidence in a reading when the page itself is unreliable.

    * unusable page                      -> every non-blank reading becomes low (teacher must check)
    * blurry / low-resolution warning    -> handwriting becomes low; marks are capped at medium;
                                            blanks are no longer trusted
    * approximate alignment              -> capped at medium
    Otherwise a clear blank stays blank.
    """
    quality = quality or {}
    codes = {i.get("code") for i in quality.get("issues", []) if i.get("severity") in ("warning", "error")}
    level = quality.get("level")
    cap = 1.0
    if align_method in ("resize", "detected"):
        cap = min(cap, 0.6)
    if codes & {"blurry", "low_resolution"}:
        cap = min(cap, 0.75 if ex.method == "choice" else 0.5)
    if level == "unusable":
        cap = min(cap, 0.5)
    # On a blurry or low-resolution page faint writing can vanish, so "blank" is not trustworthy either.
    blank_ok = level != "unusable" and not (codes & {"blurry", "low_resolution"})
    if cap < 1.0 and ex.level != "unreadable" and (ex.level != "blank" or not blank_ok):
        ex.confidence = min(ex.confidence, cap)
        ex.level = level_for(ex.confidence)
    return ex
