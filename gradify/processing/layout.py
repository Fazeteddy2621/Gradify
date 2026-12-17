"""Worksheet layout detection.

Given a normalised page (answer key or blank worksheet) this module proposes:
  * question numbers ("1.", "2)", "Q3", "Question 4", "5a.")
  * bubbles / checkboxes with their option labels
  * blank answer lines and answer boxes
  * True/False word choices
  * the student-name field
and associates each answer element with exactly one question.

The output is a *proposal*: each question carries a detection confidence and
the teacher confirms/edits regions in the answer-key editor before grading.
Coordinates in the result are fractions of page width/height so they survive
resizing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from .enhance import binarize
from .ocr import Word, ocr_page_words

Q_RE = re.compile(r"^(?:Q|q|#)?\(?(\d{1,3})([a-zA-Z])?[\.\):]$")
Q_PLAIN_RE = re.compile(r"^(?:Q|q|#)?(\d{1,3})([a-zA-Z])?$")
LABEL_RE = re.compile(r"^[\(\[]?([A-Ha-h])[\)\]\.:]?$")
TF_WORDS = {"true": "T", "false": "F", "t": "T", "f": "F"}


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    def iou(self, o: "Box") -> float:
        ix = max(0, min(self.x2, o.x2) - max(self.x, o.x))
        iy = max(0, min(self.y2, o.y2) - max(self.y, o.y))
        inter = ix * iy
        u = self.w * self.h + o.w * o.h - inter
        return inter / u if u else 0.0

    def contains_pt(self, x: float, y: float) -> bool:
        return self.x <= x <= self.x2 and self.y <= y <= self.y2

    def norm(self, W: int, H: int) -> list[float]:
        return [round(self.x / W, 5), round(self.y / H, 5), round(self.w / W, 5), round(self.h / H, 5)]


def union(boxes: list[Box]) -> Box:
    x = min(b.x for b in boxes)
    y = min(b.y for b in boxes)
    return Box(x, y, max(b.x2 for b in boxes) - x, max(b.y2 for b in boxes) - y)


@dataclass
class Mark:
    """A bubble or checkbox."""
    box: Box
    shape: str  # circle | square
    label: Optional[str] = None


@dataclass
class QuestionNumber:
    label: str  # "1", "2a"
    box: Box
    conf: float
    words_after: list[Word] = field(default_factory=list)
    conf_strong: bool = False


@dataclass
class LayoutResult:
    width: int
    height: int
    words: list[Word]
    questions: list[dict[str, Any]]
    name_region: Optional[dict[str, Any]]
    marks: list[Mark]
    lines: list[Box]
    boxes: list[Box]
    columns: list[int]
    warnings: list[str]


# ------------------------------------------------------------------ primitives

def detect_marks(bw: np.ndarray, text_h: float) -> list[Mark]:
    """Find bubbles (circles/ellipses) and checkboxes (squares).

    Letters such as "O"/"o"/"0" have a similar shape; they are rejected because
    letters touch neighbouring letters (small horizontal gap), whereas printed
    bubbles stand apart from surrounding text.
    """
    H, W = bw.shape
    min_s = max(12, int(0.75 * text_h))
    max_s = max(min_s + 8, int(3.2 * text_h))
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found: list[Mark] = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if not (min_s <= w <= max_s and min_s <= h <= max_s):
            continue
        ar = w / float(h)
        if not 0.75 <= ar <= 1.33:
            continue
        area = cv2.contourArea(c)
        peri = cv2.arcLength(c, True)
        if peri == 0 or area < 0.4 * w * h:
            continue
        circ = 4 * np.pi * area / (peri * peri)
        approx = cv2.approxPolyDP(c, 0.04 * peri, True)
        fill_box = area / float(w * h)
        shape = None
        if len(approx) == 4 and fill_box > 0.82 and circ > 0.6:
            shape = "square"
        elif circ > 0.72 and 0.65 < fill_box < 0.86:
            shape = "circle"
        if not shape:
            continue
        found.append(Mark(Box(x, y, w, h), shape))
    found.sort(key=lambda m: -m.box.w * m.box.h)
    merged: list[Mark] = []
    for m in found:
        if any(m.box.iou(o.box) > 0.3 or (o.box.contains_pt(m.box.cx, m.box.cy) and m.box.w < o.box.w) for o in merged):
            continue
        merged.append(m)
    out = []
    for m in merged:
        b = m.box
        g = max(4, int(0.18 * b.w))
        y0, y1 = b.y + int(0.2 * b.h), b.y2 - int(0.2 * b.h)
        left = bw[y0:y1, max(0, b.x - g): max(0, b.x - 2)]
        right = bw[y0:y1, min(W, b.x2 + 2): min(W, b.x2 + g)]
        if (left.size and left.max() > 0) or (right.size and right.max() > 0):
            continue  # touches neighbouring glyphs -> a letter, not a bubble
        # the ring must not be crossed by a horizontal stroke through the middle (e.g. 'e', '0' in "100")
        out.append(m)
    return out


def detect_lines(bw: np.ndarray, text_h: float) -> list[Box]:
    """Horizontal answer lines / underscores."""
    H, W = bw.shape
    k = max(25, int(2.5 * text_h))
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    horiz = cv2.dilate(horiz, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(horiz)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if w >= k and h <= max(10, 0.45 * text_h) and w < 0.95 * W:
            out.append(Box(int(x), int(y), int(w), int(h)))
    return out


def detect_rect_boxes(bw: np.ndarray, text_h: float) -> list[Box]:
    """Large rectangular answer boxes."""
    H, W = bw.shape
    k = max(15, int(1.5 * text_h))
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    grid = cv2.bitwise_or(horiz, vert)
    contours, hier = cv2.findContours(grid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out: list[Box] = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 3 * text_h or h < 1.4 * text_h or w > 0.97 * W or h > 0.6 * H:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) != 4:
            continue
        if cv2.contourArea(c) < 0.8 * w * h:
            continue
        out.append(Box(x, y, w, h))
    # keep innermost boxes (table cells) — drop boxes containing other boxes
    res = []
    for b in out:
        if any(o is not b and b.contains_pt(o.cx, o.cy) and o.w * o.h < 0.8 * b.w * b.h for o in out):
            continue
        if any(o is not b and o.iou(b) > 0.8 and o.w * o.h > b.w * b.h for o in res):
            continue
        res.append(b)
    return res


def find_question_numbers(words: list[Word], W: int, text_h: float) -> list[QuestionNumber]:
    """Question numbers are number-like tokens that start a text row: nothing
    else printed within a few character widths to their left."""
    def same_row(a: Word, b: Word) -> bool:
        return abs(a.cy - b.cy) < 0.6 * max(a.h, b.h, text_h)

    cands: list[QuestionNumber] = []
    for w in words:
        t = w.text.strip()
        row = [o for o in words if o is not w and same_row(o, w)]
        right = sorted([o for o in row if o.x >= w.x + w.w - 2], key=lambda o: o.x)
        nxt = right[0] if right else None
        label = None
        strong = False
        box = Box(w.x, w.y, w.w, w.h)
        if t.lower().rstrip(":.") in ("question", "q") and nxt and nxt.x - (w.x + w.w) < 1.5 * text_h:
            m = Q_PLAIN_RE.match(nxt.text.rstrip(".):"))
            if m:
                label = m.group(1) + (m.group(2) or "").lower()
                strong = True
                box = Box(w.x, min(w.y, nxt.y), nxt.x + nxt.w - w.x, max(w.h, nxt.h))
                right = right[1:]
        if label is None:
            m = Q_RE.match(t)
            if m:
                label = m.group(1) + (m.group(2) or "").lower()
                strong = True
            elif Q_PLAIN_RE.match(t) and nxt is not None and nxt.x - (w.x + w.w) > 0.8 * text_h:
                m = Q_PLAIN_RE.match(t)
                label = m.group(1) + (m.group(2) or "").lower()
        if label is None:
            continue
        # nothing printed just to the left (answer blanks like "____ 3." are allowed)
        left = [o for o in row if o.x + o.w <= w.x + 2 and w.x - (o.x + o.w) < 2.5 * text_h
                and not re.fullmatch(r"[_\-\.\s]*", o.text)]
        if left:
            continue
        conf = w.conf * (1.0 if strong else 0.6)
        cands.append(QuestionNumber(label, box, conf, right, strong))
    if not cands:
        return []
    strong_c = [c for c in cands if c.conf_strong]
    ref = strong_c if len(strong_c) >= 2 else cands
    xs = np.array([c.box.x for c in ref])
    tol = 0.03 * W
    keep = []
    for c in cands:
        aligned = int(np.sum(np.abs(xs - c.box.x) < tol))
        if (aligned >= 2 or len(cands) <= 2) and (c.conf_strong or len(strong_c) < 2 or aligned >= 1):
            keep.append(c)
    best: dict[str, QuestionNumber] = {}
    for c in keep:
        if c.label not in best or c.conf > best[c.label].conf:
            best[c.label] = c
    return list(best.values())


def column_starts(qnums: list[QuestionNumber], W: int) -> list[int]:
    xs = sorted(q.box.x for q in qnums)
    cols: list[list[int]] = []
    for x in xs:
        if cols and x - cols[-1][-1] < 0.12 * W:
            cols[-1].append(x)
        else:
            cols.append([x])
    return [int(min(c)) for c in cols]


def _sort_key(label: str) -> tuple[int, str]:
    m = re.match(r"(\d+)([a-z]?)", label)
    return (int(m.group(1)), m.group(2)) if m else (10**6, label)


def _label_for_mark(m: Mark, gray: np.ndarray, words: list[Word], text_h: float) -> tuple[Optional[str], Optional[Word]]:
    """Find the option label: a letter printed inside the bubble, or a single
    letter / True / False word right next to it."""
    b = m.box
    # 1) letter inside the bubble: OCR the interior with the ring removed
    pad = int(0.2 * b.w)
    inner = gray[b.y + pad: b.y2 - pad, b.x + pad: b.x2 - pad]
    if inner.size and (inner < 128).mean() > 0.04 and (inner < 128).mean() < 0.6:
        try:
            import pytesseract

            crop = cv2.copyMakeBorder(cv2.resize(inner, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 20, 20, 20, 20,
                                      cv2.BORDER_CONSTANT, value=255)
            t = pytesseract.image_to_string(crop, config="--psm 10 -c tessedit_char_whitelist=ABCDEFGHTF").strip()
            if len(t) == 1:
                return t.upper(), None
        except Exception:
            pass
    # 2) label word immediately to the right
    best, best_d, best_w = None, 1e9, None
    for w in words:
        raw = w.text.strip()
        mm = LABEL_RE.match(raw)
        key = raw.lower().strip(".:()")
        tf = TF_WORDS.get(key) if len(key) > 1 else None
        if not mm and not tf:
            mm = re.match(r"^[\(\[]?([A-Ha-h])[\)\]\.:]", raw)  # "A.10" glued to option text
            if not mm:
                continue
        lab = tf if tf else mm.group(1).upper()
        dy = abs(w.cy - b.cy)
        dx = w.x - b.x2
        if dy < 0.6 * max(b.h, w.h) and -2 <= dx < 1.6 * text_h and dx < best_d:
            best, best_d, best_w = lab, dx, w
    return best, best_w


def _merge_words(primary: list[Word], extra: list[Word]) -> list[Word]:
    out = list(primary)
    for w in extra:
        wb = Box(w.x, w.y, w.w, w.h)
        if any(wb.iou(Box(o.x, o.y, o.w, o.h)) > 0.2 for o in out):
            continue
        out.append(w)
    return out


def recover_missing_tokens(gray: np.ndarray, bw: np.ndarray, words: list[Word], text_h: float) -> list[Word]:
    """Tesseract's page segmentation often drops short isolated tokens such as
    question numbers in their own narrow column. Find word-sized ink blobs that
    no OCR word covers and recognise each one individually."""
    import pytesseract

    kx = max(3, int(0.35 * text_h))
    merged = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, max(1, int(0.15 * text_h)))))
    n, _, stats, _ = cv2.connectedComponentsWithStats(merged)
    covered = np.zeros(bw.shape, np.uint8)
    for w in words:
        covered[w.y: w.y + w.h, w.x: w.x + w.w] = 1
    out: list[Word] = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if not (0.45 * text_h <= h <= 1.6 * text_h and 0.25 * text_h <= w <= 4 * text_h):
            continue
        if covered[y: y + h, x: x + w].mean() > 0.3:
            continue
        crop = gray[max(0, y - 4): y + h + 4, max(0, x - 4): x + w + 4]
        crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        crop = cv2.copyMakeBorder(crop, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        try:
            d = pytesseract.image_to_data(crop, config="--psm 7 --oem 1 -c tessedit_char_whitelist=0123456789.):QqABCDEFGHTFabcdefgh#(",
                                          output_type=pytesseract.Output.DICT)
        except Exception:
            continue
        toks = [(t.strip(), float(c)) for t, c in zip(d["text"], d["conf"]) if t and t.strip() and float(c) >= 0]
        if len(toks) != 1:
            continue
        t, c = toks[0]
        out.append(Word(t, c / 100.0, int(x), int(y), int(w), int(h), block=-1))
    return out


def split_glued_numbers(words: list[Word], bw: np.ndarray, text_h: float) -> list[Word]:
    """Split tokens like "10.12x3=" where OCR glued a question number to the
    following text, using the white gap visible in the image."""
    out: list[Word] = []
    for w in words:
        m = re.match(r"^(\(?(?:Q|q)?\d{1,3}[a-z]?[\.\)])(\S+)$", w.text)
        if not m:
            out.append(w)
            continue
        strip = bw[w.y: w.y + w.h, w.x: w.x + w.w]
        cols = strip.max(axis=0) > 0 if strip.size else np.array([])
        gap_start, run, split_at = None, 0, None
        for i, c in enumerate(cols):
            if not c:
                if run == 0:
                    gap_start = i
                run += 1
            else:
                if run >= 0.5 * text_h and gap_start and gap_start > 0:
                    split_at = (gap_start, i)
                    break
                run = 0
        if not split_at:
            out.append(w)
            continue
        a, b = split_at
        out.append(Word(m.group(1), w.conf, w.x, w.y, a, w.h, w.block, w.par, w.line, w.word_num))
        out.append(Word(m.group(2), w.conf, w.x + b, w.y, w.w - b, w.h, w.block, w.par, w.line, w.word_num + 1))
    return out


def drop_letter_marks(marks: list[Mark], words: list[Word], text_h: float) -> list[Mark]:
    """A 'bubble' immediately followed by lowercase letters is a capital O/Q
    at the start of a word (e.g. "Opposite")."""
    keep = []
    for m in marks:
        letter = False
        for w in words:
            if abs(w.cy - m.box.cy) < 0.5 * max(m.box.h, w.h) and 0 <= w.x - m.box.x2 < 0.3 * text_h and re.match(r"^[a-z]{2}", w.text):
                letter = True
                break
        if not letter:
            keep.append(m)
    return keep


def read_number_token(crop: np.ndarray, hint: str = "") -> Optional[str]:
    """Robustly OCR a short question-number token. Tesseract is unstable on
    tiny crops, so several scales/modes are tried and the first reading that
    looks like a question number wins."""
    import pytesseract

    if crop.size == 0:
        return None
    digits_only = None
    for sc, psm in ((1, 7), (3, 7), (2, 7), (2, 8), (1, 8)):
        c = cv2.copyMakeBorder(cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC), 20, 20, 20, 20,
                               cv2.BORDER_CONSTANT, value=255)
        try:
            t = pytesseract.image_to_string(c, config=f"--psm {psm} -c tessedit_char_whitelist=0123456789.):Qq").strip()
        except Exception:
            return None
        if Q_RE.match(t):
            return t
        if digits_only is None and re.fullmatch(r"\d{1,3}", t):
            digits_only = t
    if digits_only and re.search(r"[.)]", hint):
        return digits_only + "."
    return None


def infer_labels(labels: list[Optional[str]]) -> list[Optional[str]]:
    """Fill labels hidden by a filled bubble using the labels that were read:
    T/F pairs, or a consistent A, B, C… sequence."""
    known = [(i, l) for i, l in enumerate(labels) if l]
    if not known or len(known) == len(labels):
        return labels
    if len(labels) == 2 and all(l in ("T", "F") for _, l in known):
        l0 = known[0][1]
        other = "F" if l0 == "T" else "T"
        return [l0 if i == known[0][0] else other for i in range(2)]
    bases = {ord(l) - i for i, l in known if len(l) == 1 and l.isalpha()}
    if len(bases) == 1:
        b = bases.pop()
        if b >= ord("A") and b + len(labels) - 1 <= ord("Z"):
            return [chr(b + i) for i in range(len(labels))]
    return labels


def reread_margin_tokens(gray: np.ndarray, words: list[Word], qnums: list[QuestionNumber], W: int, text_h: float) -> bool:
    """Re-read row-starting tokens that sit in a question-number column but
    did not parse (e.g. "1." read as "1.0" or "l."). Returns True if any changed."""
    xs = [q.box.x for q in qnums if q.conf_strong]
    if len(xs) < 2:
        return False
    found = {id(q) for q in qnums}
    labeled_boxes = [q.box for q in qnums]
    changed = False
    for w in words:
        if not any(abs(w.x - x) < 0.02 * W for x in xs):
            continue
        if any(Box(w.x, w.y, w.w, w.h).iou(b) > 0.5 for b in labeled_boxes):
            continue
        if w.w > 4 * text_h or Q_RE.match(w.text):
            continue
        if not re.match(r"^[\(\.\dQqlIi|]", w.text):
            continue
        row_left = [o for o in words if o is not w and abs(o.cy - w.cy) < 0.6 * text_h and o.x + o.w <= w.x + 2
                    and w.x - (o.x + o.w) < 2.5 * text_h]
        if row_left:
            continue
        # widen the window: OCR fragments ("." of "2.") must be re-read whole
        cy = int(w.cy)
        y0, y1 = max(0, cy - int(0.8 * text_h)), cy + int(0.8 * text_h)
        x0 = max(0, int(w.x - 1.2 * text_h))
        x1 = int(w.x + w.w + 1.0 * text_h)
        nxt = [o.x for o in words if o is not w and abs(o.cy - w.cy) < 0.6 * text_h and o.x > w.x + w.w]
        if nxt:
            x1 = min(x1, min(nxt) - 2)
        t = read_number_token(gray[y0:y1, x0:max(x0 + 2, x1)], w.text)
        if t and Q_RE.match(t):
            ys, xs_ = np.where(gray[y0:y1, x0:max(x0 + 2, x1)] < 128)
            if len(xs_):
                w.x, w.y = x0 + int(xs_.min()), y0 + int(ys.min())
                w.w, w.h = int(xs_.max() - xs_.min() + 1), int(ys.max() - ys.min() + 1)
            w.text = t
            w.conf = max(w.conf, 0.7)
            changed = True
    return changed


def estimate_text_height(bw: np.ndarray) -> float:
    """Typical word-box height in pixels, estimated from ink components."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    hs = stats[1:, cv2.CC_STAT_HEIGHT]
    ws = stats[1:, cv2.CC_STAT_WIDTH]
    sel = hs[(hs >= 8) & (hs <= 120) & (ws <= 3 * hs) & (ws >= 3)]
    if len(sel) < 10:
        return 0.015 * bw.shape[0]
    return float(np.percentile(sel, 75)) * 1.15


# ------------------------------------------------------------------ main

MATH_PROMPT = re.compile(r"^[\s\d.,+\-\u2212\u00d7\u00f7xX*/()^%=]+$")


def looks_like_math_prompt(text: str) -> bool:
    """True for printed prompts such as "45 / 9 =" or "-6 + 2 =" (digits and operators only, ending in '=')."""
    t = text.strip()
    if not t or not any(c.isdigit() for c in t):
        return False
    return t.endswith("=") and bool(MATH_PROMPT.match(t))


def analyze_layout(gray: np.ndarray, words: Optional[list[Word]] = None, page_index: int = 0) -> LayoutResult:
    H, W = gray.shape
    warnings: list[str] = []
    bw = binarize(gray)
    text_h = estimate_text_height(bw)

    marks = detect_marks(bw, text_h)
    lines = detect_lines(bw, text_h)
    boxes = detect_rect_boxes(bw, text_h)
    lines = [l for l in lines if not any(abs(l.y - b.y) < 6 or abs(l.y2 - b.y2) < 6 for b in boxes if b.x - 6 <= l.x and l.x2 <= b.x2 + 6)]
    boxes = [b for b in boxes if not any(b.iou(m.box) > 0.5 for m in marks)]

    if words is None:
        # OCR a copy with bubbles and answer lines removed: they confuse Tesseract
        clean = gray.copy()
        for m in marks:
            clean[max(0, m.box.y - 2): m.box.y2 + 2, max(0, m.box.x - 2): m.box.x2 + 2] = 255
        for l in lines:
            clean[max(0, l.y - 2): l.y2 + 2, l.x: l.x2] = 255
        words = _merge_words(ocr_page_words(clean, psm=3), ocr_page_words(clean, psm=11))
        words = _merge_words(words, recover_missing_tokens(clean, binarize(clean), words, text_h))
    heights = [w.h for w in words if len(w.text) > 1 and w.conf > 0.6]
    if heights:
        text_h = float(np.median(heights))
    words = split_glued_numbers(words, bw, text_h)
    marks = drop_letter_marks(marks, words, text_h)

    used_label_words: set[int] = set()
    for m in marks:
        lab, w = _label_for_mark(m, gray, words, text_h)
        m.label = lab
        if w is not None:
            used_label_words.add(id(w))

    qnums = find_question_numbers(words, W, text_h)
    if reread_margin_tokens(gray, words, qnums, W, text_h):
        qnums = find_question_numbers(words, W, text_h)
    qnums.sort(key=lambda q: (q.box.y))
    cols = column_starts(qnums, W) if qnums else [0]

    def col_of(x: float) -> int:
        idx = 0
        for i, c in enumerate(cols):
            if x >= c - 0.02 * W:
                idx = i
        return idx

    # name field
    name_region = None
    for i, w in enumerate(words):
        if w.text.lower().rstrip(":") in ("name", "student"):
            if w.text.lower().startswith("student"):
                continue
            # answer line to the right on the same row
            row_lines = [l for l in lines if abs(l.cy - (w.y + w.h)) < 1.2 * text_h and l.x >= w.x + w.w - 5]
            if row_lines:
                l = min(row_lines, key=lambda l: l.x)
                b = Box(l.x, int(l.y - 1.9 * text_h), l.w, int(2.0 * text_h + l.h))
            else:
                b = Box(w.x + w.w + 5, int(w.y - 0.6 * text_h), int(0.35 * W), int(2.0 * text_h))
            name_region = {"page": page_index, "box": b.norm(W, H)}
            lines = [l for l in lines if l not in row_lines]
            break

    # group questions by column and compute cells
    by_col: dict[int, list[QuestionNumber]] = {}
    for q in qnums:
        by_col.setdefault(col_of(q.box.x), []).append(q)
    cells: list[tuple[QuestionNumber, Box, int]] = []
    for ci, qs in by_col.items():
        qs.sort(key=lambda q: q.box.y)
        x0 = cols[ci]
        x1 = cols[ci + 1] if ci + 1 < len(cols) else W
        for k, q in enumerate(qs):
            y0 = int(q.box.y - 0.5 * text_h)
            y1 = int(qs[k + 1].box.y - 0.5 * text_h) if k + 1 < len(qs) else H
            cells.append((q, Box(int(x0 - 0.01 * W), y0, int(x1 - x0), max(1, y1 - y0)), ci))

    def owner(cx: float, cy: float) -> Optional[int]:
        for idx, (q, cell, ci) in enumerate(cells):
            if cell.contains_pt(cx, cy):
                return idx
        # element left of the question number on the same row (e.g. "____ 3. dog")
        best, bd = None, 1e9
        for idx, (q, cell, ci) in enumerate(cells):
            if abs(cy - q.box.cy) < 0.8 * text_h:
                d = abs(q.box.x - cx)
                if d < bd:
                    best, bd = idx, d
        return best

    assigned: dict[int, dict[str, list]] = {i: {"marks": [], "lines": [], "boxes": [], "tf": []} for i in range(len(cells))}
    for m in marks:
        o = owner(m.box.cx, m.box.cy)
        if o is not None:
            assigned[o]["marks"].append(m)
    for l in lines:
        o = owner(l.cx, l.y)
        if o is not None:
            assigned[o]["lines"].append(l)
    for b in boxes:
        o = owner(b.cx, b.y + 0.3 * b.h)
        if o is not None:
            assigned[o]["boxes"].append(b)
    for w in words:
        t = w.text.strip().strip(".:()").lower()
        if t in ("true", "false") or (t in ("t", "f") and id(w) not in used_label_words):
            o = owner(w.cx, w.cy)
            if o is not None and not any(Box(w.x, w.y, w.w, w.h).iou(m.box) > 0 for m in assigned[o]["marks"]):
                assigned[o]["tf"].append(w)

    # A circled True/False word is often misread ("Te"): if only one of the
    # pair was found, accept a same-row word that resembles its partner.
    from ..grading.normalize import similarity
    for idx, a in assigned.items():
        if len(a["tf"]) != 1 or a["marks"]:
            continue
        w0 = a["tf"][0]
        k0 = TF_WORDS[w0.text.strip().strip(".:()").lower()]
        partner = "false" if k0 == "T" else "true"
        cell = cells[idx][1]
        for w in words:
            if w is w0 or abs(w.cy - w0.cy) > 0.6 * text_h or not cell.contains_pt(w.cx, w.cy):
                continue
            t = re.sub(r"[^a-z]", "", w.text.lower())
            if t and (similarity(t, partner) >= 0.5 or (t[0] == partner[0] and len(t) <= 6)):
                a["tf"].append(Word(partner.capitalize(), min(w.conf, 0.6), w.x, w.y, w.w, w.h))
                break

    questions: list[dict[str, Any]] = []
    for idx, (q, cell, ci) in enumerate(cells):
        a = assigned[idx]
        conf = q.conf
        reasons: list[str] = []
        region: dict[str, Any] = {"page": page_index, "question_box": q.box.norm(W, H), "cell": cell.norm(W, H)}
        qtype = "short_answer"
        options: list[str] = []
        if a["marks"]:
            ms = sorted(a["marks"], key=lambda m: (round(m.box.cy / (1.5 * text_h)), m.box.x))
            labels = infer_labels([m.label for m in ms])
            if any(l is None for l in labels) or len(set(labels)) != len(labels):
                labels = [chr(ord("A") + i) for i in range(len(ms))]
                reasons.append("Option letters were not printed/readable; assigned A, B, C… in reading order.")
                conf *= 0.85
            opt = [{"label": l, "box": m.box.norm(W, H), "shape": m.shape} for l, m in zip(labels, ms)]
            region.update(kind="choice", options=opt, box=union([m.box for m in ms]).norm(W, H))
            options = labels
            qtype = "true_false" if set(labels) <= {"T", "F"} and len(labels) == 2 else "multiple_choice"
        elif len(a["tf"]) >= 2:
            ws = sorted(a["tf"], key=lambda w: w.x)[:2]
            opt = [{"label": TF_WORDS[w.text.strip().strip('.:()').lower()], "box": Box(w.x, w.y, w.w, w.h).norm(W, H), "shape": "word"} for w in ws]
            region.update(kind="choice", options=opt, box=union([Box(w.x, w.y, w.w, w.h) for w in ws]).norm(W, H))
            options = [o["label"] for o in opt]
            qtype = "true_false"
        elif a["boxes"] or a["lines"]:
            blanks: list[Box] = []
            for b in a["boxes"]:
                pad = int(0.12 * min(b.w, b.h))
                blanks.append(Box(b.x + pad, b.y + pad, b.w - 2 * pad, b.h - 2 * pad))
            for l in sorted(a["lines"], key=lambda l: (round(l.y / text_h), l.x)):
                blanks.append(Box(l.x, int(l.y - 2.1 * text_h), l.w, int(2.1 * text_h + l.h + 0.3 * text_h)))
            region.update(kind="text", blanks=[b.norm(W, H) for b in blanks], box=union(blanks).norm(W, H))
            qtype = "fill_blank" if len(blanks) > 1 else "short_answer"
            if len(blanks) == 1:
                prompt = [w for w in words if cell.contains_pt(w.cx, w.cy) and w.x > q.box.x2 - 2
                          and not any(b.contains_pt(w.cx, w.cy) for b in blanks) and w.cx < blanks[0].x + 0.2 * text_h]
                if looks_like_math_prompt(" ".join(w.text for w in sorted(prompt, key=lambda w: w.x))):
                    qtype = "numeric"
                    reasons.append("The question looks like a calculation, so it is treated as a numeric answer.")
        else:
            # No explicit answer element: use the space right of the question text
            after = [w for w in q.words_after]
            x_start = (max(w.x + w.w for w in after) + int(0.5 * text_h)) if after else q.box.x2 + int(text_h)
            x_end = cell.x2
            if x_end - x_start < 3 * text_h:
                # nothing to the right: use the area below the question
                b = Box(q.box.x, q.box.y2, cell.w, max(int(2.5 * text_h), cell.y2 - q.box.y2))
            else:
                b = Box(x_start, int(q.box.y - 0.6 * text_h), x_end - x_start, int(2.2 * text_h))
            region.update(kind="text", blanks=[b.norm(W, H)], box=b.norm(W, H), fallback=True)
            conf *= 0.5
            reasons.append("No answer line, box or bubbles found; using the space next to the question.")
        questions.append({
            "number": q.label,
            "qtype": qtype,
            "options": options,
            "region": region,
            "detection_confidence": round(float(min(1.0, conf)), 3),
            "detection_notes": reasons,
            "column": ci,
        })

    # Reading order: column by column, top to bottom
    questions.sort(key=lambda d: (d["column"], d["region"]["question_box"][1]))
    labels = [q["number"] for q in questions]
    nums = sorted({_sort_key(l)[0] for l in labels})
    if nums:
        missing = sorted(set(range(nums[0], nums[-1] + 1)) - set(nums))
        if missing:
            warnings.append("Question numbers not found: " + ", ".join(map(str, missing)) + ". Add them manually if they exist.")
    top = min((q.box.y for q in qnums), default=H)
    unassigned_marks = len([m for m in marks if m.box.y > top]) - sum(len(a["marks"]) for a in assigned.values())
    if unassigned_marks > 0:
        warnings.append(f"{unassigned_marks} bubble(s)/checkbox(es) could not be linked to a question.")
    if not questions:
        warnings.append("No numbered questions were detected on this page.")
    return LayoutResult(W, H, words, questions, name_region, marks, lines, boxes, cols, warnings)
