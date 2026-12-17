"""Synthetic worksheet generator with exact ground truth.

Renders printed worksheets in several layouts, then "fills them in" with
bubble marks, check marks, circled words, and handwriting-style fonts, and
optionally degrades them like phone photos (perspective, rotation, blur,
lighting, JPEG noise).

IMPORTANT: handwriting fonts are a stand-in for real handwriting. Results on
these images measure the pipeline mechanics (layout, alignment, association,
mark detection, grading) and give an *optimistic* estimate for handwriting.
Real accuracy must be measured on real, consented student work.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1700, 2200  # US Letter @ 200 DPI
FONT_DIR = Path(__file__).parent / "fonts"
PRINT_FONTS = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
]
BOLD_FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"

WORDS_BANK = [
    ("What is the capital of France?", "Paris", ["Lyon", "Nice", "Rome"]),
    ("Name the largest planet.", "Jupiter", ["Mars", "Venus", "Earth"]),
    ("What gas do plants absorb?", "carbon dioxide", ["oxygen", "nitrogen", "helium"]),
    ("Opposite of hot?", "cold", ["warm", "wet", "big"]),
    ("Color of the sky on a clear day?", "blue", ["green", "red", "grey"]),
    ("Who wrote Romeo and Juliet?", "Shakespeare", ["Dickens", "Austen", "Twain"]),
    ("Frozen water is called?", "ice", ["steam", "snowman", "rain"]),
    ("Plural of mouse?", "mice", ["mouses", "meese", "mices"]),
    ("Primary colour mixed with blue to make green?", "yellow", ["red", "white", "black"]),
    ("Closest star to Earth?", "Sun", ["Moon", "Sirius", "Vega"]),
]
MATH_BANK = [
    ("7 + 8 =", "15", ["14", "16", "51"]),
    ("12 x 3 =", "36", ["33", "39", "15"]),
    ("45 / 9 =", "5", ["6", "4", "9"]),
    ("3.5 + 1.25 =", "4.75", ["4.5", "5.75", "47.5"]),
    ("1/2 + 1/4 =", "3/4", ["2/6", "1/6", "2/4"]),
    ("-6 + 2 =", "-4", ["4", "-8", "8"]),
    ("25% of 80 =", "20", ["25", "40", "16"]),
    ("9 squared =", "81", ["18", "72", "99"]),
    ("100 - 37 =", "63", ["73", "67", "53"]),
    ("0.2 x 5 =", "1", ["10", "0.1", "2"]),
]
TF_BANK = [
    ("The Earth orbits the Sun.", "T"),
    ("Spiders are insects.", "F"),
    ("Water boils at 100 C at sea level.", "T"),
    ("The Pacific is the smallest ocean.", "F"),
    ("A triangle has three sides.", "T"),
    ("Bats are birds.", "F"),
    ("Ice is colder than steam.", "T"),
    ("The Moon is a planet.", "F"),
    ("Fish live in water.", "T"),
    ("Five is an even number.", "F"),
]
FILL_BANK = [
    ("The ____ rises in the east and sets in the ____.", ["sun", "west"]),
    ("A ____ has four legs and says ____.", ["dog", "woof"]),
    ("Ice melts into ____ and then turns to ____.", ["water", "steam"]),
]
MATCH_BANK = [("Dog", "C"), ("Cat", "A"), ("Cow", "B"), ("Duck", "D")]
MATCH_DEFS = {"A": "meow", "B": "moo", "C": "woof", "D": "quack"}


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def hand_fonts() -> list[str]:
    return sorted(str(p) for p in FONT_DIR.glob("*.ttf"))


@dataclass
class QSpec:
    number: str
    qtype: str  # multiple_choice | true_false | short_answer | numeric | fill_blank | matching
    style: str
    prompt: str
    correct: Any
    options: list[str] = field(default_factory=list)
    option_text: list[str] = field(default_factory=list)
    distractors: list[Any] = field(default_factory=list)
    # filled at render time: pixel geometry for marking
    geo: dict[str, Any] = field(default_factory=dict)


@dataclass
class Sheet:
    layout: str
    questions: list[QSpec]
    pages: int = 1
    title: str = "Unit Review Worksheet"
    print_font: str = PRINT_FONTS[0]
    two_column: bool = False


def make_sheet(rng: random.Random, layout: str = "mixed", n: int = 10) -> Sheet:
    qs: list[QSpec] = []
    num = 1
    words = rng.sample(WORDS_BANK, len(WORDS_BANK))
    maths = rng.sample(MATH_BANK, len(MATH_BANK))
    tfs = rng.sample(TF_BANK, len(TF_BANK))

    def mc(style: str, src) -> QSpec:
        nonlocal num
        prompt, ans, ds = src
        opts = [ans] + ds[:3]
        rng.shuffle(opts)
        letters = ["A", "B", "C", "D"][: len(opts)]
        q = QSpec(str(num), "multiple_choice", style, prompt, letters[opts.index(ans)], letters, opts)
        num += 1
        return q

    plan: list[str]
    if layout == "mc":
        plan = ["mc_inside"] * n
    elif layout == "mc_beside":
        plan = ["mc_beside", "mc_check"] * (n // 2)
    elif layout == "short":
        plan = ["short", "numeric"] * (n // 2)
    elif layout == "math":
        plan = ["numeric"] * n
    elif layout == "tf":
        plan = ["tf_bubble", "tf_words"] * (n // 2)
    elif layout == "matching":
        plan = ["match"] * 4 + ["short"] * 2
    else:  # mixed
        plan = ["mc_inside", "mc_inside", "mc_beside", "tf_bubble", "tf_words", "short", "numeric", "numeric", "fill", "mc_check"]
    for st in plan:
        if st in ("mc_inside", "mc_beside", "mc_check"):
            src = words.pop() if (rng.random() < 0.5 and words) else maths.pop()
            qs.append(mc(st, src))
        elif st in ("tf_bubble", "tf_words"):
            p, a = tfs.pop()
            qs.append(QSpec(str(num), "true_false", st, p, a, ["T", "F"]))
            num += 1
        elif st == "short":
            p, a, ds = words.pop()
            qs.append(QSpec(str(num), "short_answer", st, p, a, distractors=ds))
            num += 1
        elif st == "numeric":
            p, a, ds = maths.pop()
            qs.append(QSpec(str(num), "numeric", st, p, a, distractors=ds))
            num += 1
        elif st == "fill":
            p, a = rng.choice(FILL_BANK)
            qs.append(QSpec(str(num), "fill_blank", st, p, a, distractors=[["moon", "east"], ["cat", "moo"]]))
            num += 1
        elif st == "match":
            name, ans = MATCH_BANK[len([q for q in qs if q.style == "match"])]
            qs.append(QSpec(str(num), "matching", st, name, ans, ["A", "B", "C", "D"]))
            num += 1
    two_col = layout in ("mc", "math") and rng.random() < 0.5
    pf = rng.choice(PRINT_FONTS)
    pages = 2 if (layout == "mixed" and n > 6 and rng.random() < 0.4) else 1
    return Sheet(layout, qs, pages, print_font=pf, two_column=two_col)


# ------------------------------------------------------------------ rendering

def render_blank(sheet: Sheet) -> list[Image.Image]:
    """Render the printed worksheet; records geometry of answer elements."""
    imgs = [Image.new("L", (W, H), 255) for _ in range(sheet.pages)]
    draws = [ImageDraw.Draw(i) for i in imgs]
    f = font(sheet.print_font, 34)
    fb = font(BOLD_FONT, 48)
    small = font(sheet.print_font, 30)
    for pi, d in enumerate(draws):
        d.text((150, 110), sheet.title + (f" (page {pi + 1})" if sheet.pages > 1 else ""), font=fb, fill=0)
        if pi == 0:
            d.text((150, 210), "Name:", font=f, fill=0)
            d.line([(270, 245), (900, 245)], fill=0, width=3)
            d.text((960, 210), "Date:", font=f, fill=0)
            d.line([(1060, 245), (1450, 245)], fill=0, width=3)
    per_page = math.ceil(len(sheet.questions) / sheet.pages)
    if not sheet.two_column:
        # paginate by height so nothing runs off the page
        page_of, pi, y = [], 0, 330
        for q in sheet.questions:
            if y + _height(q) > H - 150:
                pi, y = pi + 1, 230
            page_of.append(pi)
            y += _height(q)
        if page_of[-1] + 1 > sheet.pages:
            sheet.pages = page_of[-1] + 1
            imgs = [Image.new("L", (W, H), 255) for _ in range(sheet.pages)]
            draws = [ImageDraw.Draw(i) for i in imgs]
            for k, d in enumerate(draws):
                d.text((150, 110), sheet.title + f" (page {k + 1})", font=fb, fill=0)
                if k == 0:
                    d.text((150, 210), "Name:", font=f, fill=0)
                    d.line([(270, 245), (900, 245)], fill=0, width=3)
                    d.text((960, 210), "Date:", font=f, fill=0)
                    d.line([(1060, 245), (1450, 245)], fill=0, width=3)
    col_w = (W - 300) // (2 if sheet.two_column else 1)
    for idx, q in enumerate(sheet.questions):
        pi = idx // per_page if sheet.two_column else page_of[idx]
        d = draws[pi]
        local = idx % per_page if sheet.two_column else idx - page_of.index(pi)
        if sheet.two_column:
            col = 0 if local < math.ceil(per_page / 2) else 1
            row = local if col == 0 else local - math.ceil(per_page / 2)
            x0 = 150 + col * col_w
            y = 330 + row * 170
        else:
            x0 = 150
            first = page_of.index(pi)
            y = (330 if pi == 0 else 230) + sum(_height(s) for s in sheet.questions[first: idx])
        q.geo = {"page": pi}
        num = f"{q.number}."
        if q.style == "match":
            d.line([(x0, y + 36), (x0 + 90, y + 36)], fill=0, width=3)
            q.geo["blank"] = (x0, y - 15, 90, 55)
            d.text((x0 + 110, y), num, font=f, fill=0)
            d.text((x0 + 170, y), q.prompt, font=f, fill=0)
            if local == 0:
                for k, (lab, txt) in enumerate(MATCH_DEFS.items()):
                    d.text((1000, y + k * 60), f"{lab}) {txt}", font=f, fill=0)
            continue
        d.text((x0, y), num, font=f, fill=0)
        tx = x0 + 70
        if q.style == "mc_inside":
            d.text((tx, y), q.prompt, font=f, fill=0)
            by = y + 60
            bx = tx
            q.geo["bubbles"] = {}
            for k, lab in enumerate(q.options):
                r = 22
                cx, cy = bx + r, by + r
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=0, width=3)
                tw = d.textlength(lab, font=small)
                d.text((cx - tw / 2, cy - 17), lab, font=small, fill=0)
                q.geo["bubbles"][lab] = (cx, cy, r)
                otext = str(q.option_text[k])
                if sheet.two_column:
                    while d.textlength(otext, font=small) > 95:
                        otext = otext[:-1]
                d.text((cx + r + 12, cy - 18), otext, font=small, fill=0)
                bx += max(200, int(d.textlength(str(q.option_text[k]), font=small)) + 90) if not sheet.two_column else 170
        elif q.style in ("mc_beside", "mc_check"):
            d.text((tx, y), q.prompt, font=f, fill=0)
            q.geo["bubbles"] = {}
            for k, lab in enumerate(q.options):
                yy = y + 55 + k * 52
                r = 17
                cx, cy = tx + 20, yy + 19
                if q.style == "mc_check":
                    d.rectangle([cx - r, cy - r, cx + r, cy + r], outline=0, width=3)
                else:
                    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=0, width=3)
                q.geo["bubbles"][lab] = (cx, cy, r)
                d.text((cx + r + 14, yy), f"{lab}. {q.option_text[k]}", font=small, fill=0)
        elif q.style == "tf_bubble":
            d.text((tx, y), q.prompt, font=f, fill=0)
            q.geo["bubbles"] = {}
            bx = tx
            for lab in ("T", "F"):
                r = 22
                cx, cy = bx + r, y + 60 + r
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=0, width=3)
                tw = d.textlength(lab, font=small)
                d.text((cx - tw / 2, cy - 17), lab, font=small, fill=0)
                q.geo["bubbles"][lab] = (cx, cy, r)
                bx += 140
        elif q.style == "tf_words":
            d.text((tx, y), q.prompt, font=f, fill=0)
            q.geo["words"] = {}
            wx = tx
            for lab, word in (("T", "True"), ("F", "False")):
                d.text((wx, y + 60), word, font=f, fill=0)
                tw = d.textlength(word, font=f)
                q.geo["words"][lab] = (wx, y + 60, int(tw), 40)
                wx += int(tw) + 120
        elif q.style in ("short", "numeric"):
            d.text((tx, y), q.prompt, font=f, fill=0)
            lx = tx + int(d.textlength(q.prompt, font=f)) + 30
            if lx > x0 + col_w - 250:
                lx, ly = tx, y + 100
            else:
                ly = y + 38
            lx2 = min(lx + 380, x0 + col_w - 20)
            d.line([(lx, ly), (lx2, ly)], fill=0, width=3)
            q.geo["blanks"] = [(lx, ly - 60, lx2 - lx, 60)]
        elif q.style == "fill":
            parts = q.prompt.split("____")
            cx = tx
            q.geo["blanks"] = []
            for k, part in enumerate(parts):
                d.text((cx, y), part, font=f, fill=0)
                cx += int(d.textlength(part, font=f))
                if k < len(parts) - 1:
                    d.line([(cx + 5, y + 38), (cx + 205, y + 38)], fill=0, width=3)
                    q.geo["blanks"].append((cx + 5, y - 22, 200, 60))
                    cx += 215
    return imgs


def _height(q: QSpec) -> int:
    return {"mc_inside": 150, "mc_beside": 290, "mc_check": 290, "tf_bubble": 150, "tf_words": 150,
            "short": 120, "numeric": 120, "fill": 110, "match": 90}.get(q.style, 140)


def _ink(rng: random.Random) -> int:
    return rng.randint(15, 80)


def write_hand(img: Image.Image, box: tuple, text: str, rng: random.Random, fonts: list[str], hand: str) -> None:
    x, y, w, h = box
    size = rng.randint(40, 52)
    fnt = font(hand, size)
    layer = Image.new("L", (int(w * 1.6) + 40, h + 60), 0)
    dl = ImageDraw.Draw(layer)
    dl.text((10, 10), text, font=fnt, fill=255)
    layer = layer.rotate(rng.uniform(-4, 4), expand=False, resample=Image.BICUBIC)
    color = _ink(rng)
    ox = int(x + rng.randint(5, 25))
    oy = int(y + h - size - 18 + rng.randint(-6, 4))
    img.paste(Image.new("L", layer.size, color), (ox, oy), layer)


def fill_bubble(d: ImageDraw.ImageDraw, cx, cy, r, rng: random.Random, style: str = "fill") -> None:
    color = _ink(rng)
    if style == "check":
        pts = [(cx - r * 0.7, cy), (cx - r * 0.15, cy + r * 0.7), (cx + r * 0.9, cy - r * 0.9)]
        d.line(pts, fill=color, width=6)
    elif style == "x":
        d.line([(cx - r * .8, cy - r * .8), (cx + r * .8, cy + r * .8)], fill=color, width=6)
        d.line([(cx + r * .8, cy - r * .8), (cx - r * .8, cy + r * .8)], fill=color, width=6)
    else:
        jr = r * rng.uniform(0.75, 0.95)
        d.ellipse([cx - jr + rng.uniform(-2, 2), cy - jr, cx + jr, cy + jr + rng.uniform(-2, 2)], fill=color)


def fill_sheet(sheet: Sheet, blanks: list[Image.Image], rng: random.Random, answers: dict[str, Any],
               name: Optional[str], hand: Optional[str] = None) -> list[Image.Image]:
    pages = [b.copy() for b in blanks]
    hf = hand_fonts()
    hand = hand or (rng.choice(hf) if hf else PRINT_FONTS[0])
    if name:
        write_hand(pages[0], (280, 185, 600, 60), name, rng, hf, hand)
    for q in sheet.questions:
        a = answers.get(q.number)
        if a is None:
            continue
        img = pages[q.geo["page"]]
        d = ImageDraw.Draw(img)
        if "bubbles" in q.geo:
            sel = a if isinstance(a, list) else [a]
            for lab in sel:
                cx, cy, r = q.geo["bubbles"][lab]
                fill_bubble(d, cx, cy, r, rng, "check" if q.style == "mc_check" and rng.random() < 0.6 else ("x" if q.style == "mc_check" else "fill"))
        elif "words" in q.geo:
            x, y, w, h = q.geo["words"][a]
            col = _ink(rng)
            d.ellipse([x - 22, y - 14, x + w + 22, y + h + 16], outline=col, width=5)
        elif "blanks" in q.geo:
            vals = a if isinstance(a, list) else [a]
            for bx, v in zip(q.geo["blanks"], vals):
                if v:
                    write_hand(img, bx, str(v), rng, hf, hand)
        elif "blank" in q.geo:
            write_hand(img, q.geo["blank"], str(a), rng, hf, hand)
    return pages


def random_answers(sheet: Sheet, rng: random.Random, p_correct: float = 0.7, p_blank: float = 0.05) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for q in sheet.questions:
        r = rng.random()
        if r < p_blank:
            out[q.number] = None
        elif r < p_blank + p_correct:
            out[q.number] = q.correct
        else:
            if q.qtype in ("multiple_choice", "matching"):
                out[q.number] = rng.choice([o for o in q.options if o != q.correct])
            elif q.qtype == "true_false":
                out[q.number] = "F" if q.correct == "T" else "T"
            elif q.qtype == "fill_blank":
                out[q.number] = rng.choice(q.distractors)
            else:
                out[q.number] = rng.choice(q.distractors)
    return out


# ------------------------------------------------------------------ degradation

def degrade(img: Image.Image, rng: random.Random, kind: str) -> np.ndarray:
    a = np.array(img.convert("RGB"))[:, :, ::-1].copy()
    if kind == "clean":
        return a
    if kind == "scan":
        ang = rng.uniform(-2.5, 2.5)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
        a = cv2.warpAffine(a, M, (W, H), borderValue=(255, 255, 255))
        noise = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 6, a.shape)
        return np.clip(a + noise, 0, 255).astype(np.uint8)
    if kind in ("photo", "photo_dim", "photo_blur", "rotated90", "rotated180"):
        bg = np.full((int(H * 1.25), int(W * 1.25), 3), (rng.randint(60, 120),) * 3, np.uint8)
        BH, BW = bg.shape[:2]
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        j = lambda: rng.uniform(-0.04, 0.04) * W  # noqa: E731
        ox, oy = (BW - W) / 2, (BH - H) / 2
        dst = np.float32([[ox + j(), oy + j()], [ox + W + j(), oy + j()], [ox + W + j(), oy + H + j()], [ox + j(), oy + H + j()]])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(a, M, (BW, BH), borderMode=cv2.BORDER_TRANSPARENT, dst=bg.copy())
        # lighting gradient
        gx = np.linspace(rng.uniform(0.75, 0.95), rng.uniform(0.95, 1.05), BW)[None, :, None]
        gy = np.linspace(rng.uniform(0.85, 1.0), rng.uniform(0.9, 1.05), BH)[:, None, None]
        light = gx * gy * (0.6 if kind == "photo_dim" else 1.0)
        out = np.clip(warped * light, 0, 255).astype(np.uint8)
        if kind == "photo_blur":
            out = cv2.GaussianBlur(out, (0, 0), 4.0)
        else:
            out = cv2.GaussianBlur(out, (0, 0), 0.8)
        out = cv2.resize(out, None, fx=0.85, fy=0.85, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if kind == "rotated90":
            out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
        if kind == "rotated180":
            out = cv2.rotate(out, cv2.ROTATE_180)
        return out
    if kind == "lowres":
        small = cv2.resize(a, (W // 3, H // 3), interpolation=cv2.INTER_AREA)
        return small
    raise ValueError(kind)


def key_answers(sheet: Sheet) -> dict[str, Any]:
    return {q.number: q.correct for q in sheet.questions}


def ground_truth(sheet: Sheet) -> dict[str, Any]:
    return {"layout": sheet.layout, "pages": sheet.pages,
            "questions": [{"number": q.number, "qtype": q.qtype, "style": q.style, "correct": q.correct,
                           "options": q.options} for q in sheet.questions]}


def save_pdf(pages: list[np.ndarray], path: Path) -> None:
    pil = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)) for p in pages]
    pil[0].save(path, save_all=True, append_images=pil[1:], resolution=200)


if __name__ == "__main__":  # quick visual check
    rng = random.Random(1)
    s = make_sheet(rng, "mixed")
    blanks = render_blank(s)
    out = Path(__file__).parent / "output"
    out.mkdir(exist_ok=True)
    for i, b in enumerate(blanks):
        b.save(out / f"blank_{i}.png")
    st = fill_sheet(s, blanks, rng, random_answers(s, rng), "Alex Kim")
    for i, p in enumerate(st):
        p.save(out / f"student_{i}.png")
        cv2.imwrite(str(out / f"photo_{i}.jpg"), degrade(p, rng, "photo"))
    print(json.dumps(ground_truth(s), indent=1)[:500])
