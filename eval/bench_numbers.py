"""Benchmark number recognition on handwriting-style fonts (synthetic).

    python -m eval.bench_numbers
Reports per-backend exact-match accuracy and how often a WRONG reading was
still given high confidence (the dangerous case).
"""
import random

import numpy as np
from PIL import Image, ImageDraw

from eval.synth import font, hand_fonts
from gradify.processing.digits import DigitCNNRecognizer
from gradify.processing.extract import HIGH, clean_text_crop, trim_to_ink
from gradify.processing.ocr import TesseractRecognizer, recognize_field

NUMS = ["16", "40", "3/4", "-4", "4.75", "67", "0.1", "15", "36", "5", "81", "63", "20", "1", "-8", "12", "250", "7.5", "99", "1/2"]


def render(text: str, f: str, rng: random.Random) -> np.ndarray:
    img = Image.new("L", (420, 110), 255)
    lay = Image.new("L", (420, 110), 0)
    ImageDraw.Draw(lay).text((20, 15), text, font=font(f, rng.randint(40, 52)), fill=255)
    lay = lay.rotate(rng.uniform(-4, 4), resample=Image.BICUBIC)
    img.paste(Image.new("L", lay.size, rng.randint(15, 80)), (0, 0), lay)
    return trim_to_ink(clean_text_crop(np.array(img), None))


def main() -> None:
    rng = random.Random(7)
    backends = {"tesseract": TesseractRecognizer(), "digits": DigitCNNRecognizer()}
    stats = {k: [0, 0, 0] for k in list(backends) + ["combined"]}  # correct, total, confident-wrong
    for f in hand_fonts():
        for t in NUMS:
            crop = render(t, f, rng)
            outs = {k: b.recognize(crop, "number") for k, b in backends.items() if b.available()}
            outs["combined"] = recognize_field(crop, "number")
            for k, r in outs.items():
                got = (r.text or "").replace(" ", "")
                s = stats[k]
                s[1] += 1
                if got == t:
                    s[0] += 1
                elif r.confidence >= HIGH:
                    s[2] += 1
    for k, (c, n, bad) in stats.items():
        if n:
            print(f"{k:10s} exact {c}/{n} = {c / n:.1%}   wrong-but-high-confidence {bad}/{n} = {bad / n:.1%}")


if __name__ == "__main__":
    main()
