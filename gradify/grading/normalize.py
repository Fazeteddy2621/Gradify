"""Text normalisation for answer comparison.

Only formatting is normalised (case, whitespace, quote/dash variants, and
optionally sentence punctuation). Mathematical symbols are never removed.
"""
from __future__ import annotations

import re
import unicodedata

_QUOTES = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u00b4": "'", "`": "'"}
_DASHES = {"\u2212": "-", "\u2013": "-", "\u2014": "-", "\u2010": "-", "\u2011": "-"}
_SENTENCE_PUNCT = ".,;:!?\"'()[]{}"


def normalize_text(s: str | None, case_sensitive: bool = False, strip_punctuation: bool = True) -> str:
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    for a, b in {**_QUOTES, **_DASHES}.items():
        s = s.replace(a, b)
    s = " ".join(s.split())
    if strip_punctuation:
        # strip punctuation at the ends of words, keep it inside tokens such as
        # "3.5", "x-ray", "o'clock"; never touch math operators + - * / = ^ < > %
        toks = []
        for t in s.split(" "):
            t2 = t.strip(_SENTENCE_PUNCT)
            toks.append(t2 if t2 else t)
        s = " ".join(x for x in toks if x)
    if not case_sensitive:
        s = s.casefold()
    return s


def similarity(a: str, b: str) -> float:
    """Normalised Levenshtein similarity 0..1 (used only to flag likely OCR
    misreads for review — never to award credit)."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return 1.0 - prev[-1] / max(len(a), len(b))


TRUE_WORDS = {"t", "true", "yes", "y", "correct", "right"}
FALSE_WORDS = {"f", "false", "no", "n", "incorrect", "wrong"}


def normalize_tf(s) -> str | None:
    if s is None:
        return None
    if isinstance(s, bool):
        return "T" if s else "F"
    t = re.sub(r"[^a-z]", "", str(s).lower())
    if t in TRUE_WORDS:
        return "T"
    if t in FALSE_WORDS:
        return "F"
    return None
