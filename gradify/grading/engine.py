"""Gradify grading engine.

Independent of OCR, storage and web code: takes a question specification and
a student response (already extracted) and returns a grading decision with an
explanation. Deterministic and fully unit-tested.

Grading never awards credit for "similar" text. Fuzzy similarity is only used
to *flag* a probable misread for teacher review.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .normalize import normalize_text, normalize_tf, similarity
from .numeric import numbers_equal, parse_number

QUESTION_TYPES = {
    "multiple_choice": "Multiple choice",
    "true_false": "True / False",
    "short_answer": "Short answer",
    "numeric": "Numeric",
    "fill_blank": "Fill in the blank",
    "matching": "Matching",
    "subjective": "Written response (teacher graded)",
}
GRADING_METHODS = {
    "auto": "Automatic (best method for the question type)",
    "exact": "Exact match",
    "normalized": "Ignore case, spacing and punctuation",
    "numeric": "Numerical value (with tolerance)",
    "manual": "Teacher grades manually",
}


@dataclass
class QuestionSpec:
    number: str
    qtype: str
    correct: Any = None
    alternatives: list[Any] = field(default_factory=list)
    options: list[str] = field(default_factory=list)
    points: float = 1.0
    method: str = "auto"
    tolerance: float = 0.0
    tolerance_type: str = "absolute"
    partial_credit: bool = False
    case_sensitive: bool = False
    accept_percent: bool = False
    always_review: bool = False


@dataclass
class GradeResult:
    status: str  # correct | incorrect | partial | unanswered | needs_review
    points: Optional[float]
    max_points: float
    method: str
    reason: str
    confidence: float = 1.0  # confidence in the grading decision (not OCR)
    review_reasons: list[str] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return self.status == "needs_review" or bool(self.review_reasons)


def _r(x: float) -> float:
    return round(x + 1e-9, 2)


def _is_blank(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, str):
        return not v.strip()
    if isinstance(v, (list, tuple)):
        return all(_is_blank(x) for x in v)
    return False


def _as_list(v: Any) -> list:
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return list(v)
    if isinstance(v, str) and "," in v and len(v) <= 20 and all(len(p.strip()) <= 2 for p in v.split(",")):
        return [p.strip() for p in v.split(",") if p.strip()]
    return [v]


# ------------------------------------------------------------------ helpers

def match_text(student: str, accepted: list[Any], method: str, case_sensitive: bool) -> tuple[bool, str, float]:
    """Return (matched, explanation, best_similarity)."""
    best_sim = 0.0
    for a in accepted:
        if a is None:
            continue
        if method == "exact":
            ok = str(student).strip() == str(a).strip()
        else:
            ok = normalize_text(student, case_sensitive) == normalize_text(a, case_sensitive)
        if ok:
            return True, f'matches accepted answer "{a}"', 1.0
        best_sim = max(best_sim, similarity(normalize_text(student, case_sensitive), normalize_text(a, case_sensitive)))
    return False, "does not match any accepted answer", best_sim


def match_numeric(student: Any, accepted: list[Any], spec: QuestionSpec) -> tuple[Optional[bool], str]:
    ps = parse_number(student)
    if ps is None:
        return None, "the response is not a number"
    for a in accepted:
        pa = parse_number(a)
        if pa is None:
            continue
        ok, why = numbers_equal(ps, pa, spec.tolerance, spec.tolerance_type, spec.accept_percent)
        if ok:
            return True, f"{why} to {a}"
    return False, f"{student} is not equal to {accepted[0]}" if accepted else "no numeric key"


def _accepted(spec: QuestionSpec) -> list[Any]:
    return [spec.correct] + [a for a in (spec.alternatives or []) if a not in (None, "")]


# ------------------------------------------------------------------ by type

def _grade_choice(spec: QuestionSpec, response: Any) -> GradeResult:
    key = sorted(str(x).upper() for x in _as_list(spec.correct))
    alts = [sorted(str(x).upper() for x in _as_list(a)) for a in spec.alternatives or []]
    got = sorted({str(x).upper().strip() for x in _as_list(response) if str(x).strip()})
    P = spec.points
    if not key:
        return GradeResult("needs_review", None, P, "choice", "The answer key has no correct option.", 0.0, ["missing key"])
    if got == key or got in alts:
        return GradeResult("correct", P, P, "choice", f"Selected {', '.join(got)}.")
    if len(key) == 1:
        if len(got) > 1:
            r = GradeResult("incorrect", 0.0, P, "choice", f"More than one option selected ({', '.join(got)}); the answer is {key[0]}.")
            r.review_reasons.append("Multiple options marked — check for an erased answer.")
            r.confidence = 0.6
            return r
        return GradeResult("incorrect", 0.0, P, "choice", f"Selected {', '.join(got)}; the answer is {key[0]}.")
    # multi-select question
    right = len(set(got) & set(key))
    wrong = len(set(got) - set(key))
    if spec.partial_credit:
        frac = max(0.0, (right - wrong) / len(key))
        pts = _r(P * frac)
        status = "correct" if frac == 1 else ("partial" if pts > 0 else "incorrect")
        return GradeResult(status, pts, P, "choice-partial",
                           f"{right} of {len(key)} correct options selected, {wrong} incorrect selected.")
    return GradeResult("incorrect", 0.0, P, "choice", f"Selected {', '.join(got) or 'nothing'}; the answer is {', '.join(key)}.")


def _grade_tf(spec: QuestionSpec, response: Any) -> GradeResult:
    P = spec.points
    key = normalize_tf(spec.correct)
    got = normalize_tf(response[0] if isinstance(response, list) and len(response) == 1 else response)
    if isinstance(response, list) and len(response) > 1:
        r = GradeResult("incorrect", 0.0, P, "true_false", "Both True and False are marked.", 0.5)
        r.review_reasons.append("Both True and False appear marked.")
        return r
    if key is None:
        return GradeResult("needs_review", None, P, "true_false", "The answer key is not True or False.", 0.0, ["missing key"])
    if got is None:
        return GradeResult("needs_review", None, P, "true_false", f'Could not interpret "{response}" as True or False.', 0.0,
                           ["Response is not clearly True or False."])
    word = {"T": "True", "F": "False"}
    if got == key:
        return GradeResult("correct", P, P, "true_false", f"Answered {word[got]}.")
    return GradeResult("incorrect", 0.0, P, "true_false", f"Answered {word[got]}; the answer is {word[key]}.")


def _grade_text(spec: QuestionSpec, response: Any, recognition_level: str) -> GradeResult:
    P = spec.points
    method = spec.method if spec.method in ("exact", "normalized", "numeric") else "auto"
    accepted = _accepted(spec)
    if method == "numeric" or (method == "auto" and spec.qtype == "numeric"):
        ok, why = match_numeric(response, accepted, spec)
        if ok:
            return GradeResult("correct", P, P, "numeric", why.capitalize() + ".")
        if ok is None:
            r = GradeResult("incorrect", 0.0, P, "numeric", f'"{response}" could not be read as a number.', 0.5)
            r.review_reasons.append("Response is not a recognisable number.")
            return r
        r = GradeResult("incorrect", 0.0, P, "numeric", why + ".")
        # a near-miss in digits is a classic OCR error: flag if recognition is not certain
        tsim = max((similarity(str(response).replace(" ", ""), str(a).replace(" ", "")) for a in accepted if a), default=0)
        if recognition_level != "high" and tsim >= 0.5:
            r.review_reasons.append("Close to the correct number — possible misread.")
            r.confidence = 0.6
        return r
    m = "exact" if method == "exact" else "normalized"
    ok, why, sim = match_text(str(response), accepted, m, spec.case_sensitive)
    if not ok and method == "auto":
        # numbers written in a text question: compare numerically as well
        okn, whyn = match_numeric(response, accepted, spec)
        if okn:
            return GradeResult("correct", P, P, "numeric", whyn.capitalize() + ".")
    if ok:
        return GradeResult("correct", P, P, m, why.capitalize() + ".")
    r = GradeResult("incorrect", 0.0, P, m, f'"{response}" does not match the accepted answer(s): '
                    + ", ".join(f'"{a}"' for a in accepted if a not in (None, "")) + ".")
    if sim >= 0.75:
        r.review_reasons.append(f"Very similar to an accepted answer ({sim:.0%}) — check spelling or a misread. No credit was given automatically.")
        r.confidence = 0.55
    return r


def _grade_fill(spec: QuestionSpec, response: Any, recognition_level: str) -> GradeResult:
    P = spec.points
    key = _as_list(spec.correct)
    alts = spec.alternatives or []
    got = response if isinstance(response, list) else [response]
    if len(got) < len(key):
        got = list(got) + [None] * (len(key) - len(got))
    results: list[GradeResult] = []
    for i, k in enumerate(key):
        blank_alts = [a[i] if isinstance(a, list) and i < len(a) else None for a in alts]
        sub = QuestionSpec(f"{spec.number}.{i + 1}", "short_answer", k, [a for a in blank_alts if a], points=1.0,
                           method=spec.method, tolerance=spec.tolerance, tolerance_type=spec.tolerance_type,
                           case_sensitive=spec.case_sensitive, accept_percent=spec.accept_percent)
        if _is_blank(got[i]):
            results.append(GradeResult("unanswered", 0.0, 1.0, "blank", "blank left empty"))
        else:
            results.append(_grade_text(sub, got[i], recognition_level))
    n_ok = sum(1 for r in results if r.status == "correct")
    reasons = [rr for r in results for rr in r.review_reasons]
    detail = "; ".join(f"blank {i + 1}: {'correct' if r.status == 'correct' else 'incorrect' if r.status != 'unanswered' else 'empty'}"
                       for i, r in enumerate(results))
    if n_ok == len(key):
        res = GradeResult("correct", P, P, "fill_blank", f"All {len(key)} blanks correct.")
    elif spec.partial_credit:
        pts = _r(P * n_ok / len(key))
        res = GradeResult("partial" if pts > 0 else "incorrect", pts, P, "fill_blank-partial", f"{n_ok}/{len(key)} blanks correct ({detail}).")
    else:
        res = GradeResult("incorrect", 0.0, P, "fill_blank", f"{n_ok}/{len(key)} blanks correct ({detail}).")
    res.review_reasons = reasons
    if reasons:
        res.confidence = min(r.confidence for r in results)
    return res


def _grade_matching(spec: QuestionSpec, response: Any) -> GradeResult:
    P = spec.points
    if isinstance(spec.correct, dict):
        resp = response if isinstance(response, dict) else {}
        pairs = list(spec.correct.items())
        right = sum(1 for k, v in pairs if str(resp.get(k, "")).strip().upper() == str(v).strip().upper())
        if right == len(pairs):
            return GradeResult("correct", P, P, "matching", f"All {right} pairs matched.")
        pts = _r(P * right / len(pairs)) if spec.partial_credit else 0.0
        return GradeResult("partial" if 0 < pts < P else "incorrect", pts, P, "matching", f"{right}/{len(pairs)} pairs matched.")
    got = str(response).strip().upper().strip(".)(")
    key = [str(spec.correct).strip().upper()] + [str(a).strip().upper() for a in spec.alternatives or []]
    if got in key:
        return GradeResult("correct", P, P, "matching", f"Matched {got}.")
    return GradeResult("incorrect", 0.0, P, "matching", f"Matched {got}; the answer is {key[0]}.")


# ------------------------------------------------------------------ entry point

def grade(spec: QuestionSpec, response: Any, recognition_level: str = "high", unanswered_zero: bool = True) -> GradeResult:
    P = float(spec.points)
    if spec.qtype == "subjective" or spec.method == "manual":
        return GradeResult("needs_review", None, P, "manual",
                           "This question is graded by the teacher." if not _is_blank(response) else "No response found; teacher to confirm.",
                           0.0, ["Teacher grading required."])
    if _is_blank(response):
        if unanswered_zero:
            return GradeResult("unanswered", 0.0, P, "blank", "No answer was given.")
        return GradeResult("needs_review", None, P, "blank", "No answer was given.", 0.0,
                           ["Unanswered — assignment settings say the teacher decides."])
    if spec.correct in (None, "", []) and spec.qtype not in ("subjective",):
        return GradeResult("needs_review", None, P, "none", "No correct answer in the key.", 0.0, ["Answer key missing for this question."])
    if spec.qtype == "multiple_choice":
        res = _grade_choice(spec, response)
    elif spec.qtype == "true_false":
        res = _grade_tf(spec, response)
    elif spec.qtype == "fill_blank":
        res = _grade_fill(spec, response, recognition_level)
    elif spec.qtype == "matching":
        res = _grade_matching(spec, response)
    else:
        res = _grade_text(spec, response, recognition_level)
    if spec.always_review:
        res.review_reasons.append("Teacher asked to review every response to this question.")
    return res


# ------------------------------------------------------------------ review policy

def review_decision(recognition_level: str, recognition_confidence: float, result: GradeResult,
                    review_medium: bool = False, handwritten: bool = False,
                    review_wrong_handwriting: bool = True) -> tuple[str, list[str]]:
    """Decide the review state for an answer.

    Returns (state, reasons) where state is:
      auto      – confident; no action needed
      flagged   – graded, but highlighted for a quick look (marked bubbles/boxes only)
      required  – must be confirmed by the teacher before finalising
    """
    reasons = list(result.review_reasons)
    state = "auto"
    if recognition_level in ("low", "unreadable"):
        state = "required"
        reasons.insert(0, "Low recognition confidence — the response may have been misread." if recognition_level == "low"
                       else "The response could not be read.")
    elif recognition_level == "blank" and recognition_confidence < 0.85:
        state = "required"
        reasons.insert(0, "Looks blank, but there are faint marks.")
    elif recognition_level == "medium":
        # Handwriting read with medium confidence is never accepted without the teacher (it is often a
        # plausible misreading, e.g. "Paric" for "Paris"); medium-confidence bubble marks are only highlighted.
        state = "required" if (review_medium or handwritten) else "flagged"
        reasons.insert(0, "Handwriting read with medium confidence — please check." if handwritten else "Medium recognition confidence.")
    if result.status == "needs_review":
        state = "required"
    elif handwritten and review_wrong_handwriting and result.status in ("incorrect", "partial") and state != "required":
        # A misreading rarely turns into exactly the right answer, but easily into a wrong one. So handwriting
        # that grades as wrong is confirmed by the teacher; handwriting matching the key is accepted.
        state = "required"
        reasons.insert(0, "Handwritten answer graded as incorrect — confirm it was read correctly.")
    elif result.review_reasons and state == "auto":
        state = "required" if result.confidence < 0.6 else "flagged"
    return state, reasons
