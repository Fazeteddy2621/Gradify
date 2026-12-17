"""Parse and compare numerical answers.

Supports integers, decimals, negatives, thousands separators, fractions,
mixed numbers ("1 1/2"), percentages, and simple arithmetic expressions with
+ - * / ^ and parentheses (evaluated safely via the AST, no eval()).
"""
from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional

from .normalize import normalize_text


@dataclass
class ParsedNumber:
    value: Fraction
    is_percent: bool
    form: str  # integer | decimal | fraction | mixed | percent | expression
    raw: str


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return Fraction(str(node.value))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        l, r = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if r.denominator != 1 or abs(r) > 12:
                raise ValueError("unsupported power")
            return Fraction(l) ** int(r)
        if isinstance(node.op, ast.Div) and r == 0:
            raise ZeroDivisionError
        return _OPS[type(node.op)](l, r)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


NUM = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?"


def parse_number(text) -> Optional[ParsedNumber]:
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return ParsedNumber(Fraction(str(text)), False, "decimal" if isinstance(text, float) else "integer", str(text))
    raw = str(text)
    s = normalize_text(raw, case_sensitive=False, strip_punctuation=False)
    s = s.replace("\u00d7", "*").replace("\u00f7", "/").replace(" x ", " * ")
    s = re.sub(r"^[a-z]\s*=\s*", "", s)  # "x = 5"
    s = s.strip().rstrip(".")
    if not s:
        return None
    pct = s.endswith("%")
    if pct:
        s = s[:-1].strip()
    # mixed number "1 1/2" or "-2 3/4"
    m = re.fullmatch(r"([-+]?\d+)\s+(\d+)\s*/\s*(\d+)", s)
    if m:
        whole, n, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if d == 0:
            return None
        v = Fraction(abs(whole)) + Fraction(n, d)
        return ParsedNumber(-v if whole < 0 or m.group(1).startswith("-") else v, pct, "mixed", raw)
    m = re.fullmatch(r"([-+]?\d+)\s*/\s*([-+]?\d+)", s)
    if m:
        d = int(m.group(2))
        if d == 0:
            return None
        return ParsedNumber(Fraction(int(m.group(1)), d), pct, "fraction", raw)
    if re.fullmatch(NUM, s) and re.search(r"\d", s):
        v = Fraction(s.replace(",", ""))
        return ParsedNumber(v, pct, "percent" if pct else ("decimal" if "." in s else "integer"), raw)
    # simple expression
    if re.fullmatch(r"[\d\s\.\+\-\*/\^\(\)]+", s) and re.search(r"\d", s):
        try:
            v = _eval(ast.parse(s.replace("^", "**"), mode="eval"))
            return ParsedNumber(v, pct, "expression", raw)
        except (ValueError, ZeroDivisionError, SyntaxError, OverflowError):
            return None
    return None


def numbers_equal(student: ParsedNumber, key: ParsedNumber, tolerance: float = 0.0, tolerance_type: str = "absolute",
                  accept_percent: bool = False) -> tuple[bool, str]:
    """Compare two parsed numbers. Returns (equal, explanation)."""
    candidates = [(student.value, "")]
    if accept_percent:
        if student.is_percent and not key.is_percent:
            candidates.append((student.value / 100, " (percentage converted)"))
        if key.is_percent and not student.is_percent:
            candidates.append((student.value * 100, " (decimal converted to percentage)"))
    elif student.is_percent != key.is_percent:
        # 25% vs 25: the number matches but the form differs; treat as equal
        # only when the bare values match, conversions need explicit opt-in
        pass
    for v, note in candidates:
        diff = abs(float(v) - float(key.value))
        if v == key.value:
            return True, "equal" + note
        if tolerance > 0:
            tol = tolerance if tolerance_type == "absolute" else tolerance * abs(float(key.value))
            if diff <= tol + 1e-12:
                return True, f"within tolerance ±{tol:g}" + note
    return False, "not equal"
