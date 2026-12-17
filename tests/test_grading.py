from fractions import Fraction

import pytest

from gradify.grading.engine import QuestionSpec, grade, review_decision
from gradify.grading.normalize import normalize_text, normalize_tf
from gradify.grading.numeric import numbers_equal, parse_number


# ---------------------------------------------------------------- normalisation
def test_normalize_case_space_punct():
    assert normalize_text("  Paris. ") == "paris"
    assert normalize_text("New   York") == "new york"
    assert normalize_text("X-Ray") == "x-ray"
    assert normalize_text("“Hello”") == "hello"


def test_normalize_keeps_math_symbols():
    assert normalize_text("3.5") == "3.5"
    assert normalize_text("x + y = 5") == "x + y = 5"
    assert normalize_text("-4") == "-4"
    assert normalize_text("a^2") == "a^2"


def test_normalize_case_sensitive():
    assert normalize_text("NaCl", case_sensitive=True) == "NaCl"


@pytest.mark.parametrize("s,exp", [("T", "T"), ("true", "T"), ("TRUE", "T"), ("F", "F"), ("False", "F"), ("maybe", None), (None, None)])
def test_tf(s, exp):
    assert normalize_tf(s) == exp


# ---------------------------------------------------------------- numbers
@pytest.mark.parametrize("s,val,form", [
    ("15", Fraction(15), "integer"), ("-4", Fraction(-4), "integer"), ("4.75", Fraction("4.75"), "decimal"),
    ("3/4", Fraction(3, 4), "fraction"), ("1 1/2", Fraction(3, 2), "mixed"), ("-2 1/4", Fraction(-9, 4), "mixed"),
    ("1,000", Fraction(1000), "integer"), (".5", Fraction(1, 2), "decimal"), ("x = 5", Fraction(5), "integer"),
    ("2+3*4", Fraction(14), "expression"), ("2^3", Fraction(8), "expression"), ("−3", Fraction(-3), "integer"),
])
def test_parse_number(s, val, form):
    p = parse_number(s)
    assert p is not None and p.value == val and p.form == form


def test_parse_percent_and_bad():
    p = parse_number("25%")
    assert p.is_percent and p.value == 25
    assert parse_number("abc") is None
    assert parse_number("1/0") is None
    assert parse_number("__import__('os')") is None


def test_numbers_equal_variants():
    assert numbers_equal(parse_number("0.75"), parse_number("3/4"))[0]
    assert numbers_equal(parse_number("6/8"), parse_number("3/4"))[0]
    assert not numbers_equal(parse_number("0.7"), parse_number("3/4"))[0]
    assert numbers_equal(parse_number("3.14"), parse_number("3.14159"), 0.01)[0]
    assert numbers_equal(parse_number("101"), parse_number("100"), 0.02, "relative")[0]
    assert not numbers_equal(parse_number("103"), parse_number("100"), 0.02, "relative")[0]
    assert numbers_equal(parse_number("25%"), parse_number("0.25"), accept_percent=True)[0]
    assert not numbers_equal(parse_number("25%"), parse_number("0.25"))[0]


# ---------------------------------------------------------------- grading
def q(**kw):
    base = dict(number="1", qtype="short_answer", correct="Paris", points=2)
    base.update(kw)
    return QuestionSpec(**base)


def test_mc_correct_incorrect_multiple():
    s = q(qtype="multiple_choice", correct="B", options=["A", "B", "C", "D"])
    assert grade(s, "B").status == "correct" and grade(s, "B").points == 2
    r = grade(s, "C")
    assert r.status == "incorrect" and r.points == 0
    r = grade(s, ["B", "C"])
    assert r.status == "incorrect" and r.review_reasons


def test_mc_multiselect_partial():
    s = q(qtype="multiple_choice", correct=["A", "C"], partial_credit=True, points=4)
    assert grade(s, ["A", "C"]).points == 4
    assert grade(s, ["A"]).points == 2 and grade(s, ["A"]).status == "partial"
    assert grade(s, ["A", "B"]).points == 0
    s.partial_credit = False
    assert grade(s, ["A"]).points == 0


def test_tf():
    s = q(qtype="true_false", correct="T")
    assert grade(s, "True").status == "correct"
    assert grade(s, "F").status == "incorrect"
    assert grade(s, "zebra").status == "needs_review"


def test_short_answer_normalized_and_alternatives():
    s = q(alternatives=["paris, france"])
    assert grade(s, "PARIS").status == "correct"
    assert grade(s, " paris. ").status == "correct"
    assert grade(s, "Paris, France").status == "correct"
    assert grade(s, "London").status == "incorrect"


def test_short_answer_exact():
    s = q(method="exact")
    assert grade(s, "Paris").status == "correct"
    assert grade(s, "paris").status == "incorrect"


def test_similar_text_never_gets_credit():
    s = q(correct="Shakespeare")
    r = grade(s, "Shakespear")
    assert r.status == "incorrect" and r.points == 0
    assert r.review_reasons  # flagged as a possible misread


def test_numeric():
    s = q(qtype="numeric", correct="3/4", points=1)
    assert grade(s, "0.75").status == "correct"
    assert grade(s, "6/8").status == "correct"
    assert grade(s, "0.7").status == "incorrect"
    r = grade(s, "seven")
    assert r.status == "incorrect" and r.review_reasons


def test_numeric_tolerance():
    s = q(qtype="numeric", correct="9.81", tolerance=0.05)
    assert grade(s, "9.8").status == "correct"
    assert grade(s, "9.7").status == "incorrect"


def test_fill_blank_partial():
    s = q(qtype="fill_blank", correct=["sun", "west"], partial_credit=True, points=2)
    assert grade(s, ["Sun", "west"]).points == 2
    r = grade(s, ["sun", "east"])
    assert r.status == "partial" and r.points == 1
    s.partial_credit = False
    assert grade(s, ["sun", "east"]).points == 0
    assert grade(s, ["sun", None]).status == "incorrect"


def test_fill_blank_alternatives_per_blank():
    s = q(qtype="fill_blank", correct=["sun", "west"], alternatives=[["star", "w"]], points=2)
    assert grade(s, ["star", "w"]).status == "correct"


def test_matching_single_and_dict():
    s = q(qtype="matching", correct="C")
    assert grade(s, "c").status == "correct"
    assert grade(s, "A").status == "incorrect"
    s = q(qtype="matching", correct={"1": "C", "2": "A"}, partial_credit=True, points=2)
    assert grade(s, {"1": "C", "2": "B"}).points == 1


def test_unanswered_setting():
    s = q()
    assert grade(s, None).status == "unanswered" and grade(s, "").points == 0
    assert grade(s, None, unanswered_zero=False).status == "needs_review"


def test_subjective_always_manual():
    s = q(qtype="subjective", correct=None)
    r = grade(s, "A long essay about the water cycle")
    assert r.status == "needs_review" and r.points is None


def test_missing_key():
    assert grade(q(correct=None), "x").status == "needs_review"


def test_review_policy():
    ok = grade(q(), "Paris")
    assert review_decision("high", 0.95, ok)[0] == "auto"
    assert review_decision("medium", 0.7, ok)[0] == "flagged"
    assert review_decision("medium", 0.7, ok, review_medium=True)[0] == "required"
    assert review_decision("low", 0.3, ok)[0] == "required"
    assert review_decision("unreadable", 0.0, ok)[0] == "required"
    # high OCR confidence but a grading doubt still goes to review
    near = grade(q(correct="Shakespeare"), "Shakespear")
    assert review_decision("high", 0.95, near)[0] == "required"


def test_medium_confidence_handwriting_requires_review():
    from gradify.grading.engine import QuestionSpec, grade, review_decision

    spec = QuestionSpec(number="1", qtype="short_answer", correct="Paris")
    res = grade(spec, "Paric", "medium")
    assert review_decision("medium", 0.76, res, handwritten=True)[0] == "required"
    mc = grade(QuestionSpec(number="2", qtype="multiple_choice", correct="B", options=["A", "B"]), "B", "medium")
    assert review_decision("medium", 0.8, mc, handwritten=False)[0] == "flagged"


def test_blurry_page_distrusts_blank_and_handwriting():
    from gradify.processing.extract import Extraction, apply_page_trust

    blurry = {"level": "warning", "issues": [{"code": "blurry", "severity": "warning"}]}
    blank = apply_page_trust(Extraction(None, "", 0.95, "blank", "text"), "homography", blurry)
    assert blank.level == "low"
    text = apply_page_trust(Extraction("81", "81", 0.97, "high", "text"), "homography", blurry)
    assert text.level == "low"
    mark = apply_page_trust(Extraction("B", "B", 0.99, "high", "choice"), "homography", blurry)
    assert mark.level == "medium"
    clean = apply_page_trust(Extraction(None, "", 0.95, "blank", "text"), "homography", {"level": "good", "issues": []})
    assert clean.level == "blank"


def test_wrong_handwriting_needs_confirmation_but_matching_key_is_accepted():
    from gradify.grading.engine import QuestionSpec, grade, review_decision

    spec = QuestionSpec(number="1", qtype="numeric", correct="15")
    wrong = grade(spec, "75", "high")
    right = grade(spec, "15", "high")
    assert review_decision("high", 0.98, wrong, handwritten=True)[0] == "required"
    assert review_decision("high", 0.98, right, handwritten=True)[0] == "auto"
    assert review_decision("high", 0.98, wrong, handwritten=True, review_wrong_handwriting=False)[0] == "auto"
    assert review_decision("high", 0.98, wrong, handwritten=False)[0] == "auto"  # a filled bubble
