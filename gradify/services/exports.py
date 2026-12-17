"""CSV, Excel and PDF exports."""
from __future__ import annotations

import csv
import io
from datetime import datetime
from typing import Any, Optional

from ..models import Assignment, Submission
from . import analytics

TYPE_LABEL = {"multiple_choice": "Multiple choice", "true_false": "True/False", "short_answer": "Short answer",
              "numeric": "Numeric", "fill_blank": "Fill in the blank", "matching": "Matching", "subjective": "Written"}
STATUS_LABEL = {"correct": "Correct", "incorrect": "Incorrect", "partial": "Partial credit", "unanswered": "Unanswered",
                "needs_review": "Needs review"}


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, list):
        return ", ".join(_fmt(x) for x in v)
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_fmt(x)}" for k, x in v.items())
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _subs(a: Assignment, finalized_only: bool) -> list[Submission]:
    ok = ("finalized",) if finalized_only else ("finalized", "graded", "needs_review")
    return sorted([s for s in a.submissions if s.status in ok], key=lambda s: (s.student_name or "~").lower())


def grade_rows(a: Assignment, finalized_only: bool) -> tuple[list[str], list[list[Any]]]:
    qs = list(a.answer_key.questions) if a.answer_key else []
    header = ["Student", "Points", "Possible", "Percent", "Status"] + [f"Q{q.number}" for q in qs]
    rows = []
    for s in _subs(a, finalized_only):
        by_q = {x.question_id: x for x in s.answers}
        row = [s.student_name or "(unnamed)", s.points_earned, s.points_possible, s.percentage,
               "Final" if s.status == "finalized" else "Provisional"]
        for q in qs:
            ans = by_q.get(q.id)
            row.append(ans.points_awarded if ans and ans.points_awarded is not None else "")
        rows.append(row)
    return header, rows


def question_rows(a: Assignment, finalized_only: bool) -> tuple[list[str], list[list[Any]]]:
    st = analytics.compute(a, finalized_only)
    header = ["Question", "Type", "Points", "Correct answer", "Responses", "Correct", "Partial", "Incorrect", "Unanswered",
              "Needs review", "Accuracy %", "Common wrong answers"]
    rows = [[q["number"], TYPE_LABEL.get(q["qtype"], q["qtype"]), q["points"], _fmt(q["correct_answer"]), q["responses"],
             q["correct"], q["partial"], q["incorrect"], q["unanswered"], q["needs_review"], q["accuracy"],
             "; ".join(f'{w["answer"]} ({w["count"]})' for w in q["common_wrong_answers"])] for q in st["questions"]]
    return header, rows


def to_csv(header: list[str], rows: list[list[Any]]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    for r in rows:
        # neutralise spreadsheet formula injection from student-provided text
        w.writerow([("'" + c) if isinstance(c, str) and c[:1] in ("=", "+", "-", "@") and not _is_number(c) else c for c in r])
    return buf.getvalue().encode("utf-8-sig")


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def to_xlsx(a: Assignment, finalized_only: bool) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    st = analytics.compute(a, finalized_only)
    ws = wb.active
    ws.title = "Summary"
    head = Font(bold=True)
    ws.append(["Assignment", a.title])
    ws.append(["Class", a.class_name or ""])
    ws.append(["Exported", datetime.now().strftime("%Y-%m-%d %H:%M")])
    ws.append(["Grades included", "Finalized only" if finalized_only else "Finalized and provisional"])
    ws.append([])
    s = st["summary"]
    for k, label in (("submissions", "Submissions"), ("average", "Class average %"), ("median", "Median %"),
                     ("highest", "Highest %"), ("lowest", "Lowest %"), ("points_possible", "Points possible")):
        ws.append([label, s.get(k)])
    for row in ws.iter_rows(min_col=1, max_col=1):
        for c in row:
            c.font = head
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 40
    fill = PatternFill("solid", fgColor="E8EEF9")
    for title, (header, rows) in (("Grades", grade_rows(a, finalized_only)), ("Questions", question_rows(a, finalized_only))):
        sh = wb.create_sheet(title)
        sh.append(header)
        for c in sh[1]:
            c.font = head
            c.fill = fill
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for r in rows:
            sh.append([("'" + c) if isinstance(c, str) and c[:1] in ("=", "+", "-", "@") and not _is_number(c) else c for c in r])
        sh.freeze_panes = "B2"
        for i, h in enumerate(header, 1):
            sh.column_dimensions[sh.cell(1, i).column_letter].width = max(10, min(40, len(str(h)) + 4))
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


# ------------------------------------------------------------------ PDF

def _pdf_doc(buf: io.BytesIO, title: str):
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate

    return SimpleDocTemplate(buf, pagesize=letter, leftMargin=0.7 * inch, rightMargin=0.7 * inch, topMargin=0.7 * inch,
                             bottomMargin=0.7 * inch, title=title, author="Gradify")


def _styles():
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet

    ss = getSampleStyleSheet()
    return {
        "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontSize=18, spaceAfter=4, textColor=colors.HexColor("#1f2a44")),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1f2a44")),
        "p": ParagraphStyle("p", parent=ss["BodyText"], fontSize=9.5, leading=12),
        "small": ParagraphStyle("small", parent=ss["BodyText"], fontSize=8, leading=10, textColor=colors.HexColor("#5b6577")),
        "cell": ParagraphStyle("cell", parent=ss["BodyText"], fontSize=8.5, leading=10.5),
    }


def _table(data, widths, zebra=True):
    from reportlab.lib import colors
    from reportlab.platypus import Table, TableStyle

    t = Table(data, colWidths=widths, repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef9")), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
             ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c9d1de")), ("TOPPADDING", (0, 0), (-1, -1), 3),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for i in range(2, len(data), 2):
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7f9fc")))
    t.setStyle(TableStyle(style))
    return t


def _esc(s: Any) -> str:
    from xml.sax.saxutils import escape

    return escape(_fmt(s))


def class_report_pdf(a: Assignment, finalized_only: bool) -> bytes:
    from reportlab.platypus import Paragraph, Spacer

    S = _styles()
    st = analytics.compute(a, finalized_only)
    s = st["summary"]
    buf = io.BytesIO()
    doc = _pdf_doc(buf, f"{a.title} — class report")
    el = [Paragraph(_esc(a.title), S["h1"]),
          Paragraph(_esc(f"{a.class_name or ''}  ·  Class report  ·  {datetime.now():%B %d, %Y}"), S["small"]),
          Paragraph("Finalized grades only." if finalized_only else
                    f"Includes {s['provisional']} provisional (not yet finalized) grade(s).", S["small"]), Spacer(1, 8)]
    el.append(_table([["Submissions", "Average", "Median", "Highest", "Lowest", "Points possible"],
                      [s["submissions"], _pct(s["average"]), _pct(s["median"]), _pct(s["highest"]), _pct(s["lowest"]),
                       _fmt(s["points_possible"])]], [75, 75, 75, 75, 75, 95], zebra=False))
    el.append(Paragraph("Grades", S["h2"]))
    data = [["Student", "Points", "Percent", "Status"]]
    for r in st["students"]:
        data.append([Paragraph(_esc(r["student_name"]), S["cell"]), f'{_fmt(r["points_earned"])} / {_fmt(r["points_possible"])}',
                     _pct(r["percentage"]), "Final" if r["status"] == "finalized" else "Provisional"])
    el.append(_table(data, [230, 90, 70, 90]))
    el.append(Paragraph("Question analysis", S["h2"]))
    data = [["Q", "Type", "Accuracy", "Correct", "Incorrect", "Blank", "Common wrong answers"]]
    for q in st["questions"]:
        data.append([q["number"], TYPE_LABEL.get(q["qtype"], q["qtype"]), _pct(q["accuracy"]), q["correct"],
                     q["incorrect"] + q["partial"], q["unanswered"],
                     Paragraph(_esc("; ".join(f'{w["answer"]} ({w["count"]})' for w in q["common_wrong_answers"])), S["cell"])])
    el.append(_table(data, [28, 80, 55, 45, 50, 38, 184]))
    if st["needs_instruction"]:
        el.append(Paragraph("Questions most students missed", S["h2"]))
        el.append(Paragraph(_esc("These questions had under 50% accuracy and may be worth revisiting: " +
                                 ", ".join(f'Q{q["number"]} ({_pct(q["accuracy"])})' for q in st["needs_instruction"])), S["p"]))
    doc.build(el)
    return buf.getvalue()


def _pct(v: Optional[float]) -> str:
    return "—" if v is None else f"{v:.1f}%"


def student_report_pdf(s: Submission, feedback: bool = False) -> bytes:
    """Individual report. `feedback=True` produces the student-facing version:
    no recognition data, correct answers only if the teacher allows it."""
    from reportlab.platypus import Paragraph, Spacer

    from .pipeline import assignment_settings

    a = s.assignment
    settings = assignment_settings(a)
    show_correct = settings.get("show_correct_answers", True) or not feedback
    S = _styles()
    buf = io.BytesIO()
    doc = _pdf_doc(buf, f"{a.title} — {s.student_name or 'student'}")
    el = [Paragraph(_esc(a.title), S["h1"]),
          Paragraph(_esc(f"{s.student_name or '(unnamed student)'}  ·  {a.class_name or ''}"), S["p"])]
    if s.status != "finalized":
        el.append(Paragraph("PROVISIONAL — this grade has not been finalized by the teacher.", S["small"]))
    el += [Spacer(1, 6), _table([["Score", "Percent"], [f"{_fmt(s.points_earned)} / {_fmt(s.points_possible)}", _pct(s.percentage)]],
                                [120, 80], zebra=False)]
    if s.teacher_comment:
        el += [Paragraph("Teacher comment", S["h2"]), Paragraph(_esc(s.teacher_comment), S["p"])]
    qs = {q.id: q for q in (a.answer_key.questions if a.answer_key else [])}
    answers = sorted(s.answers, key=lambda x: qs[x.question_id].order if x.question_id in qs else 0)
    header = ["Q", "Your answer" if feedback else "Response", "Result", "Points"]
    if show_correct:
        header.insert(2, "Correct answer")
    data = [header]
    for ans in answers:
        q = qs.get(ans.question_id)
        row = [q.number if q else "?", Paragraph(_esc(ans.extracted_display or "—"), S["cell"]),
               STATUS_LABEL.get(ans.status, ans.status), f"{_fmt(ans.points_awarded)} / {_fmt(ans.max_points)}"]
        if show_correct:
            corr = _fmt(q.correct_answer) if q else ""
            if q and q.alternatives:
                corr += " (also: " + _fmt(q.alternatives) + ")"
            row.insert(2, Paragraph(_esc(corr), S["cell"]))
        data.append(row)
        if ans.teacher_comment:
            data.append(["", Paragraph("<i>" + _esc(ans.teacher_comment) + "</i>", S["cell"]), "", "", ""][:len(header)])
    widths = [28, 170, 150, 80, 60] if show_correct else [28, 260, 100, 80]
    el += [Paragraph("Answers", S["h2"]), _table(data, widths)]
    missed = [qs[x.question_id].number for x in answers if x.status in ("incorrect", "partial", "unanswered") and x.question_id in qs]
    if feedback and missed:
        el += [Paragraph("Areas for improvement", S["h2"]),
               Paragraph(_esc("Review question(s) " + ", ".join(missed) + "."), S["p"])]
    if not feedback:
        el.append(Spacer(1, 8))
        el.append(Paragraph("Teacher copy. Generated by Gradify.", S["small"]))
    doc.build(el)
    return buf.getvalue()
