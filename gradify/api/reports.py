from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response

from ..models import Assignment, Submission
from ..services import analytics, exports
from ..services.pipeline import assignment_settings
from .deps import own_assignment, own_submission

router = APIRouter(prefix="/api", tags=["reports"])


def _fname(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")[:80] or "gradify"


def _download(data: bytes, filename: str, media: str) -> Response:
    return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"',
                                                     "Cache-Control": "no-store"})


@router.get("/assignments/{assignment_id}/analytics")
def get_analytics(finalized_only: bool = False, a: Assignment = Depends(own_assignment)):
    return analytics.compute(a, finalized_only)


@router.get("/assignments/{assignment_id}/export/{kind}")
def export(kind: str, finalized_only: bool = False, a: Assignment = Depends(own_assignment)):
    base = _fname(a.title)
    if kind == "grades.csv":
        return _download(exports.to_csv(*exports.grade_rows(a, finalized_only)), f"{base}_grades.csv", "text/csv")
    if kind == "questions.csv":
        return _download(exports.to_csv(*exports.question_rows(a, finalized_only)), f"{base}_questions.csv", "text/csv")
    if kind == "gradebook.xlsx":
        return _download(exports.to_xlsx(a, finalized_only), f"{base}_gradebook.xlsx",
                         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if kind == "class-report.pdf":
        return _download(exports.class_report_pdf(a, finalized_only), f"{base}_class_report.pdf", "application/pdf")
    raise HTTPException(404, "Unknown export.")


@router.get("/submissions/{submission_id}/report.pdf")
def student_report(s: Submission = Depends(own_submission)):
    return _download(exports.student_report_pdf(s, feedback=False),
                     f"{_fname(s.assignment.title)}_{_fname(s.student_name or 'student')}.pdf", "application/pdf")


@router.get("/submissions/{submission_id}/feedback.pdf")
def student_feedback(s: Submission = Depends(own_submission)):
    a = s.assignment
    if not assignment_settings(a).get("feedback_enabled"):
        raise HTTPException(409, "Student feedback is turned off for this assignment.")
    if s.status != "finalized":
        raise HTTPException(409, "Feedback is only available for finalized grades.")
    return _download(exports.student_report_pdf(s, feedback=True),
                     f"{_fname(a.title)}_{_fname(s.student_name or 'student')}_feedback.pdf", "application/pdf")
