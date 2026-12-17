from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import storage
from ..db import get_db
from ..grading.engine import grade
from ..models import Answer, Assignment, Page, Submission, User, utcnow
from ..security import current_user
from ..services import jobs, pipeline
from . import serialize as ser
from .deps import not_found, own_answer, own_assignment, own_submission

router = APIRouter(prefix="/api", tags=["submissions"])
MAX_FILES = 200


@router.post("/assignments/{assignment_id}/submissions/upload")
async def upload_submissions(files: list[UploadFile] = File(...), a: Assignment = Depends(own_assignment),
                             db: Session = Depends(get_db), user: User = Depends(current_user)):
    if not a.answer_key or not a.answer_key.confirmed:
        raise HTTPException(409, "Confirm the answer key before uploading student work.")
    if len(files) > MAX_FILES:
        raise HTTPException(422, f"Upload at most {MAX_FILES} files at a time.")
    accepted, rejected = [], []
    for f in files:
        data = await f.read(storage.settings.max_upload_mb * 1024 * 1024 + 1)
        name = f.filename or "upload"
        try:
            doc = pipeline.create_document(db, user.id, a, "submission", name, data)
        except (storage.UploadRejected, pipeline.DuplicateUpload) as e:
            rejected.append({"filename": name, "reason": str(e)})
            continue
        job = jobs.enqueue(db, user.id, "process_submissions", {"document_id": doc.id}, a.id)
        accepted.append({"document": ser.document(doc), "job": ser.job(job)})
    a.status = "grading"
    pipeline.audit(db, user.id, "submissions.upload", a.id, after={"accepted": len(accepted), "rejected": len(rejected)})
    db.commit()
    return {"accepted": accepted, "rejected": rejected}


@router.get("/assignments/{assignment_id}/submissions")
def list_submissions(a: Assignment = Depends(own_assignment)):
    return [ser.submission(s) for s in a.submissions]


@router.get("/submissions/{submission_id}")
def get_submission(s: Submission = Depends(own_submission)):
    return ser.submission(s, full=True)


class SubmissionPatch(BaseModel):
    student_name: Optional[str] = Field(default=None, max_length=200)
    teacher_comment: Optional[str] = Field(default=None, max_length=5000)


@router.patch("/submissions/{submission_id}")
def update_submission(body: SubmissionPatch, s: Submission = Depends(own_submission), db: Session = Depends(get_db),
                      user: User = Depends(current_user)):
    before = {"student_name": s.student_name, "teacher_comment": s.teacher_comment}
    if body.student_name is not None:
        name = body.student_name.strip()
        s.student_name = name or None
        s.name_source = "teacher" if name else None
        if name:
            s.student_id = pipeline.get_or_create_student(db, user.id, name, s.assignment.class_name).id
    if body.teacher_comment is not None:
        s.teacher_comment = body.teacher_comment
    pipeline.audit(db, user.id, "submission.update", s.assignment_id, s.id, before=before,
                   after={"student_name": s.student_name, "teacher_comment": s.teacher_comment})
    db.commit()
    return ser.submission(s, full=True)


@router.delete("/submissions/{submission_id}")
def delete_submission(s: Submission = Depends(own_submission), db: Session = Depends(get_db), user: User = Depends(current_user)):
    pipeline.delete_submission_files(s)
    pipeline.audit(db, user.id, "submission.delete", s.assignment_id, s.id, before={"student_name": s.student_name})
    db.delete(s)
    db.commit()
    return {"ok": True}


@router.post("/submissions/{submission_id}/reprocess")
def reprocess(s: Submission = Depends(own_submission), db: Session = Depends(get_db), user: User = Depends(current_user)):
    if s.status == "finalized":
        raise HTTPException(409, "Unlock the finalized grade before reprocessing.")
    a = s.assignment
    if not a.answer_key or not a.answer_key.confirmed:
        raise HTTPException(409, "Confirm the answer key first.")
    pipeline.audit(db, user.id, "submission.reprocess", a.id, s.id)
    s.error = None
    pipeline.grade_submission(db, s, a.answer_key, a)
    return ser.submission(s, full=True)


@router.get("/submissions/{submission_id}/pages/{index}")
def submission_page(index: int, s: Submission = Depends(own_submission), db: Session = Depends(get_db)):
    ids = s.page_ids or []
    if index < 0 or index >= len(ids):
        raise not_found("Page")
    p = db.get(Page, ids[index])
    if not p:
        raise not_found("Page")
    return FileResponse(storage.abs_path(p.image_path), media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@router.get("/answers/{answer_id}/crop")
def answer_crop(ans: Answer = Depends(own_answer)):
    if not ans.crop_path:
        raise not_found("Image")
    return FileResponse(storage.abs_path(ans.crop_path), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


class AnswerPatch(BaseModel):
    action: str = Field(pattern="^(confirm|override|edit_response|unreadable|reset)$")
    extracted: Any = None
    points_awarded: Optional[float] = Field(default=None, ge=0)
    status: Optional[str] = Field(default=None, pattern="^(correct|incorrect|partial|unanswered)$")
    teacher_comment: Optional[str] = Field(default=None, max_length=2000)


def _snapshot(a: Answer) -> dict[str, Any]:
    return {"extracted": a.extracted, "points_awarded": a.points_awarded, "status": a.status, "review_state": a.review_state,
            "teacher_comment": a.teacher_comment}


@router.patch("/answers/{answer_id}")
def update_answer(body: AnswerPatch, ans: Answer = Depends(own_answer), db: Session = Depends(get_db),
                  user: User = Depends(current_user)):
    """Teacher review actions. Every change is written to the audit log."""
    sub = ans.submission
    if sub.status == "finalized":
        raise HTTPException(409, "This grade is finalized. Unlock it to make changes.")
    q = ans.question
    before = _snapshot(ans)
    settings = pipeline.assignment_settings(sub.assignment)
    if body.teacher_comment is not None:
        ans.teacher_comment = body.teacher_comment or None
    if body.action == "confirm":
        if ans.points_awarded is None:
            raise HTTPException(422, "Assign points before confirming (no automatic grade exists for this answer).")
        ans.review_state = "confirmed"
    elif body.action == "edit_response":
        # teacher typed what the student actually wrote; regrade with it
        val = body.extracted
        if isinstance(val, str):
            val = val.strip()
        ans.extracted = val if val not in ("", [], None) else None
        ans.extracted_display = ", ".join(map(str, val)) if isinstance(val, list) else (val or "")
        ans.confidence_level, ans.recognition_confidence, ans.extraction_method = "high", 1.0, "teacher"
        res = grade(pipeline._spec(q), ans.extracted, "high", settings["unanswered_zero"])
        ans.status, ans.points_awarded, ans.max_points = res.status, res.points, res.max_points
        ans.grading_method, ans.grading_reason, ans.grading_confidence = res.method, res.reason, res.confidence
        ans.review_state = "required" if res.status == "needs_review" else "confirmed"
        ans.review_reasons = res.review_reasons
    elif body.action == "override":
        if body.points_awarded is None:
            raise HTTPException(422, "Enter the points to award.")
        if body.points_awarded > ans.max_points + 1e-9:
            raise HTTPException(422, f"Points cannot exceed {ans.max_points}.")
        ans.points_awarded = round(body.points_awarded, 2)
        if body.status:
            ans.status = body.status
        else:
            ans.status = "correct" if ans.points_awarded >= ans.max_points else ("partial" if ans.points_awarded > 0 else "incorrect")
        ans.review_state = "overridden"
        ans.grading_method = "teacher"
        ans.grading_reason = "Grade set by the teacher."
    elif body.action == "unreadable":
        ans.extracted, ans.extracted_display = None, ""
        ans.confidence_level = "unreadable"
        ans.points_awarded = body.points_awarded if body.points_awarded is not None else 0.0
        ans.status = "unanswered" if ans.points_awarded == 0 else "partial"
        ans.review_state = "overridden"
        ans.grading_method = "teacher"
        ans.grading_reason = "Marked unreadable by the teacher."
    elif body.action == "reset":
        res = grade(pipeline._spec(q), ans.extracted, ans.confidence_level if ans.confidence_level != "blank" else "high",
                    settings["unanswered_zero"])
        from ..grading.engine import review_decision
        state, reasons = review_decision(ans.confidence_level, ans.recognition_confidence or 0, res, settings["review_medium"],
                                         handwritten=ans.extraction_method not in ("choice", "teacher"),
                                         review_wrong_handwriting=settings["review_wrong_handwriting"])
        ans.status, ans.points_awarded, ans.max_points = res.status, res.points, res.max_points
        ans.grading_method, ans.grading_reason = res.method, res.reason
        ans.review_state, ans.review_reasons = state, reasons
    ans.updated_at = utcnow()
    pipeline.audit(db, user.id, f"answer.{body.action}", sub.assignment_id, sub.id, ans.id, before=before, after=_snapshot(ans))
    db.flush()
    db.refresh(sub)
    pipeline.recompute_totals(sub)
    db.commit()
    return {"answer": ser.answer(ans), "submission": ser.submission(sub)}


def finalize_blockers(s: Submission) -> list[str]:
    out = []
    if s.status in ("failed", "processing", "queued"):
        out.append("The submission has not been processed successfully.")
    pending = [a for a in s.answers if a.review_state == "required" or a.points_awarded is None]
    qnum = {q.id: q.number for q in (s.assignment.answer_key.questions if s.assignment.answer_key else [])}
    if pending:
        out.append("Resolve review items for question(s): " + ", ".join(sorted({qnum.get(a.question_id, "?") for a in pending},
                                                                              key=lambda x: pipeline._num_sort(x))))
    if not s.student_name:
        out.append("Assign a student name.")
    if not s.assignment.answer_key or not s.assignment.answer_key.confirmed:
        out.append("The answer key is not confirmed.")
    return out


@router.post("/submissions/{submission_id}/finalize")
def finalize(s: Submission = Depends(own_submission), db: Session = Depends(get_db), user: User = Depends(current_user)):
    if s.status == "finalized":
        return ser.submission(s, full=True)
    blockers = finalize_blockers(s)
    if blockers:
        raise HTTPException(409, {"message": "This grade cannot be finalized yet.", "problems": blockers})
    pipeline.recompute_totals(s)
    s.status = "finalized"
    s.finalized_at = utcnow()
    pipeline.audit(db, user.id, "submission.finalize", s.assignment_id, s.id, after={"points": s.points_earned, "of": s.points_possible})
    db.commit()
    return ser.submission(s, full=True)


@router.post("/submissions/{submission_id}/unfinalize")
def unfinalize(s: Submission = Depends(own_submission), db: Session = Depends(get_db), user: User = Depends(current_user)):
    if s.status != "finalized":
        return ser.submission(s, full=True)
    s.status = "graded"
    s.finalized_at = None
    pipeline.recompute_totals(s)
    pipeline.audit(db, user.id, "submission.unfinalize", s.assignment_id, s.id)
    db.commit()
    return ser.submission(s, full=True)


@router.post("/assignments/{assignment_id}/finalize")
def finalize_all(a: Assignment = Depends(own_assignment), db: Session = Depends(get_db), user: User = Depends(current_user)):
    done, blocked = [], []
    for s in a.submissions:
        if s.status == "finalized":
            continue
        b = finalize_blockers(s)
        if b:
            blocked.append({"id": s.id, "student_name": s.student_name, "problems": b})
            continue
        pipeline.recompute_totals(s)
        s.status, s.finalized_at = "finalized", utcnow()
        done.append(s.id)
        pipeline.audit(db, user.id, "submission.finalize", a.id, s.id, after={"points": s.points_earned, "of": s.points_possible})
    if a.submissions and all(s.status == "finalized" for s in a.submissions):
        a.status = "finalized"
    db.commit()
    return {"finalized": done, "blocked": blocked}


class ReleaseIn(BaseModel):
    released: bool


@router.post("/assignments/{assignment_id}/feedback/release")
def release_feedback(body: ReleaseIn, a: Assignment = Depends(own_assignment), db: Session = Depends(get_db),
                     user: User = Depends(current_user)):
    if body.released:
        if not pipeline.assignment_settings(a).get("feedback_enabled"):
            raise HTTPException(409, "Turn on student feedback in the assignment settings first.")
        if not any(s.status == "finalized" for s in a.submissions):
            raise HTTPException(409, "Finalize at least one grade before releasing feedback.")
    a.feedback_released = body.released
    pipeline.audit(db, user.id, "feedback.release" if body.released else "feedback.withdraw", a.id)
    db.commit()
    return ser.assignment(a)


@router.get("/assignments/{assignment_id}/audit")
def audit_log(a: Assignment = Depends(own_assignment), db: Session = Depends(get_db)):
    from ..models import AuditLog

    rows = db.scalars(select(AuditLog).where(AuditLog.assignment_id == a.id).order_by(AuditLog.id.desc()).limit(500)).all()
    return [{"id": r.id, "action": r.action, "submission_id": r.submission_id, "answer_id": r.answer_id, "before": r.before,
             "after": r.after, "created_at": ser.iso(r.created_at)} for r in rows]


@router.get("/jobs/{job_id}")
def get_job(job_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    from ..models import Job

    j = db.get(Job, job_id)
    if not j or j.owner_id != user.id:
        raise not_found("Job")
    return ser.job(j)
