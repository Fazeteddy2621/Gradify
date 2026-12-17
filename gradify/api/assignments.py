from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete as sql_delete
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import storage
from ..db import get_db
from ..grading.engine import GRADING_METHODS, QUESTION_TYPES
from ..models import AnswerKey, Assignment, Document, Job, Layout, Question, User, utcnow
from ..security import current_user
from ..services import jobs, pipeline
from . import serialize as ser
from .deps import not_found, own_assignment

router = APIRouter(prefix="/api", tags=["assignments"])

SETTING_KEYS = set(pipeline.DEFAULT_SETTINGS)


class AssignmentIn(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    class_name: Optional[str] = Field(default=None, max_length=200)
    description: Optional[str] = Field(default=None, max_length=5000)
    settings: dict[str, Any] = Field(default_factory=dict)
    retention_days: Optional[int] = Field(default=None, ge=0, le=3650)


class AssignmentPatch(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=300)
    class_name: Optional[str] = Field(default=None, max_length=200)
    description: Optional[str] = Field(default=None, max_length=5000)
    settings: Optional[dict[str, Any]] = None
    retention_days: Optional[int] = Field(default=None, ge=0, le=3650)


def _clean_settings(s: dict[str, Any]) -> dict[str, Any]:
    return {k: bool(v) for k, v in s.items() if k in SETTING_KEYS}


@router.get("/meta")
def meta():
    from ..processing.ocr import get_recognizers

    return {"question_types": QUESTION_TYPES, "grading_methods": GRADING_METHODS,
            "default_settings": pipeline.DEFAULT_SETTINGS,
            "recognizers": [r.name for r in get_recognizers()],
            "limits": {"max_upload_mb": storage.settings.max_upload_mb, "max_pages": storage.settings.max_pages_per_file}}


@router.get("/assignments")
def list_assignments(db: Session = Depends(get_db), user: User = Depends(current_user)):
    rows = db.scalars(select(Assignment).where(Assignment.owner_id == user.id).order_by(Assignment.updated_at.desc())).all()
    return [ser.assignment(a) for a in rows]


@router.post("/assignments")
def create_assignment(body: AssignmentIn, db: Session = Depends(get_db), user: User = Depends(current_user)):
    a = Assignment(owner_id=user.id, title=body.title.strip(), class_name=(body.class_name or "").strip() or None,
                   description=body.description, settings=_clean_settings(body.settings),
                   retention_days=body.retention_days if body.retention_days is not None else storage.settings.default_retention_days)
    db.add(a)
    db.commit()
    pipeline.audit(db, user.id, "assignment.create", a.id)
    db.commit()
    return ser.assignment(a, full=True)


@router.get("/assignments/{assignment_id}")
def get_assignment(a: Assignment = Depends(own_assignment)):
    return ser.assignment(a, full=True)


@router.patch("/assignments/{assignment_id}")
def update_assignment(body: AssignmentPatch, a: Assignment = Depends(own_assignment), db: Session = Depends(get_db),
                      user: User = Depends(current_user)):
    before = {"title": a.title, "settings": dict(a.settings or {})}
    regrade = False
    if body.title is not None:
        a.title = body.title.strip()
    if body.class_name is not None:
        a.class_name = body.class_name.strip() or None
    if body.description is not None:
        a.description = body.description
    if body.retention_days is not None:
        a.retention_days = body.retention_days
    if body.settings is not None:
        new = {**(a.settings or {}), **_clean_settings(body.settings)}
        regrade = any(new.get(k) != (a.settings or {}).get(k) for k in ("unanswered_zero", "review_medium", "review_wrong_handwriting"))
        a.settings = new
    a.updated_at = utcnow()
    pipeline.audit(db, user.id, "assignment.update", a.id, before=before, after={"title": a.title, "settings": a.settings})
    db.commit()
    if regrade and a.answer_key and a.answer_key.confirmed:
        for s in a.submissions:
            if s.status != "finalized" and s.answers:
                pipeline.regrade_submission(db, s, a.answer_key, a)
    return ser.assignment(a, full=True)


@router.delete("/assignments/{assignment_id}")
def delete_assignment(a: Assignment = Depends(own_assignment), db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Deletes the assignment, the answer key, all submissions, grades and files."""
    for s in a.submissions:
        pipeline.delete_submission_files(s)
    for d in a.documents:
        pipeline.delete_document_files(d)
    for j in db.scalars(select(Job).where(Job.assignment_id == a.id)).all():
        db.delete(j)
    pipeline.audit(db, user.id, "assignment.delete", a.id, before={"title": a.title})
    aid = a.id
    db.commit()  # persist the audit entry before detaching objects
    db.expunge_all()
    db.execute(sql_delete(Assignment).where(Assignment.id == aid))  # DB cascades to all child rows
    db.commit()
    return {"ok": True}


# ------------------------------------------------------------------ answer key

@router.post("/assignments/{assignment_id}/key/upload")
async def upload_key(file: UploadFile = File(...), a: Assignment = Depends(own_assignment), db: Session = Depends(get_db),
                     user: User = Depends(current_user)):
    data = await file.read(storage.settings.max_upload_mb * 1024 * 1024 + 1)
    try:
        doc = pipeline.create_document(db, user.id, a, "key", file.filename or "answer-key", data)
    except (storage.UploadRejected, pipeline.DuplicateUpload) as e:
        raise HTTPException(422, str(e))
    job = jobs.enqueue(db, user.id, "analyze_key", {"document_id": doc.id}, a.id)
    pipeline.audit(db, user.id, "key.upload", a.id, after={"document": doc.original_filename})
    db.commit()
    return {"document": ser.document(doc), "job": ser.job(job)}


@router.post("/assignments/{assignment_id}/key/manual")
def manual_key(a: Assignment = Depends(own_assignment), db: Session = Depends(get_db)):
    if a.answer_key is None:
        db.add(AnswerKey(assignment_id=a.id, template_pages=[], template_has_answers=False, detection_report={}))
        db.commit()
        db.refresh(a)
    return ser.answer_key(a.answer_key)


@router.get("/assignments/{assignment_id}/key")
def get_key(a: Assignment = Depends(own_assignment)):
    if not a.answer_key:
        raise not_found("Answer key")
    return ser.answer_key(a.answer_key)


@router.get("/assignments/{assignment_id}/key/pages/{index}")
def key_page_image(index: int, a: Assignment = Depends(own_assignment)):
    k = a.answer_key
    if not k or index < 0 or index >= len(k.template_pages or []):
        raise not_found("Page")
    return FileResponse(storage.abs_path(k.template_pages[index]), media_type="image/png",
                        headers={"Cache-Control": "private, max-age=3600"})


class QuestionIn(BaseModel):
    id: Optional[str] = None
    number: str = Field(min_length=1, max_length=20)
    qtype: str
    correct_answer: Any = None
    alternatives: list[Any] = Field(default_factory=list)
    options: list[str] = Field(default_factory=list)
    points: float = Field(default=1.0, ge=0, le=1000)
    grading_method: str = "auto"
    tolerance: float = Field(default=0.0, ge=0)
    tolerance_type: str = "absolute"
    partial_credit: bool = False
    case_sensitive: bool = False
    accept_percent: bool = False
    always_review: bool = False
    notes: Optional[str] = Field(default=None, max_length=2000)
    region: Optional[dict[str, Any]] = None

    @field_validator("qtype")
    @classmethod
    def _qt(cls, v):
        if v not in QUESTION_TYPES:
            raise ValueError(f"unknown question type {v}")
        return v

    @field_validator("grading_method")
    @classmethod
    def _gm(cls, v):
        if v not in GRADING_METHODS:
            raise ValueError(f"unknown grading method {v}")
        return v

    @field_validator("tolerance_type")
    @classmethod
    def _tt(cls, v):
        if v not in ("absolute", "relative"):
            raise ValueError("tolerance_type must be absolute or relative")
        return v

    @field_validator("region")
    @classmethod
    def _region(cls, v):
        if v is None:
            return v
        def box_ok(b):
            return isinstance(b, list) and len(b) == 4 and all(isinstance(x, (int, float)) and -0.05 <= x <= 1.05 for x in b)
        if v.get("kind") not in ("choice", "text"):
            raise ValueError("region.kind must be choice or text")
        if v.get("kind") == "choice":
            opts = v.get("options") or []
            if not opts or not all(isinstance(o, dict) and o.get("label") and box_ok(o.get("box")) for o in opts):
                raise ValueError("choice regions need options with label and box")
        else:
            bl = v.get("blanks") or []
            if not bl or not all(box_ok(b) for b in bl):
                raise ValueError("text regions need at least one blank box")
        if not isinstance(v.get("page", 0), int):
            raise ValueError("region.page must be an integer")
        return v


class KeyQuestionsIn(BaseModel):
    questions: list[QuestionIn]
    name_region: Optional[dict[str, Any]] = None


@router.put("/assignments/{assignment_id}/key/questions")
def save_questions(body: KeyQuestionsIn, a: Assignment = Depends(own_assignment), db: Session = Depends(get_db),
                   user: User = Depends(current_user)):
    k = a.answer_key
    if k is None:
        raise not_found("Answer key")
    labels = [q.number.strip() for q in body.questions]
    if len(set(labels)) != len(labels):
        raise HTTPException(422, "Question numbers must be unique.")
    n_pages = len(k.template_pages or [])
    existing = {q.id: q for q in k.questions}
    before = [ser.question(q) for q in k.questions]
    keep: set[str] = set()
    for order, qi in enumerate(body.questions):
        if qi.region and n_pages and qi.region.get("page", 0) >= n_pages:
            raise HTTPException(422, f"Question {qi.number}: region refers to a page that does not exist.")
        q = existing.get(qi.id) if qi.id else None
        if q is None:
            q = Question(answer_key_id=k.id)
            db.add(q)
        q.number, q.order, q.qtype = qi.number.strip(), order, qi.qtype
        q.correct_answer, q.alternatives, q.options = qi.correct_answer, qi.alternatives, qi.options
        q.points, q.grading_method, q.tolerance, q.tolerance_type = qi.points, qi.grading_method, qi.tolerance, qi.tolerance_type
        q.partial_credit, q.case_sensitive, q.accept_percent, q.always_review = qi.partial_credit, qi.case_sensitive, qi.accept_percent, qi.always_review
        q.notes, q.region = qi.notes, qi.region
        db.flush()
        keep.add(q.id)
    for qid, q in existing.items():
        if qid not in keep:
            db.delete(q)
    if body.name_region is not None:
        k.name_region = body.name_region or None
    # Any change requires re-confirmation before (re)grading
    k.confirmed = False
    k.confirmed_at = None
    a.status = "draft"
    db.flush()
    db.refresh(k)
    pipeline.audit(db, user.id, "key.edit", a.id, before={"questions": before}, after={"questions": [ser.question(q) for q in k.questions]})
    db.commit()
    return ser.answer_key(k)


class ConfirmIn(BaseModel):
    save_layout: bool = True
    layout_name: Optional[str] = None


def validate_key(k: AnswerKey) -> list[str]:
    problems = []
    if not k.questions:
        problems.append("The answer key has no questions.")
    for q in k.questions:
        manual = q.qtype == "subjective" or q.grading_method == "manual"
        if not manual and q.correct_answer in (None, "", []):
            problems.append(f"Question {q.number}: enter the correct answer.")
        if q.qtype in ("multiple_choice",) and q.correct_answer not in (None, "", []):
            ans = q.correct_answer if isinstance(q.correct_answer, list) else [q.correct_answer]
            if q.options and any(str(x).upper() not in [o.upper() for o in q.options] for x in ans):
                problems.append(f"Question {q.number}: the correct answer is not one of the options.")
        if q.qtype == "numeric" and not manual and q.correct_answer not in (None, ""):
            from ..grading.numeric import parse_number
            if parse_number(q.correct_answer) is None:
                problems.append(f"Question {q.number}: \"{q.correct_answer}\" is not a number.")
        if k.template_pages and not q.region:
            problems.append(f"Question {q.number}: no answer region on the worksheet.")
    return problems


@router.post("/assignments/{assignment_id}/key/confirm")
def confirm_key(body: ConfirmIn, a: Assignment = Depends(own_assignment), db: Session = Depends(get_db),
                user: User = Depends(current_user)):
    k = a.answer_key
    if k is None:
        raise not_found("Answer key")
    problems = validate_key(k)
    if problems:
        raise HTTPException(422, {"message": "The answer key is not ready.", "problems": problems})
    k.confirmed = True
    k.confirmed_at = utcnow()
    a.status = "ready"
    settings = pipeline.assignment_settings(a)
    if body.save_layout and settings.get("save_layout", True) and k.template_pages:
        pipeline.save_layout_memory(db, k, user.id, body.layout_name or a.title)
    pipeline.audit(db, user.id, "key.confirm", a.id)
    db.commit()
    for s in a.submissions:
        if s.status != "finalized" and s.answers:
            pipeline.regrade_submission(db, s, k, a)
    return ser.answer_key(k)


class CopyKeyIn(BaseModel):
    from_assignment_id: str


@router.post("/assignments/{assignment_id}/key/copy")
def copy_key(body: CopyKeyIn, a: Assignment = Depends(own_assignment), db: Session = Depends(get_db),
             user: User = Depends(current_user)):
    """Reuse an answer key (questions, rules and worksheet regions) from another assignment."""
    src = db.get(Assignment, body.from_assignment_id)
    if not src or src.owner_id != user.id or not src.answer_key:
        raise not_found("Source answer key")
    if a.submissions:
        raise HTTPException(409, "This assignment already has student work; edit its key instead.")
    if a.answer_key:
        db.delete(a.answer_key)
        db.flush()
    sk = src.answer_key
    k = AnswerKey(assignment_id=a.id, source_document_id=None, layout_id=sk.layout_id, name_region=sk.name_region,
                  template_pages=list(sk.template_pages or []), template_has_answers=sk.template_has_answers,
                  detection_report={"copied_from": src.title})
    db.add(k)
    db.flush()
    for q in sk.questions:
        db.add(Question(answer_key_id=k.id, **{c: getattr(q, c) for c in (
            "number", "order", "qtype", "correct_answer", "alternatives", "options", "points", "grading_method", "tolerance",
            "tolerance_type", "partial_credit", "case_sensitive", "accept_percent", "always_review", "notes", "region",
            "detection_confidence")}))
    a.status = "draft"
    pipeline.audit(db, user.id, "key.copy", a.id, after={"from": src.id})
    db.commit()
    db.refresh(a)
    return ser.answer_key(a.answer_key)


# ------------------------------------------------------------------ layouts & jobs

@router.get("/layouts")
def list_layouts(db: Session = Depends(get_db), user: User = Depends(current_user)):
    rows = db.scalars(select(Layout).where(Layout.owner_id == user.id).order_by(Layout.created_at.desc())).all()
    return [{"id": l.id, "name": l.name, "pages": len(l.page_images), "questions": len(l.regions or {}),
             "created_at": ser.iso(l.created_at)} for l in rows]


@router.delete("/layouts/{layout_id}")
def delete_layout(layout_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    l = db.get(Layout, layout_id)
    if not l or l.owner_id != user.id:
        raise not_found("Layout")
    for k in db.scalars(select(AnswerKey).where(AnswerKey.layout_id == l.id)).all():
        k.layout_id = None
    db.delete(l)
    db.commit()
    return {"ok": True}


@router.get("/assignments/{assignment_id}/jobs")
def list_jobs(a: Assignment = Depends(own_assignment), db: Session = Depends(get_db)):
    rows = db.scalars(select(Job).where(Job.assignment_id == a.id).order_by(Job.created_at.desc()).limit(100)).all()
    return [ser.job(j) for j in rows]


@router.get("/assignments/{assignment_id}/documents")
def list_documents(a: Assignment = Depends(own_assignment), db: Session = Depends(get_db)):
    return [ser.document(d) for d in a.documents]


@router.delete("/documents/{document_id}")
def delete_document(document_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    d = db.get(Document, document_id)
    if not d or d.owner_id != user.id:
        raise not_found("Document")
    if d.kind == "key" and d.assignment and d.assignment.answer_key and d.assignment.answer_key.source_document_id == d.id \
            and d.assignment.answer_key.template_pages and any(p.image_path in d.assignment.answer_key.template_pages for p in d.pages):
        raise HTTPException(409, "This file is the worksheet template for the answer key. Delete the assignment instead.")
    for s in list(d.assignment.submissions if d.assignment else []):
        if s.document_id == d.id:
            pipeline.delete_submission_files(s)
    pipeline.delete_document_files(d)
    pipeline.audit(db, user.id, "document.delete", d.assignment_id, before={"filename": d.original_filename})
    db.delete(d)
    db.commit()
    return {"ok": True}
