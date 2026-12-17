from __future__ import annotations

from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Answer, Assignment, Document, Job, Submission, User
from ..security import current_user


def not_found(what: str = "Item") -> HTTPException:
    # 404 (not 403) for other teachers' data, so ids cannot be probed
    return HTTPException(404, f"{what} not found.")


def own_assignment(assignment_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)) -> Assignment:
    a = db.get(Assignment, assignment_id)
    if not a or a.owner_id != user.id:
        raise not_found("Assignment")
    return a


def own_submission(submission_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)) -> Submission:
    s = db.get(Submission, submission_id)
    if not s or s.assignment.owner_id != user.id:
        raise not_found("Submission")
    return s


def own_answer(answer_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)) -> Answer:
    a = db.get(Answer, answer_id)
    if not a or a.submission.assignment.owner_id != user.id:
        raise not_found("Answer")
    return a


def own_document(document_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)) -> Document:
    d = db.get(Document, document_id)
    if not d or d.owner_id != user.id:
        raise not_found("Document")
    return d


def own_job(job_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)) -> Job:
    j = db.get(Job, job_id)
    if not j or j.owner_id != user.id:
        raise not_found("Job")
    return j
