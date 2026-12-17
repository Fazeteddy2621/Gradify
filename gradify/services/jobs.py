"""Background processing queue.

Jobs are rows in the `jobs` table, executed by in-process worker threads.
No Redis/Celery is required; the table-based design can later be moved to a
separate worker process without changing the API. Jobs interrupted by a
restart are re-queued on startup. Failures are recorded on the job and on the
affected document so nothing disappears silently.
"""
from __future__ import annotations

import logging
import threading
import time
import traceback
from typing import Optional

from sqlalchemy import select, update

from ..db import new_session
from ..models import Assignment, Document, Job, Submission, utcnow
from . import pipeline

log = logging.getLogger(__name__)
_stop = threading.Event()
_threads: list[threading.Thread] = []
_claim_lock = threading.Lock()


def enqueue(db, owner_id: str, kind: str, payload: dict, assignment_id: Optional[str] = None) -> Job:
    job = Job(owner_id=owner_id, kind=kind, payload=payload, assignment_id=assignment_id, status="queued",
              message="Waiting to start")
    db.add(job)
    db.commit()
    return job


def _claim() -> Optional[str]:
    with _claim_lock:
        db = new_session()
        try:
            job = db.scalar(select(Job).where(Job.status == "queued").order_by(Job.created_at).limit(1))
            if not job:
                return None
            job.status = "running"
            job.message = "Starting"
            db.commit()
            return job.id
        finally:
            db.close()


def run_job(job_id: str) -> None:
    db = new_session()
    job = db.get(Job, job_id)
    if job is None:
        db.close()
        return

    def progress(frac: float, msg: str) -> None:
        job.progress = round(max(0.0, min(1.0, frac)), 3)
        job.message = msg
        db.commit()

    doc: Optional[Document] = None
    try:
        doc = db.get(Document, job.payload.get("document_id"))
        assignment = db.get(Assignment, job.assignment_id)
        if doc is None or assignment is None or doc.owner_id != job.owner_id or assignment.owner_id != job.owner_id:
            raise ValueError("The document or assignment no longer exists.")
        doc.status = "processing"
        db.commit()
        if job.kind == "analyze_key":
            key = pipeline.analyze_key_document(db, assignment, doc, progress)
            job.message = f"Found {len(key.questions)} question(s). Review the answer key."
        elif job.kind == "process_submissions":
            subs = pipeline.process_submission_document(db, assignment, doc, progress)
            n_review = sum(1 for s in subs if s.status == "needs_review")
            n_fail = sum(1 for s in subs if s.status == "failed")
            job.message = f"{len(subs)} submission(s) processed" + (f", {n_review} need review" if n_review else "") + \
                          (f", {n_fail} failed" if n_fail else "") + "."
        else:
            raise ValueError(f"unknown job kind {job.kind}")
        job.status = "done"
        job.progress = 1.0
        db.commit()
    except Exception as e:
        db.rollback()
        log.error("job %s failed: %s", job_id, traceback.format_exc())
        job = db.get(Job, job_id)
        job.status = "failed"
        job.error = str(e) or e.__class__.__name__
        job.message = "Processing failed: " + job.error
        if doc is not None:
            d = db.get(Document, doc.id)
            if d is not None:
                d.status = "failed"
                d.error = job.error
        db.commit()
    finally:
        db.close()


def _loop() -> None:
    while not _stop.is_set():
        jid = _claim()
        if jid is None:
            _stop.wait(0.5)
            continue
        run_job(jid)


def recover_interrupted() -> int:
    db = new_session()
    try:
        n = db.execute(update(Job).where(Job.status == "running").values(status="queued", message="Re-queued after restart")).rowcount
        db.execute(update(Submission).where(Submission.status == "processing").values(status="failed",
                   error="Processing was interrupted; delete and re-upload, or reprocess."))
        db.commit()
        return n or 0
    finally:
        db.close()


def start_workers(n: int = 1) -> None:
    if _threads:
        return
    recover_interrupted()
    _stop.clear()
    for i in range(max(1, n)):
        t = threading.Thread(target=_loop, name=f"gradify-worker-{i}", daemon=True)
        t.start()
        _threads.append(t)


def stop_workers() -> None:
    _stop.set()
    for t in _threads:
        t.join(timeout=5)
    _threads.clear()


def drain(timeout: float = 600) -> None:
    """Run queued jobs synchronously (used by tests and CLI tools)."""
    end = time.time() + timeout
    while time.time() < end:
        jid = _claim()
        if jid is None:
            return
        run_job(jid)
