"""Document retention.

After an assignment's retention period (days since last update), uploaded
files, page images and answer crops are deleted. Grades, extracted answers
and the audit log are kept so the gradebook remains intact. A retention of 0
keeps documents until the teacher deletes them.
"""
from __future__ import annotations

import logging
from datetime import timedelta

from sqlalchemy import select

from .. import storage
from ..db import new_session
from ..models import Assignment, Document, utcnow

log = logging.getLogger(__name__)


def purge_expired() -> int:
    db = new_session()
    removed = 0
    try:
        now = utcnow()
        for a in db.scalars(select(Assignment).where(Assignment.retention_days > 0)).all():
            if a.updated_at + timedelta(days=a.retention_days) > now:
                continue
            for d in db.scalars(select(Document).where(Document.assignment_id == a.id, Document.status != "purged")).all():
                key_pages = set(a.answer_key.template_pages or []) if a.answer_key else set()
                storage.delete_rel(d.stored_path)
                for p in d.pages:
                    if p.image_path not in key_pages:
                        storage.delete_rel(p.image_path)
                d.status = "purged"
                removed += 1
            for s in a.submissions:
                for ans in s.answers:
                    storage.delete_rel(ans.crop_path)
                    ans.crop_path = None
            if a.answer_key:
                for rel in a.answer_key.template_pages or []:
                    storage.delete_rel(rel)
        db.commit()
    finally:
        db.close()
    if removed:
        log.info("retention: purged %d document(s)", removed)
    return removed
