from __future__ import annotations

from typing import Any, Optional

from ..models import Answer, AnswerKey, Assignment, Document, Job, Question, Submission
from ..services.pipeline import assignment_settings


def iso(dt) -> Optional[str]:
    return dt.isoformat() + "Z" if dt else None


def job(j: Job) -> dict[str, Any]:
    return {"id": j.id, "kind": j.kind, "status": j.status, "progress": j.progress, "message": j.message,
            "error": j.error, "document_id": (j.payload or {}).get("document_id"), "created_at": iso(j.created_at),
            "updated_at": iso(j.updated_at)}


def document(d: Document) -> dict[str, Any]:
    return {"id": d.id, "kind": d.kind, "filename": d.original_filename, "status": d.status, "error": d.error,
            "page_count": d.page_count, "size_bytes": d.size_bytes, "created_at": iso(d.created_at),
            "pages": [{"index": p.index, "quality": p.quality, "rotation": p.rotation_applied, "skew": p.skew_angle} for p in d.pages]}


def question(q: Question) -> dict[str, Any]:
    return {"id": q.id, "number": q.number, "order": q.order, "qtype": q.qtype, "correct_answer": q.correct_answer,
            "alternatives": q.alternatives or [], "options": q.options or [], "points": q.points,
            "grading_method": q.grading_method, "tolerance": q.tolerance, "tolerance_type": q.tolerance_type,
            "partial_credit": q.partial_credit, "case_sensitive": q.case_sensitive, "accept_percent": q.accept_percent,
            "always_review": q.always_review, "notes": q.notes, "region": q.region,
            "detection_confidence": q.detection_confidence}


def answer_key(k: Optional[AnswerKey]) -> Optional[dict[str, Any]]:
    if k is None:
        return None
    return {"id": k.id, "confirmed": k.confirmed, "confirmed_at": iso(k.confirmed_at), "source_document_id": k.source_document_id,
            "layout_id": k.layout_id, "name_region": k.name_region, "template_page_count": len(k.template_pages or []),
            "template_has_answers": k.template_has_answers, "detection_report": k.detection_report or {},
            "total_points": round(sum(q.points for q in k.questions), 2),
            "questions": [question(q) for q in k.questions]}


def counts(a: Assignment) -> dict[str, int]:
    c = {"total": 0, "needs_review": 0, "graded": 0, "finalized": 0, "failed": 0, "processing": 0}
    for s in a.submissions:
        c["total"] += 1
        c[s.status if s.status in c else "processing"] += 1
    return c


def assignment(a: Assignment, full: bool = False) -> dict[str, Any]:
    fin = [s for s in a.submissions if s.status == "finalized" and s.points_possible]
    out = {"id": a.id, "title": a.title, "class_name": a.class_name, "description": a.description, "status": a.status,
           "settings": assignment_settings(a), "feedback_released": a.feedback_released, "retention_days": a.retention_days,
           "created_at": iso(a.created_at), "updated_at": iso(a.updated_at), "counts": counts(a),
           "key_confirmed": bool(a.answer_key and a.answer_key.confirmed),
           "question_count": len(a.answer_key.questions) if a.answer_key else 0,
           "average_percent": round(sum(s.percentage or 0 for s in fin) / len(fin), 1) if fin else None}
    if full:
        out["answer_key"] = answer_key(a.answer_key)
        out["documents"] = [document(d) for d in a.documents]
    return out


def answer(a: Answer, q: Optional[Question] = None) -> dict[str, Any]:
    q = q or a.question
    return {"id": a.id, "question_id": a.question_id, "question_number": q.number if q else None,
            "qtype": q.qtype if q else None, "correct_answer": q.correct_answer if q else None,
            "alternatives": (q.alternatives or []) if q else [], "options": (q.options or []) if q else [],
            "extracted": a.extracted, "extracted_display": a.extracted_display,
            "recognition_confidence": a.recognition_confidence, "confidence_level": a.confidence_level,
            "extraction_method": a.extraction_method, "extraction_detail": a.extraction_detail,
            "has_crop": bool(a.crop_path), "status": a.status, "points_awarded": a.points_awarded,
            "max_points": a.max_points, "grading_method": a.grading_method, "grading_reason": a.grading_reason,
            "grading_confidence": a.grading_confidence, "review_state": a.review_state,
            "review_reasons": a.review_reasons or [], "teacher_comment": a.teacher_comment}


def submission(s: Submission, full: bool = False) -> dict[str, Any]:
    states = {"correct": 0, "incorrect": 0, "partial": 0, "unanswered": 0, "needs_review": 0}
    review_required = 0
    flagged = 0
    for a in s.answers:
        if a.status in states:
            states[a.status] += 1
        review_required += a.review_state == "required"
        flagged += a.review_state == "flagged"
    out = {"id": s.id, "assignment_id": s.assignment_id, "document_id": s.document_id,
           "student_name": s.student_name, "name_source": s.name_source, "detected_name": s.detected_name,
           "detected_name_confidence": s.detected_name_confidence, "status": s.status, "error": s.error,
           "issues": s.issues or [], "points_earned": s.points_earned, "points_possible": s.points_possible,
           "percentage": s.percentage, "teacher_comment": s.teacher_comment, "finalized_at": iso(s.finalized_at),
           "created_at": iso(s.created_at), "processed_at": iso(s.processed_at), "page_count": len(s.page_ids or []),
           "page_ids": s.page_ids or [], "answer_counts": states, "review_required": review_required, "flagged": flagged}
    if full:
        qorder = {q.id: (q.order, q) for q in (s.assignment.answer_key.questions if s.assignment.answer_key else [])}
        answers = sorted(s.answers, key=lambda a: qorder.get(a.question_id, (10**6, None))[0])
        out["answers"] = [answer(a, qorder.get(a.question_id, (0, None))[1]) for a in answers]
    return out
