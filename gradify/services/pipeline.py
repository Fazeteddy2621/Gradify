"""Orchestration: uploads -> pages -> layout/alignment -> extraction -> grading.

Each step records what it did and what went wrong, so no document or
submission disappears silently: failures are stored on the Document /
Submission / Job rows and shown to the teacher.
"""
from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import storage
from ..grading.engine import QuestionSpec, grade, review_decision
from ..models import (Answer, AnswerKey, Assignment, AuditLog, Document, Layout, Page, Question, Student, Submission,
                      utcnow)
from ..processing import align as align_mod
from ..processing.documents import DocumentError, encode_jpg, encode_png, load_document
from ..processing.enhance import normalize_page
from ..processing.extract import Extraction, apply_page_trust, crop, extract_answer, level_for
from ..processing.layout import analyze_layout
from ..processing.ocr import recognize_field
from ..processing.quality import assess

log = logging.getLogger(__name__)

DEFAULT_SETTINGS = {
    "unanswered_zero": True,       # unanswered questions receive 0 points
    "review_medium": False,        # medium-confidence answers must be reviewed (not just highlighted)
    "review_wrong_handwriting": True,  # handwritten answers graded wrong must be confirmed by the teacher
    "feedback_enabled": False,     # produce student feedback reports
    "show_correct_answers": True,  # feedback reports include the correct answers
    "save_layout": True,           # remember confirmed layouts for reuse
}


def assignment_settings(a: Assignment) -> dict[str, Any]:
    return {**DEFAULT_SETTINGS, **(a.settings or {})}


# ------------------------------------------------------------------ images

class _ImageCache:
    def __init__(self, size: int = 64):
        self.size = size
        self.d: OrderedDict[str, Any] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: str, loader):
        with self.lock:
            if key in self.d:
                self.d.move_to_end(key)
                return self.d[key]
        v = loader()
        with self.lock:
            self.d[key] = v
            while len(self.d) > self.size:
                self.d.popitem(last=False)
        return v


_gray_cache = _ImageCache(48)
_feat_cache = _ImageCache(48)


def load_gray(rel: str) -> np.ndarray:
    def _load():
        img = cv2.imread(str(storage.abs_path(rel)), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise DocumentError(f"page image missing: {rel}")
        return img
    return _gray_cache.get(rel, _load)


def template_features(rel: str) -> align_mod.Features:
    return _feat_cache.get(rel, lambda: align_mod.features(load_gray(rel)))


# ------------------------------------------------------------------ documents

class DuplicateUpload(ValueError):
    pass


def create_document(db: Session, owner_id: str, assignment: Assignment, kind: str, filename: str, data: bytes) -> Document:
    stored = storage.store_upload(owner_id, filename, data)
    dup = db.scalar(select(Document).where(Document.assignment_id == assignment.id, Document.kind == kind,
                                           Document.sha256 == stored.sha256, Document.status != "failed"))
    if dup:
        storage.delete_rel(stored.rel_path)
        raise DuplicateUpload(f"{filename}: this exact file was already uploaded ({dup.original_filename}).")
    doc = Document(owner_id=owner_id, assignment_id=assignment.id, kind=kind, original_filename=filename[:300],
                   stored_path=stored.rel_path, sha256=stored.sha256, mime=stored.mime, size_bytes=stored.size)
    db.add(doc)
    db.commit()
    return doc


def render_pages(db: Session, doc: Document, progress=None) -> list[Page]:
    """Convert the stored file to normalised page images (idempotent)."""
    if doc.pages:
        return list(doc.pages)
    data = storage.abs_path(doc.stored_path).read_bytes()
    raws = load_document(data, doc.mime)
    doc.page_count = len(raws)
    pages: list[Page] = []
    for i, raw in enumerate(raws):
        norm = normalize_page(raw.image)
        q = assess(raw.image, norm, raw.source_dpi, raw.from_pdf)
        q["notes"] = norm.notes
        rel = storage.save_derived(doc.owner_id, "pages", ".png", encode_png(norm.gray))
        p = Page(document_id=doc.id, index=i, image_path=rel, width=norm.gray.shape[1], height=norm.gray.shape[0],
                 rotation_applied=norm.rotation, skew_angle=norm.skew, quality=q)
        db.add(p)
        pages.append(p)
        if progress:
            progress((i + 1) / len(raws) * 0.5, f"Prepared page {i + 1} of {len(raws)}")
    db.commit()
    db.refresh(doc)
    return pages


# ------------------------------------------------------------------ answer key

def _find_saved_layout(db: Session, owner_id: str, pages: list[Page]) -> Optional[Layout]:
    layouts = db.scalars(select(Layout).where(Layout.owner_id == owner_id).order_by(Layout.created_at.desc()).limit(25)).all()
    cands = [l for l in layouts if len(l.page_images) == len(pages)]
    if not cands:
        return None
    feats = [align_mod.features(load_gray(p.image_path)) for p in pages]
    for lay in cands:
        try:
            tfs = [template_features(r) for r in lay.page_images]
        except DocumentError:
            continue
        ok = True
        for i, f in enumerate(feats):
            a = align_mod.align_page(np.zeros(f.shape, np.uint8), tfs, candidates=[i], sfeat=f)
            if a.method != "orb" or a.inliers < 150:
                ok = False
                break
        if ok:
            return lay
    return None


def analyze_key_document(db: Session, assignment: Assignment, doc: Document, progress=None) -> AnswerKey:
    pages = render_pages(db, doc, progress)
    key = assignment.answer_key or AnswerKey(assignment_id=assignment.id)
    if key.id is None:
        db.add(key)
        db.flush()
    key.source_document_id = doc.id
    key.confirmed = False
    key.confirmed_at = None
    for q in list(key.questions):
        db.delete(q)
    db.flush()

    report: dict[str, Any] = {"pages": [], "warnings": [], "document": doc.original_filename}
    for p in pages:
        report["pages"].append({"index": p.index, "quality": p.quality})
        if p.quality.get("level") == "unusable":
            report["warnings"].append(f"Page {p.index + 1} of the answer key has quality problems: "
                                      + "; ".join(i["message"] for i in p.quality["issues"] if i["severity"] == "error"))

    reused = _find_saved_layout(db, doc.owner_id, pages)
    detected: list[dict[str, Any]] = []
    name_region = None
    if reused:
        key.layout_id = reused.id
        key.template_pages = list(reused.page_images)
        name_region = reused.name_region
        for num, reg in reused.regions.items():
            detected.append({"number": num, "qtype": reg.get("qtype", "short_answer"), "options": reg.get("options_labels", []),
                             "region": reg["region"], "detection_confidence": 1.0, "detection_notes": ["Reused a saved layout."],
                             **{k: reg[k] for k in ("points", "partial_credit", "tolerance", "tolerance_type") if k in reg}})
        report["reused_layout"] = {"id": reused.id, "name": reused.name}
        if progress:
            progress(0.7, "Matched a saved worksheet layout")
    else:
        key.layout_id = None
        key.template_pages = [p.image_path for p in pages]
        for p in pages:
            g = load_gray(p.image_path)
            res = analyze_layout(g, page_index=p.index)
            detected.extend(res.questions)
            report["warnings"].extend(f"Page {p.index + 1}: {w}" for w in res.warnings)
            if name_region is None and res.name_region:
                name_region = res.name_region
            if progress:
                progress(0.5 + 0.4 * (p.index + 1) / len(pages), f"Analysed layout of page {p.index + 1}")
    key.name_region = name_region

    # read the key's own answers (if this is a filled-in key)
    tpl = [load_gray(r) for r in key.template_pages]
    src = [load_gray(p.image_path) for p in pages]
    seen: set[str] = set()
    any_answers = False
    for order, d in enumerate(sorted(detected, key=lambda d: (d["region"]["page"], _num_sort(d["number"])))):
        num = d["number"]
        if num in seen:
            report["warnings"].append(f"Question {num} was detected twice; keeping the first.")
            continue
        seen.add(num)
        page_img = src[d["region"]["page"]] if d["region"]["page"] < len(src) else None
        value, conf, note = None, None, None
        if page_img is not None:
            if reused:
                # align the uploaded key onto the saved layout first
                a = align_mod.align_page(page_img, [template_features(r) for r in key.template_pages], candidates=[d["region"]["page"]])
                if a.H is not None:
                    page_img = align_mod.warp_to_template(page_img, a.H, tpl[d["region"]["page"]].shape)
            ex = extract_answer(page_img, d["region"], d["qtype"], None, multi=False)
            if ex.value not in (None, "", []):
                value, conf = ex.value, ex.confidence
                any_answers = True
                note = f"Read from the key ({ex.level} confidence) — please verify."
        qtype = d["qtype"]
        if qtype == "short_answer" and value is not None and _looks_numeric(value):
            qtype = "numeric"
        hints = [*(d.get("detection_notes") or []), *([note] if note else [])]
        region = {**d["region"], "detection_notes": hints} if hints else d["region"]
        q = Question(answer_key_id=key.id, number=num, order=order, qtype=qtype, options=d.get("options") or [],
                     correct_answer=value, region=region, detection_confidence=d.get("detection_confidence"),
                     points=float(d.get("points", 1.0)), partial_credit=bool(d.get("partial_credit", qtype == "fill_blank")),
                     tolerance=float(d.get("tolerance", 0.0)), tolerance_type=d.get("tolerance_type", "absolute"),
                     notes=None)
        db.add(q)
    key.template_has_answers = any_answers
    report["detected_questions"] = len(seen)
    report["template_has_answers"] = any_answers
    if not seen:
        report["warnings"].append("No questions were detected automatically. Add questions manually or draw answer regions.")
    key.detection_report = report
    doc.status = "processed"
    assignment.status = "draft"
    db.commit()
    db.refresh(key)
    return key


def _looks_numeric(v: Any) -> bool:
    from ..grading.numeric import parse_number

    return isinstance(v, str) and parse_number(v) is not None


def _num_sort(label: str) -> tuple[int, str]:
    m = re.match(r"(\d+)([a-z]*)", str(label))
    return (int(m.group(1)), m.group(2)) if m else (10**6, str(label))


def save_layout_memory(db: Session, key: AnswerKey, owner_id: str, name: str) -> Optional[Layout]:
    if not key.template_pages:
        return None
    regions = {q.number: {"region": q.region, "qtype": q.qtype, "options_labels": q.options, "points": q.points,
                          "partial_credit": q.partial_credit, "tolerance": q.tolerance, "tolerance_type": q.tolerance_type}
               for q in key.questions if q.region}
    if not regions:
        return None
    if key.layout_id:
        lay = db.get(Layout, key.layout_id)
        if lay and lay.owner_id == owner_id:
            lay.regions = regions
            lay.name_region = key.name_region
            return lay
    sizes = [list(load_gray(r).shape[::-1]) for r in key.template_pages]
    lay = Layout(owner_id=owner_id, name=name[:300], document_id=key.source_document_id, page_images=list(key.template_pages),
                 page_sizes=sizes, regions=regions, name_region=key.name_region)
    db.add(lay)
    db.flush()
    key.layout_id = lay.id
    return lay


# ------------------------------------------------------------------ submissions

NAME_RE = re.compile(r"^[A-Za-z][A-Za-z'\-]+(?:[ _\-][A-Za-z][A-Za-z'\-]+){1,3}$")


def _name_from_filename(fn: str) -> Optional[str]:
    stem = Path(fn).stem.strip()
    stem = re.sub(r"[_]+", " ", stem)
    if NAME_RE.match(stem) and not re.search(r"(?i)scan|img|page|photo|worksheet|quiz|test|batch|class|doc", stem):
        return " ".join(w.capitalize() if w.islower() else w for w in stem.split())
    return None


def process_submission_document(db: Session, assignment: Assignment, doc: Document, progress=None) -> list[Submission]:
    key = assignment.answer_key
    if key is None or not key.confirmed:
        raise ValueError("The answer key must be confirmed before student work is processed.")
    pages = render_pages(db, doc, progress)
    groups: list[dict[str, Any]] = []
    if key.template_pages:
        tfs = [template_features(r) for r in key.template_pages]
        cur: Optional[dict[str, Any]] = None
        for p in pages:
            g = load_gray(p.image_path)
            a = align_mod.align_page(g, tfs)
            info = {"page_id": p.id, "method": a.method, "inliers": a.inliers, "confidence": round(a.confidence, 3),
                    "H": a.H.tolist() if a.H is not None else None, "template_index": a.template_index}
            if a.method == "failed":
                # cannot tell which page this is: keep it with the current student and flag it
                if cur is None:
                    cur = {"pages": [], "map": {}, "issues": []}
                    groups.append(cur)
                cur["pages"].append(p.id)
                cur["issues"].append({"code": "unmatched_page", "severity": "error",
                                      "message": f"Page {p.index + 1} of {doc.original_filename} does not match the worksheet."})
                continue
            if cur is None or str(a.template_index) in cur["map"] or a.template_index < max(int(k) for k in cur["map"] or {"-1": 0}):
                cur = {"pages": [], "map": {}, "issues": []}
                groups.append(cur)
            cur["pages"].append(p.id)
            cur["map"][str(a.template_index)] = info
            if progress:
                progress(0.5 + 0.2 * (p.index + 1) / len(pages), f"Matched page {p.index + 1} of {len(pages)}")
    else:
        # No template (manual key): one submission per document, layout detected per page
        groups.append({"pages": [p.id for p in pages], "map": {str(i): {"page_id": p.id, "method": "detected", "confidence": 0.5}
                                                               for i, p in enumerate(pages)}, "issues": []})
    subs: list[Submission] = []
    file_name = _name_from_filename(doc.original_filename) if len(groups) == 1 else None
    for gi, g in enumerate(groups):
        sub = Submission(assignment_id=assignment.id, document_id=doc.id, page_ids=g["pages"], page_map=g["map"],
                         issues=g["issues"], status="processing")
        if file_name:
            sub.student_name, sub.name_source = file_name, "filename"
        db.add(sub)
        db.flush()
        subs.append(sub)
    db.commit()
    for i, sub in enumerate(subs):
        try:
            grade_submission(db, sub, key, assignment)
        except Exception as e:  # never lose a submission silently
            log.exception("grading failed")
            sub.status = "failed"
            sub.error = f"Processing failed: {e}"
            db.commit()
        if progress:
            progress(0.7 + 0.3 * (i + 1) / len(subs), f"Graded {i + 1} of {len(subs)} submission(s)")
    doc.status = "processed"
    db.commit()
    return subs


def _aligned_page(sub: Submission, key: AnswerKey, page_index: int, pages_by_id: dict[str, Page]) -> tuple[Optional[np.ndarray], dict[str, Any]]:
    info = (sub.page_map or {}).get(str(page_index))
    if not info:
        return None, {}
    page = pages_by_id.get(info["page_id"])
    if page is None:
        return None, info
    g = load_gray(page.image_path)
    if info.get("H") and key.template_pages:
        tpl = load_gray(key.template_pages[page_index])
        g = align_mod.warp_to_template(g, np.array(info["H"]), tpl.shape)
    return g, {**info, "quality": page.quality}


def _save_crop(owner_id: str, gray: np.ndarray, box: list[float]) -> Optional[str]:
    try:
        c = crop(gray, box, pad=0.35)
        if c.size == 0:
            return None
        # keep enough horizontal context
        return storage.save_derived(owner_id, "crops", ".jpg", encode_jpg(c, 82))
    except Exception:
        return None


def _spec(q: Question) -> QuestionSpec:
    return QuestionSpec(number=q.number, qtype=q.qtype, correct=q.correct_answer, alternatives=q.alternatives or [],
                        options=q.options or [], points=q.points, method=q.grading_method, tolerance=q.tolerance,
                        tolerance_type=q.tolerance_type, partial_credit=q.partial_credit, case_sensitive=q.case_sensitive,
                        accept_percent=q.accept_percent, always_review=q.always_review)


def grade_submission(db: Session, sub: Submission, key: AnswerKey, assignment: Assignment) -> Submission:
    settings = assignment_settings(assignment)
    pages = db.scalars(select(Page).where(Page.id.in_(sub.page_ids or []))).all()
    pages_by_id = {p.id: p for p in pages}
    for a in list(sub.answers):
        storage.delete_rel(a.crop_path)
        db.delete(a)
    db.flush()
    owner_id = assignment.owner_id
    issues = [i for i in (sub.issues or []) if i.get("code") in ("unmatched_page",)]
    n_tpl = max(len(key.template_pages), 1)
    aligned: dict[int, tuple[Optional[np.ndarray], dict[str, Any]]] = {}
    for i in range(n_tpl):
        aligned[i] = _aligned_page(sub, key, i, pages_by_id)
        g, info = aligned[i]
        if key.template_pages and g is None:
            issues.append({"code": "missing_page", "severity": "error", "message": f"Worksheet page {i + 1} is missing from this submission."})
        if info.get("quality", {}).get("level") in ("unusable", "warning"):
            for iss in info["quality"].get("issues", []):
                if iss["severity"] in ("error", "warning"):
                    issues.append({**iss, "message": f"Page {i + 1}: {iss['message']}"})
        if info and info.get("method") == "resize":
            issues.append({"code": "alignment", "severity": "warning", "message": f"Page {i + 1} could not be precisely aligned to the answer key; answers on it need checking."})
    # template-free mode: detect layout on the student pages and map by question number
    detected_regions: dict[str, dict[str, Any]] = {}
    if not key.template_pages:
        for i, (g, info) in aligned.items():
            if g is None:
                continue
            for d in analyze_layout(g, page_index=i).questions:
                detected_regions.setdefault(d["number"], d["region"])
    templates = [load_gray(r) for r in key.template_pages] if key.template_pages else []
    for q in key.questions:
        region = q.region if key.template_pages else detected_regions.get(q.number)
        page_idx = (region or {}).get("page", 0)
        g, info = aligned.get(page_idx, (None, {}))
        if g is None or region is None:
            ex = Extraction(None, "", 0.0, "unreadable", "none",
                            {"error": "Page missing" if g is None else f"Question {q.number} was not found on the page."})
        else:
            tpl = templates[page_idx] if templates else None
            if tpl is not None and region.get("kind") != "choice" and key.template_has_answers:
                tpl = None  # a filled-in key cannot be subtracted from written answers
            ex = extract_answer(g, region, q.qtype, tpl, multi=isinstance(q.correct_answer, list) and q.qtype == "multiple_choice")
            # alignment / page quality reduce trust in the reading
            ex = apply_page_trust(ex, info.get("method"), info.get("quality"))
        level = ex.level
        res = grade(_spec(q), ex.value, "high" if level == "blank" else level, settings["unanswered_zero"])
        state, reasons = review_decision(level, ex.confidence, res, settings["review_medium"], handwritten=ex.method != "choice",
                                         review_wrong_handwriting=settings["review_wrong_handwriting"])
        if region and region.get("fallback"):
            reasons.append("Answer area was estimated (no answer line or box was found).")
        crop_rel = _save_crop(owner_id, g, (region or {}).get("box") or (region or {}).get("cell")) if (g is not None and region) else None
        ans = Answer(submission_id=sub.id, question_id=q.id, extracted=ex.value, extracted_display=ex.display,
                     recognition_confidence=round(float(ex.confidence), 3), confidence_level=level,
                     extraction_method=ex.method, extraction_detail=ex.detail, crop_path=crop_rel,
                     status=res.status, points_awarded=res.points,
                     max_points=res.max_points, grading_method=res.method, grading_reason=res.reason,
                     grading_confidence=res.confidence, review_state=state, review_reasons=reasons)
        db.add(ans)
    # student name from the name field
    if key.name_region and (g0 := aligned.get(key.name_region.get("page", 0), (None, {}))[0]) is not None:
        try:
            c = crop(g0, key.name_region["box"])
            from ..processing.extract import clean_text_crop, ink_amount, trim_to_ink

            c = clean_text_crop(c, None)
            if ink_amount(c) > 0.004:
                r = recognize_field(trim_to_ink(c), "text")
                sub.detected_name = r.text[:200] or None
                sub.detected_name_confidence = round(r.confidence, 3)
                if not sub.student_name and r.text and r.confidence >= 0.85:
                    sub.student_name, sub.name_source = r.text[:200], "ocr"
        except Exception:
            log.exception("name OCR failed")
    sub.issues = issues
    db.flush()
    db.refresh(sub)
    recompute_totals(sub)
    sub.processed_at = utcnow()
    db.commit()
    return sub


def recompute_totals(sub: Submission) -> None:
    earned = 0.0
    possible = 0.0
    required = 0
    for a in sub.answers:
        possible += a.max_points or 0
        earned += a.points_awarded or 0
        if a.review_state == "required":
            required += 1
    sub.points_earned = round(earned, 2)
    sub.points_possible = round(possible, 2)
    if sub.status in ("finalized",):
        return
    if any(i.get("severity") == "error" for i in sub.issues or []) or required:
        sub.status = "needs_review"
    else:
        sub.status = "graded"


def regrade_submission(db: Session, sub: Submission, key: AnswerKey, assignment: Assignment) -> None:
    """Re-run grading on stored extracted answers (after the key changes).
    Teacher overrides are preserved."""
    settings = assignment_settings(assignment)
    qs = {q.id: q for q in key.questions}
    existing = {a.question_id for a in sub.answers}
    if set(qs) - existing:
        # new questions were added: full reprocess
        grade_submission(db, sub, key, assignment)
        return
    for a in sub.answers:
        q = qs.get(a.question_id)
        if q is None:
            db.delete(a)
            continue
        if a.review_state == "overridden":
            a.max_points = q.points
            if a.points_awarded is not None:
                a.points_awarded = min(a.points_awarded, q.points)
            continue
        level = a.confidence_level
        res = grade(_spec(q), a.extracted, "high" if level == "blank" else level, settings["unanswered_zero"])
        if a.review_state == "confirmed":
            # the teacher already verified this reading; only a grading problem can reopen it
            state, reasons = review_decision("high", 1.0, res, settings["review_medium"])
        else:
            state, reasons = review_decision(level, a.recognition_confidence or 0.0, res, settings["review_medium"],
                                             handwritten=a.extraction_method not in ("choice", "teacher"),
                                             review_wrong_handwriting=settings["review_wrong_handwriting"])
        if a.review_state == "confirmed" and state != "required":
            state = "confirmed"
        a.status, a.points_awarded, a.max_points = res.status, res.points, res.max_points
        a.grading_method, a.grading_reason, a.grading_confidence = res.method, res.reason, res.confidence
        a.review_state, a.review_reasons = state, reasons
    db.flush()
    db.refresh(sub)
    recompute_totals(sub)
    db.commit()


def audit(db: Session, user_id: Optional[str], action: str, assignment_id: Optional[str] = None,
          submission_id: Optional[str] = None, answer_id: Optional[str] = None,
          before: Optional[dict] = None, after: Optional[dict] = None) -> None:
    db.add(AuditLog(user_id=user_id, action=action, assignment_id=assignment_id, submission_id=submission_id,
                    answer_id=answer_id, before=before, after=after))


def get_or_create_student(db: Session, owner_id: str, name: str, class_name: Optional[str]) -> Student:
    s = db.scalar(select(Student).where(Student.owner_id == owner_id, Student.name == name, Student.class_name == class_name))
    if s:
        return s
    s = Student(owner_id=owner_id, name=name, class_name=class_name)
    db.add(s)
    db.flush()
    return s


def delete_document_files(doc: Document) -> None:
    storage.delete_rel(doc.stored_path)
    for p in doc.pages:
        storage.delete_rel(p.image_path)


def delete_submission_files(sub: Submission) -> None:
    for a in sub.answers:
        storage.delete_rel(a.crop_path)
