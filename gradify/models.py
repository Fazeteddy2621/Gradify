"""Database schema.

Ownership: every row that holds student information is reachable from an
Assignment, and every Assignment has an owner. API handlers always load the
assignment through `owner_id` so one teacher can never see another's data.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def new_id() -> str:
    return uuid.uuid4().hex


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200))
    password_hash: Mapped[str] = mapped_column(String(300))
    school: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class AuthSession(Base):
    __tablename__ = "auth_sessions"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    csrf_token: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime)


class Assignment(Base):
    __tablename__ = "assignments"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(300))
    class_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # draft -> key_ready -> grading -> finalized
    status: Mapped[str] = mapped_column(String(32), default="draft")
    settings: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    feedback_released: Mapped[bool] = mapped_column(Boolean, default=False)
    retention_days: Mapped[int] = mapped_column(Integer, default=365)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    answer_key: Mapped[Optional["AnswerKey"]] = relationship(back_populates="assignment", uselist=False, cascade="all, delete-orphan")
    submissions: Mapped[list["Submission"]] = relationship(back_populates="assignment", cascade="all, delete-orphan", passive_deletes=True, order_by="Submission.created_at")
    documents: Mapped[list["Document"]] = relationship(back_populates="assignment", cascade="all, delete-orphan", passive_deletes=True)


class Document(Base):
    """An uploaded file (answer key, blank worksheet, or batch of student work)."""
    __tablename__ = "documents"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    assignment_id: Mapped[Optional[str]] = mapped_column(ForeignKey("assignments.id", ondelete="CASCADE"), index=True, nullable=True)
    kind: Mapped[str] = mapped_column(String(32))  # key | submission
    original_filename: Mapped[str] = mapped_column(String(300))
    stored_path: Mapped[str] = mapped_column(String(500))
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    mime: Mapped[str] = mapped_column(String(100))
    size_bytes: Mapped[int] = mapped_column(Integer)
    page_count: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(32), default="uploaded")  # uploaded|processing|processed|failed
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    assignment: Mapped[Optional[Assignment]] = relationship(back_populates="documents")
    pages: Mapped[list["Page"]] = relationship(back_populates="document", cascade="all, delete-orphan", passive_deletes=True, order_by="Page.index")


class Page(Base):
    """A normalised page image derived from a Document."""
    __tablename__ = "pages"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    index: Mapped[int] = mapped_column(Integer)
    image_path: Mapped[str] = mapped_column(String(500))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    rotation_applied: Mapped[int] = mapped_column(Integer, default=0)
    skew_angle: Mapped[float] = mapped_column(Float, default=0.0)
    quality: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    document: Mapped[Document] = relationship(back_populates="pages")


class Layout(Base):
    """Layout memory: confirmed answer regions for a worksheet, reusable later."""
    __tablename__ = "layouts"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(300))
    document_id: Mapped[Optional[str]] = mapped_column(ForeignKey("documents.id", ondelete="SET NULL"), nullable=True)
    page_images: Mapped[list[str]] = mapped_column(JSON, default=list)
    page_sizes: Mapped[list[list[int]]] = mapped_column(JSON, default=list)
    regions: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # question number -> region
    name_region: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class AnswerKey(Base):
    __tablename__ = "answer_keys"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    assignment_id: Mapped[str] = mapped_column(ForeignKey("assignments.id", ondelete="CASCADE"), unique=True)
    source_document_id: Mapped[Optional[str]] = mapped_column(ForeignKey("documents.id", ondelete="SET NULL"), nullable=True)
    layout_id: Mapped[Optional[str]] = mapped_column(ForeignKey("layouts.id", ondelete="SET NULL"), nullable=True)
    name_region: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    # Page images that student work is aligned to (from the key document or a saved layout)
    template_pages: Mapped[list[str]] = mapped_column(JSON, default=list)
    template_has_answers: Mapped[bool] = mapped_column(Boolean, default=True)
    confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    confirmed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    detection_report: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    assignment: Mapped[Assignment] = relationship(back_populates="answer_key")
    questions: Mapped[list["Question"]] = relationship(back_populates="answer_key", cascade="all, delete-orphan", passive_deletes=True, order_by="Question.order")


class Question(Base):
    __tablename__ = "questions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    answer_key_id: Mapped[str] = mapped_column(ForeignKey("answer_keys.id", ondelete="CASCADE"), index=True)
    number: Mapped[str] = mapped_column(String(20))
    order: Mapped[int] = mapped_column(Integer, default=0)
    qtype: Mapped[str] = mapped_column(String(32), default="short_answer")
    correct_answer: Mapped[Any] = mapped_column(JSON, nullable=True)
    alternatives: Mapped[list[Any]] = mapped_column(JSON, default=list)
    options: Mapped[list[str]] = mapped_column(JSON, default=list)
    points: Mapped[float] = mapped_column(Float, default=1.0)
    grading_method: Mapped[str] = mapped_column(String(32), default="auto")
    tolerance: Mapped[float] = mapped_column(Float, default=0.0)
    tolerance_type: Mapped[str] = mapped_column(String(16), default="absolute")
    partial_credit: Mapped[bool] = mapped_column(Boolean, default=False)
    case_sensitive: Mapped[bool] = mapped_column(Boolean, default=False)
    accept_percent: Mapped[bool] = mapped_column(Boolean, default=False)
    always_review: Mapped[bool] = mapped_column(Boolean, default=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    region: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    detection_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    answer_key: Mapped[AnswerKey] = relationship(back_populates="questions")


class Student(Base):
    __tablename__ = "students"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    class_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    __table_args__ = (UniqueConstraint("owner_id", "name", "class_name"),)


class Submission(Base):
    __tablename__ = "submissions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    assignment_id: Mapped[str] = mapped_column(ForeignKey("assignments.id", ondelete="CASCADE"), index=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    student_id: Mapped[Optional[str]] = mapped_column(ForeignKey("students.id", ondelete="SET NULL"), nullable=True)
    student_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    detected_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    detected_name_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    name_source: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)  # teacher|filename|ocr
    page_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    page_map: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # template page idx -> {page_id, alignment}
    # queued|processing|needs_review|graded|finalized|failed
    status: Mapped[str] = mapped_column(String(32), default="queued")
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    issues: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    points_earned: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    points_possible: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    teacher_comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    finalized_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    processed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    assignment: Mapped[Assignment] = relationship(back_populates="submissions")
    answers: Mapped[list["Answer"]] = relationship(back_populates="submission", cascade="all, delete-orphan", passive_deletes=True)

    @property
    def percentage(self) -> Optional[float]:
        if self.points_possible:
            return round(100.0 * (self.points_earned or 0) / self.points_possible, 2)
        return None


class Answer(Base):
    """One student's response to one question: extraction + grading + review."""
    __tablename__ = "answers"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    submission_id: Mapped[str] = mapped_column(ForeignKey("submissions.id", ondelete="CASCADE"), index=True)
    question_id: Mapped[str] = mapped_column(ForeignKey("questions.id", ondelete="CASCADE"), index=True)
    # Extraction
    extracted: Mapped[Any] = mapped_column(JSON, nullable=True)  # value as read (str or list)
    extracted_display: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    recognition_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    confidence_level: Mapped[str] = mapped_column(String(16), default="low")  # high|medium|low|missing
    extraction_method: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    extraction_detail: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    crop_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    # Grading
    status: Mapped[str] = mapped_column(String(32), default="needs_review")  # correct|incorrect|partial|unanswered|needs_review
    points_awarded: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    max_points: Mapped[float] = mapped_column(Float, default=1.0)
    grading_method: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    grading_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    grading_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # Review
    review_state: Mapped[str] = mapped_column(String(32), default="auto")  # auto|flagged|required|confirmed|overridden
    review_reasons: Mapped[list[str]] = mapped_column(JSON, default=list)
    teacher_comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    submission: Mapped[Submission] = relationship(back_populates="answers")
    question: Mapped[Question] = relationship()


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[Optional[str]] = mapped_column(String(32), index=True, nullable=True)
    assignment_id: Mapped[Optional[str]] = mapped_column(String(32), index=True, nullable=True)
    submission_id: Mapped[Optional[str]] = mapped_column(String(32), index=True, nullable=True)
    answer_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    action: Mapped[str] = mapped_column(String(64))
    before: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    after: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(String(32), index=True)
    assignment_id: Mapped[Optional[str]] = mapped_column(String(32), index=True, nullable=True)
    kind: Mapped[str] = mapped_column(String(32))  # analyze_key | process_submissions
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued|running|done|failed
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)
