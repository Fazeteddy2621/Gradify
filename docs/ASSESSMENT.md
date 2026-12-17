# Gradify — Initial Assessment and Roadmap

## 1. Current architecture (as found)

The repository contained a single `README.md` (`# Gradify`) and one commit.
There was no frontend, backend, database, branding or grading code to preserve,
so Gradify is built from scratch. No existing design system exists; the UI
introduces a minimal, neutral teacher-focused style that can later be replaced
by official branding.

## 2. Existing functionality

None. Every feature below is new.

## 3. Recommended technologies (chosen)

| Concern | Choice | Why |
|---|---|---|
| Backend API | Python 3.11+ / FastAPI | Same language as the CV/ML stack; async-friendly; typed |
| Database | SQLAlchemy 2 + SQLite (default) | Zero-ops locally; switch to PostgreSQL with `GRADIFY_DATABASE_URL` |
| PDF → image | PyMuPDF | Fast, no external binary, renders at chosen DPI |
| Computer vision | OpenCV (headless) + NumPy | Deskew, page detection, registration (ORB + RANSAC), bubble detection |
| Printed OCR | Tesseract 5 (via `pytesseract`) | Free, local, CPU-only, per-word confidences |
| Handwriting | Pluggable recognizer interface | Tesseract by default; optional EasyOCR backend; optional local digit CNN (trained on public MNIST, never on student data) |
| Grading | Pure-Python engine (no ML) | Deterministic, testable, explainable |
| Exports | `csv`, `openpyxl` (Excel), `reportlab` (PDF) | All local, free |
| Frontend | Static HTML/CSS/ES-module JS served by FastAPI | No build step, one process to deploy |
| Background work | In-process worker thread + DB job table | No Redis/Celery needed; swappable later |

No generative-AI or paid API is used anywhere.

## 4. What needs to be developed

1. Accounts, sessions, ownership checks, secure storage, upload validation.
2. Document pipeline: load PDF/images → orientation → page boundary → deskew →
   enhancement → quality assessment.
3. Layout analysis of the answer-key/blank worksheet: question numbers, bubbles,
   checkboxes, blank lines, boxes, True/False words, multi-column ordering.
4. Template registration: align every student page to the confirmed template
   page (feature matching + homography), detect page order and missing pages.
5. Answer extraction per question type with recognition confidence.
6. Answer-key editor (teacher confirms regions, answers, points, rules).
7. Grading engine (exact, normalized, numeric/tolerance/fraction/percent,
   alternatives, partial credit, multi-select, matching, multi-blank, manual).
8. Review UI, overrides with audit trail, finalization gate.
9. Batch upload/splitting, processing queue, per-student results.
10. Analytics, exports (CSV/XLSX/PDF), student feedback reports, retention.
11. Synthetic evaluation dataset + harness that reports measured accuracy.

## 5. Technical limitations (honest)

* **Handwriting.** Tesseract is trained for print. Handwritten free text will
  frequently be misread; Gradify therefore marks handwriting results with low
  confidence and routes them to review. Best free upgrade: TrOCR
  (`microsoft/trocr-base-handwritten`, runs on CPU; its speed has not been measured here) — it needs
  `huggingface.co`, which this build environment cannot reach, so it is left as
  a drop-in backend for deployment.
* **Bubbles/checkboxes** are reliable with CV alone (they don't need OCR).
* **Arbitrary layouts.** Automatic layout detection is a proposal, not truth:
  the teacher confirms regions once per worksheet, then Gradify reuses them
  (layout memory) for every student copy via image registration.
* **Subjective answers** cannot be graded reliably without an LLM or a trained
  domain model; they are always routed to the teacher.
* **Student identification** uses OCR of the "Name" field; handwriting makes
  this unreliable, so the teacher can assign/rename students.
* **Accuracy claims** come only from the evaluation harness (synthetic data).
  Real-world accuracy must be measured on real, consented worksheets.

## 6. Roadmap

Phase 1 Foundation → Phase 2 Recognition → Phase 3 Grading → Phase 4 Review →
Phase 5 Batch → Phase 6 Analytics/Exports/Feedback → Phase 7 Evaluation.
See `docs/ARCHITECTURE.md` for the module layout and data flow.

**Status (2026-12-17):** all seven phases are implemented. Measured results are in `docs/EVALUATION.md`.
