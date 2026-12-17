# Architecture

Gradify is one Python service: a FastAPI app with background worker threads, a SQL database and a file store, plus a static frontend in plain JavaScript modules (no build step). All recognition runs in-process on the CPU.

```
browser (gradify/web)  ──HTTPS/JSON──▶  FastAPI (gradify/api)
                                           │
                                           ├── services/pipeline.py   orchestration
                                           ├── services/jobs.py       DB-backed job queue + worker threads
                                           ├── services/analytics.py  class statistics
                                           ├── services/exports.py    CSV / Excel / PDF
                                           └── services/retention.py  scheduled document purge
                                                    │
                      processing/ (computer vision & OCR)     grading/ (pure Python, no I/O)
                      documents → enhance → quality →         normalize · numeric · engine
                      layout → align → extract ← ocr/digits
                                                    │
                                   SQLAlchemy models (gradify/models.py) + files (gradify/storage.py)
```

## Processing pipeline

1. **Upload** (`storage.store_upload`): checks size, extension and file signature ("magic bytes"), stores under a random name with mode 0600, and records a SHA-256 hash so duplicates are detected.
2. **Load** (`processing/documents.py`): renders PDFs at 200 DPI with PyMuPDF (page-count and pixel limits apply) and decodes images with their EXIF rotation applied.
3. **Normalize** (`processing/enhance.py`): finds the paper outline and corrects perspective → width 1700 px → Tesseract orientation detection (0/90/180/270) → projection-profile deskew → lighting flattening, CLAHE contrast and denoising.
4. **Quality** (`processing/quality.py`): resolution, sharpness (Laplacian variance at ink edges), brightness, lighting unevenness, glare, cut-off edges and blank pages. Each page gets a level: `good`, `warning` or `unusable`, with teacher-readable messages.
5. **Layout** (answer key only, `processing/layout.py`): Tesseract word boxes and morphology find question numbers, bubbles and checkboxes (contour circularity plus an isolation test), answer lines, boxes, circled True/False words and columns. Each question gets a *region* with normalized coordinates: either `choice` (with options) or `text` (with one or more blanks). Teachers can edit every region.
6. **Align** (student pages, `processing/align.py`): ORB features + RANSAC homography match each student page to a key page. This also detects page order, splits whole-class PDFs (a new student starts when the key's page 1 appears again) and finds missing pages.
7. **Extract** (`processing/extract.py`):
   - *choice:* fill ratio of each option compared with the same option on the blank template. Ambiguous or light marks lower the confidence.
   - *text:* removes printed lines (keeping strokes that cross them) and subtracts the template's printed ink. If no pen stroke is found the answer is blank; otherwise the recognizers run.
   - *page trust:* `apply_page_trust` lowers confidence on blurry, low-resolution or approximately aligned pages.
8. **Recognize** (`processing/ocr.py`, `processing/digits.py`, `processing/trocr.py`): each answer kind uses the engines measured to help it.
   - **Numbers:** a local digit classifier (NumPy HOG features → PCA → k-nearest neighbours, trained on public MNIST) plus Tesseract with a digit whitelist.
   - **Words, letters, True/False:** TrOCR-small (Microsoft's transformer handwriting model; ONNX Runtime, quantized, one thread, decoding constrained to the allowed characters) plus Tesseract. Its confidence is the lowest token probability in the reading.

   When engines agree, confidence rises; when they disagree, it is capped at *low* and the teacher sees the reading.
9. **Grade** (`grading/engine.py`): deterministic rules for each question type. Numeric parsing (`grading/numeric.py`) handles integers, decimals, thousands separators, fractions, mixed numbers, percentages, `x = 5` and safe arithmetic (via the AST, never `eval`), with absolute or relative tolerance.
10. **Review decision** (`engine.review_decision`):
    - `required`: low or unreadable recognition; medium-confidence handwriting; handwriting graded wrong (setting, on by default); subjective questions; a missing key answer.
    - `flagged`: medium-confidence bubble marks.
    - `auto`: everything else.

    Finalizing is blocked while any answer is `required`.

Teacher actions (confirm, edit reading → regrade, override points, unreadable, reset) each write an `AuditLog` row with before and after values. Editing a confirmed key regrades every submission but keeps teacher overrides.

## Data model

`User` → `Assignment` → `AnswerKey` → `Question`; `Assignment` → `Document` → `Page`; `Assignment` → `Submission` → `Answer`; plus `Student`, `Layout` (layout memory), `Job`, `AuthSession`, `AuditLog`. Deleting an assignment cascades in the database and removes its files from disk.

## Jobs

`jobs.enqueue` writes a `Job` row, and worker threads claim jobs atomically. Progress and errors are stored on the job and shown in the UI. When the app starts, jobs left `running` by a crash are re-queued. Tesseract runs single-threaded per call (`OMP_THREAD_LIMIT=1`); parallelism comes from running several jobs at once. This avoids heavy CPU oversubscription.

## Security

- **Passwords:** scrypt hashes; a minimum of 10 characters; sign-in throttling.
- **Sessions:** random tokens stored only as SHA-256 hashes, in HttpOnly, SameSite=Lax cookies (Secure behind HTTPS). Every state-changing request needs an `X-CSRF-Token` header.
- **Access control:** every object is loaded through owner-checked dependencies (`api/deps.py`). Other teachers' objects return 404.
- **Browser headers:** strict Content-Security-Policy (no inline script or style), `X-Frame-Options: DENY` and `nosniff`.
- **Files:** stored paths are resolved and checked to stay inside the data directory. Decompression-bomb and page-count limits apply.
- **Exports:** CSV cells that start with `= + - @` are escaped to prevent spreadsheet formula injection.
- **Retention:** uploaded documents are purged after the assignment's retention period (grades are kept). Teachers can delete their account and all its data.
