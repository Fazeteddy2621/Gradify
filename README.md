# Gradify

Gradify grades worksheets automatically for teachers. You upload a blank or filled-in answer key and then student work as scans, phone photos or PDFs. Gradify finds the questions, reads each student's answers, grades the ones it can read confidently and sends everything else to the teacher. Nothing is finalized until the teacher says so.

All recognition runs locally: OpenCV for page analysis, Tesseract OCR, a small digit classifier in NumPy, and Microsoft's TrOCR handwriting model run with ONNX Runtime. Gradify calls no generative-AI or other paid API, and it runs on a CPU.

```
Dashboard → Create assignment → Answer key → Student work → Review → Results & export
```

## What it does

| Area | Details |
|---|---|
| **Upload** | PDF (multi-page), JPG and PNG; whole-class PDFs are split into students automatically; duplicate uploads are detected |
| **Page cleanup** | Finds the paper in a photo and corrects perspective, rotation (90°/180°) and skew; flattens uneven lighting; boosts contrast; removes noise |
| **Quality checks** | Blur, darkness, glare, cut-off pages, low resolution, blank pages and missing pages. Unusable pages are flagged and never graded silently |
| **Layout detection** | Question numbers (also in multi-column layouts), bubbles, checkboxes, circled True/False words, answer lines, boxes and fill-in blanks. The teacher can redraw any region in the key editor |
| **Layout memory** | Remembers a confirmed worksheet layout and reuses it when the same worksheet is uploaded again |
| **Question types** | Multiple choice (single or multiple answers), true/false, short answer, numeric (fractions, decimals, negatives, percentages, expressions, tolerances), fill in the blank (multiple blanks), matching, and written responses graded by the teacher |
| **Answer key** | Upload a filled key (its answers are read for you to verify), upload a blank worksheet and type the answers, enter questions manually, or copy a key from another assignment. Supports alternative answers, points, partial credit and grading rules. **Grading only starts after the teacher confirms the key** |
| **Grading engine** | Deterministic Python: exact, normalized text, numeric with tolerance, and alternatives. Similar-looking words never earn credit |
| **Confidence** | Each answer gets a recognition confidence (high/medium/low/unreadable/blank), kept separate from whether it is correct. Low confidence → *review required*; medium → highlighted |
| **Review** | Original crop, the reading, the correct answer, points, reasons and confidence. Teachers can confirm, fix the reading (and regrade), override points, mark unreadable and comment. All changes are audit-logged |
| **Finalize** | Blocked while any answer needs review or a student has no name |
| **Batch** | Background job queue; failed documents stay visible with the reason; jobs interrupted by a crash are recovered on restart |
| **Analytics** | Average, median, high, low, standard deviation, score distribution, points earned per question, most missed and common wrong answers, all computed from the stored grades |
| **Exports** | Gradebook (Excel), grades and question analysis (CSV), class report and per-student report (PDF) |
| **Student feedback** | Off by default. Only for finalized grades, and only after the teacher releases it. Gradify never sends anything to students |
| **Security & privacy** | scrypt passwords, HttpOnly session cookies, CSRF protection, per-teacher access control, upload type/size/page limits, strict CSP, document retention with automatic purge, and assignment/account deletion. Student work is never used for training |

## Setup

Requires Python 3.11+ and Tesseract 5.

```bash
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng tesseract-ocr-osd   # macOS: brew install tesseract
pip install -r requirements.txt
python -m eval.train_digits          # one-time: trains the local digit recognizer on public MNIST (~1 min)
python -m gradify.processing.trocr --download small   # one-time: TrOCR handwriting model (~63 MB, MIT license)
uvicorn gradify.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and create an account. Both models are optional but recommended. Without the digit model (`models/digits_knn.npz`), handwritten numbers are read by Tesseract alone. Without TrOCR (`models/trocr-small-handwritten/`), handwritten words and letters are read by Tesseract alone. Both fallbacks are noticeably less accurate and send more answers to review (see the evaluation).

### Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `GRADIFY_DATA_DIR` | `./data` | Uploaded files, page images, database |
| `GRADIFY_DATABASE_URL` | SQLite in data dir | Any SQLAlchemy URL (e.g. PostgreSQL) |
| `GRADIFY_SECURE_COOKIES` | `0` | Set to `1` when serving over HTTPS (required in production) |
| `GRADIFY_ALLOW_REGISTRATION` | `1` | Set to `0` to stop new sign-ups |
| `GRADIFY_MAX_UPLOAD_MB` / `GRADIFY_MAX_PAGES` | `40` / `200` | Upload limits |
| `GRADIFY_RETENTION_DAYS` | `365` | Default for deleting uploaded documents (grades are kept) |
| `GRADIFY_WORKER_THREADS` | `1` | Parallel grading jobs; with PostgreSQL, raise this to about the number of CPU cores |
| `GRADIFY_HANDWRITING_BACKENDS` | `digits,trocr,tesseract` | Recognizers to combine (each one is used only if its model is present). `easyocr` is supported if installed |

In production, put Gradify behind a TLS reverse proxy (nginx or Caddy), set `GRADIFY_SECURE_COOKIES=1` and back up the data directory.

## Tests and evaluation

```bash
pytest -q                          # grading engine, API workflow, auth and access control
eval/fetch_fonts.sh                # open-licensed fonts used only to render synthetic test sheets
python -m eval.evaluate --seeds 5  # full held-out evaluation → eval/output/results.md
python -m eval.bench_numbers       # handwritten-number recognizer comparison
```

The current measured results are in [docs/EVALUATION.md](docs/EVALUATION.md). Read the caveats there before quoting any number.

## Paid infrastructure

**Nothing is required.** Everything runs on one CPU machine. Optional upgrades:

- **Handwriting:** TrOCR-small is included and runs on the CPU, at about 0.3 s per handwritten word. Its one-time download comes from huggingface.co and its file server (us.aws.cdn.hf.co). Larger handwriting models would need a GPU to be fast enough.
- **Scale:** PostgreSQL plus more worker processes, or a separate worker machine, for many concurrent schools.

## Documentation

- [docs/ASSESSMENT.md](docs/ASSESSMENT.md): initial assessment, technology choices, limitations and roadmap
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the pieces fit together
- [docs/EVALUATION.md](docs/EVALUATION.md): measured accuracy and what it means
