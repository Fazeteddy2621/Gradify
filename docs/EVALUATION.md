# Evaluation

Every number below comes from running Gradify's own pipeline code (`python -m eval.evaluate --seeds 5`, `python -m eval.bench_numbers`). The results were last regenerated on 2026-12-17, with TrOCR-small enabled.

## Read this first: what the numbers can and cannot tell you

- **The data is synthetic.** Worksheets are rendered by `eval/synth.py` in 7 layouts (mixed, multiple choice with bubbles inside or beside the letters, short answer, math, true/false, matching). Each sheet is then degraded as a clean render, scan (rotation and noise), phone photo (perspective, background, uneven light, JPEG), dim photo, blurred photo, photo rotated 90° or 180°, or low resolution.
- **"Handwriting" is drawn with six handwriting-style fonts** (SIL Open Font License), each with random size, slant, position and ink. Real children's handwriting is messier and more varied. **The handwriting numbers are an optimistic upper bound. Real handwriting will be read correctly less often**, and more of it will go to the teacher. The bubble and checkbox results should transfer well, because filled marks are much less variable.
- **No real student work was used for development or evaluation.** Before quoting accuracy to schools, run Gradify on a set of real, consented, de-identified worksheets with known answers.
- **Held-out split:** development and tuning used synthetic seeds below 1000 and MNIST for digits. This evaluation uses seeds 1000–1004, which were never used during development. The digit model was trained on MNIST's training set and scored 98.16% on MNIST's separate test set. The fonts used to render test sheets were never used for training.

## Safety: errors that could reach a final grade without the teacher looking

A *silent error* is an answer Gradify marked **auto** or **flagged** whose grade differs from the grade the student's true answer deserves. **Required** answers block finalizing until the teacher resolves them.

| | Answers | Silent errors |
|---|---|---|
| Clean, scanned and photographed pages (clean, scan, photo) | 990 | **0** |
| Dim and rotated photos | 990 | 4 (0.4%) |
| Blurred and low-resolution photos | 660 | 0. Unreliable pages are distrusted; everything goes to the teacher |

All 4 remaining silent errors were faint handwritten numbers ("1", "5", "15") on dim or rotated photos that were read as **blank**. They were graded *unanswered* without review. This is a known limitation (see below).

The three review rules that produced this (each one was measured; see *History*):

1. Handwriting read with medium confidence must be reviewed.
2. Handwriting that grades as **incorrect** must be confirmed. A misreading rarely turns into exactly the right answer, but easily into a wrong one. You can turn this off per assignment.
3. On blurry or low-resolution pages, handwriting and "blank" readings are distrusted, and bubble marks are capped at medium confidence.

## Question detection (blank worksheets)

- Sheets: 35; questions in ground truth: 330
- Question numbers found (recall): 330/330 = 100.0%
- Spurious questions: 0
- Answer element type correct (choice vs. written): 100.0%
- Correct number of options/bubbles: 100.0%

## Reading a filled-in answer key (teacher verifies before grading)

| Type | Read exactly | n |
|---|---|---|
| fill_blank | 100.0% | 5 |
| matching | 80.0% | 20 |
| multiple_choice | 100.0% | 120 |
| numeric | 67.1% | 85 |
| short_answer | 75.0% | 40 |
| true_false | 100.0% | 60 |

## Student answers by page condition

- **Read exactly**: the response was extracted exactly as written.
- **Auto**: confident, no action needed. **Flagged**: graded and highlighted (medium confidence); it does not block finalizing unless *Require review of medium-confidence answers* is on. **Required**: the teacher must resolve it before finalizing.
- **Silent errors**: auto or flagged answers whose grade differs from the grade of the true response. These are the errors that could reach a final grade if the teacher does not look. This is the safety metric.
- **Grade correct if teacher resolves required items**: assumes every *required* answer is fixed by the teacher.

| Condition | Answers | Read exactly | Auto | Flagged | Required | Silent errors | Grade correct if teacher resolves required items | Pages flagged unusable |
|---|---|---|---|---|---|---|---|---|
| clean | 330 | 88.8% | 69.1% | 0.0% | 30.9% | 0 (0.0%) | 100.0% | 0/41 |
| scan | 330 | 87.6% | 71.5% | 0.0% | 28.5% | 0 (0.0%) | 100.0% | 0/44 |
| photo | 330 | 89.4% | 70.3% | 0.0% | 29.7% | 0 (0.0%) | 100.0% | 0/42 |
| photo_dim | 330 | 84.8% | 68.8% | 0.0% | 31.2% | 1 (0.3%) | 99.7% | 0/41 |
| photo_blur | 330 | 49.4% | 0.0% | 23.9% | 76.1% | 0 (0.0%) | 100.0% | 18/43 |
| rotated90 | 330 | 87.0% | 68.8% | 0.3% | 30.9% | 1 (0.3%) | 99.7% | 0/43 |
| rotated180 | 330 | 84.5% | 70.0% | 0.6% | 29.4% | 2 (0.6%) | 99.4% | 0/42 |
| lowres | 330 | 84.5% | 0.0% | 0.0% | 100.0% | 0 (0.0%) | 100.0% | 41/41 |

## Student answers by question type (clean, scan, photo, dim photo, rotated)

| Type | Answers | Read exactly | Auto | Flagged | Required | Silent errors |
|---|---|---|---|---|---|---|
| fill_blank | 30 | 86.7% | 36.7% | 0.0% | 63.3% | 0 (0.0%) |
| matching | 120 | 71.7% | 35.8% | 0.0% | 64.2% | 0 (0.0%) |
| multiple_choice | 720 | 99.7% | 99.4% | 0.4% | 0.1% | 0 (0.0%) |
| numeric | 510 | 67.5% | 30.4% | 0.0% | 69.6% | 4 (0.8%) |
| short_answer | 240 | 79.2% | 40.4% | 0.0% | 59.6% | 0 (0.0%) |
| true_false | 360 | 99.7% | 99.7% | 0.0% | 0.3% | 0 (0.0%) |

## Handwritten number recognizers (`python -m eval.bench_numbers`)

120 handwritten-style numbers (6 fonts × 20 values, including negatives, decimals and fractions):

| Recognizer | Read exactly | Wrong but high confidence |
|---|---|---|
| Tesseract alone | 50.8% | 6.7% |
| Local digit classifier alone (HOG + kNN, MNIST) | 77.5% | 0.0% |
| Combined (what Gradify uses) | 82.5% | 2.5% |

## Handwriting recognizers compared (development data)

369 handwritten answers were cut out of the pipeline exactly as it prepares them (after form-line removal and template subtraction), from development seeds 0–5 only (clean scans and photos):

| Engine | Words: read exactly / confidently wrong | Letters: read exactly | Numbers: read exactly / confidently wrong | Time per answer |
|---|---|---|---|---|
| Tesseract | 59.2% / 5.0% | 56.2% | 40.3% / 7.5% | 0.17 s |
| Digit model (HOG + kNN) | — | — | 65.7% / 6.5% | 0.005 s |
| **TrOCR-small** (ONNX, quantized) | **74.2% / 0.0%** | 58.3% | 57.2% / 4.0% | 0.32 s |
| TrOCR-base (ONNX, quantized) | 4.2% | 0% | 4.0% | 1.43 s |

"Confidently wrong" means wrong with confidence ≥ 0.85.

Combining the engines (simulated on the same data):

| Combination | Words: read / conf. wrong | Letters: read / conf. wrong | Numbers: read / conf. wrong |
|---|---|---|---|
| Before TrOCR (Tesseract + digit model) | 59.2% / 6 | 56.2% / 0 | 64.7% / 4 |
| + TrOCR for every kind | 74.2% / 0 | 60.4% / 0 | 65.7% / **11** |

Decisions:
- **TrOCR-small reads words and letters.** For numbers it added confident errors without improving accuracy, so numbers stay with the digit model and Tesseract.
- **TrOCR-base is not used.** The published quantized ONNX conversion produced unusable output (stray tokens, repeated text) and was 4.5× slower. A full-precision export with PyTorch might work, but would need a GPU-class budget to be practical.

## Speed

These are end-to-end times on one CPU core, from page cleanup and quality checks through alignment and reading every answer (photographed worksheets, 12 sheets):

| Worksheet | Seconds per page |
|---|---|
| Multiple choice (bubbles) | 1.0 |
| Mixed | 2.2 |
| Math (handwritten numbers) | 2.8 |
| Short answer (handwritten words) | 4.1 |

TrOCR takes about 0.3 s per handwritten word or letter. Detecting the key's layout adds about 2 s per key page, once per assignment. A class of 30 two-page mixed worksheets takes about 2–3 minutes on one core. Run more jobs in parallel with `GRADIFY_WORKER_THREADS`.

## What these results mean for teachers

- **Multiple choice and true/false (bubbles, checkboxes, circled words):** reliable. About 99.5% are accepted automatically, with no silent errors in this test.
- **Handwritten answers:** handwriting that matches the key is accepted automatically. Most other handwriting goes to the review screen: about 60–64% of short-answer, matching and fill-in answers, and about 70% of numeric answers. Most of these are answers that graded as wrong and need a one-click confirmation. Each item there shows the crop, the reading and a one-click confirm. For mostly handwritten worksheets, expect to review a large share of answers. Gradify still saves time on layout, totals, finalization and exports, but it does not replace reading the handwriting.
- **Blurred or low-resolution photos:** flagged on upload (all 41 low-resolution pages and 18 of 43 blurred pages were marked unusable, and the rest got a warning). On these pages, Gradify never auto-accepts handwriting.
- **Answer-key reading:** bubbles are read perfectly. Handwritten key answers are read correctly 67–100% of the time, depending on the type (words 75%, numbers 67%), which is why the teacher must check and confirm the key before grading starts.

## Known limitations

- Faint, small handwriting (a thin "1") on dim or rotated photos can be read as blank. That is 4 of 990 answers in those conditions.
- Decimal points in handwriting are sometimes missed ("4.75" → "475"). Rule 2 sends these to the teacher, because they grade as wrong.
- Even with TrOCR, about 60% of handwritten short answers still go to the teacher. That's mostly by design: answers that grade as wrong are always confirmed.
- Student names are read from the name field with TrOCR; names were not measured. Expect to correct some names, or name the files after the students.

## History of measured changes (same held-out set, 2,640 answers)

| Run | Change | Silent errors |
|---|---|---|
| 1 | Baseline: only low-confidence answers and unusable pages required review | 32 (counting only *auto* answers; flagged answers were not counted yet) |
| 2 | Page-trust rule for blurry and low-resolution pages; medium-confidence handwriting must be reviewed | 20 (auto + flagged) |
| 3 | Pen-stroke blank check (a small "1" is no longer "blank"); handwriting graded wrong must be confirmed | **4** (auto + flagged) |
| 4 | TrOCR-small for handwritten words and letters | 4 (unchanged; all 4 are numbers read as blank). Reading accuracy rose for short answers (65.0% → 79.2%), fill in the blank (63.3% → 86.7%) and matching (66.7% → 71.7%), and auto-acceptance for those types went up |
