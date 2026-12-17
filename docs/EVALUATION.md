# Evaluation

Every number below comes from running Gradify's own pipeline code (`python -m eval.evaluate --seeds 5`, `python -m eval.bench_numbers`). The results were last regenerated on 2026-12-17.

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
| fill_blank | 80.0% | 5 |
| matching | 80.0% | 20 |
| multiple_choice | 100.0% | 120 |
| numeric | 67.1% | 85 |
| short_answer | 60.0% | 40 |
| true_false | 100.0% | 60 |

## Student answers by page condition

- **Read exactly**: the response was extracted exactly as written.
- **Auto**: confident, no action needed. **Flagged**: graded and highlighted (medium confidence); it does not block finalizing unless *Require review of medium-confidence answers* is on. **Required**: the teacher must resolve it before finalizing.
- **Silent errors**: auto or flagged answers whose grade differs from the grade of the true response. These are the errors that could reach a final grade if the teacher does not look. This is the safety metric.
- **Grade correct if teacher resolves required items**: assumes every *required* answer is fixed by the teacher.

| Condition | Answers | Read exactly | Auto | Flagged | Required | Silent errors | Grade correct if teacher resolves required items | Pages flagged unusable |
|---|---|---|---|---|---|---|---|---|
| clean | 330 | 84.5% | 68.2% | 0.0% | 31.8% | 0 (0.0%) | 100.0% | 0/41 |
| scan | 330 | 84.5% | 69.1% | 0.0% | 30.9% | 0 (0.0%) | 100.0% | 0/44 |
| photo | 330 | 87.3% | 68.2% | 0.0% | 31.8% | 0 (0.0%) | 100.0% | 0/42 |
| photo_dim | 330 | 83.3% | 69.4% | 0.0% | 30.6% | 1 (0.3%) | 99.7% | 0/41 |
| photo_blur | 330 | 49.7% | 0.0% | 23.9% | 76.1% | 0 (0.0%) | 100.0% | 18/43 |
| rotated90 | 330 | 85.5% | 67.3% | 0.3% | 32.4% | 1 (0.3%) | 99.7% | 0/43 |
| rotated180 | 330 | 82.7% | 68.8% | 0.6% | 30.6% | 2 (0.6%) | 99.4% | 0/42 |
| lowres | 330 | 81.8% | 0.0% | 0.0% | 100.0% | 0 (0.0%) | 100.0% | 41/41 |

## Student answers by question type (clean, scan, photo, dim photo, rotated)

| Type | Answers | Read exactly | Auto | Flagged | Required | Silent errors |
|---|---|---|---|---|---|---|
| fill_blank | 30 | 63.3% | 20.0% | 0.0% | 80.0% | 0 (0.0%) |
| matching | 120 | 66.7% | 27.5% | 0.0% | 72.5% | 0 (0.0%) |
| multiple_choice | 720 | 99.7% | 99.4% | 0.4% | 0.1% | 0 (0.0%) |
| numeric | 510 | 67.5% | 30.4% | 0.0% | 69.6% | 4 (0.8%) |
| short_answer | 240 | 65.0% | 36.2% | 0.0% | 63.8% | 0 (0.0%) |
| true_false | 360 | 99.7% | 99.7% | 0.0% | 0.3% | 0 (0.0%) |

## Handwritten number recognizers (`python -m eval.bench_numbers`)

120 handwritten-style numbers (6 fonts × 20 values, including negatives, decimals and fractions):

| Recognizer | Read exactly | Wrong but high confidence |
|---|---|---|
| Tesseract alone | 50.8% | 6.7% |
| Local digit classifier alone (HOG + kNN, MNIST) | 77.5% | 0.0% |
| Combined (what Gradify uses) | 82.5% | 2.5% |

## Speed

Each page takes about 2.2 s on one CPU core (normalize, quality checks, alignment, all answers). The key's layout detection adds about 2 s per key page, once per assignment. A class of 30 two-page worksheets takes about 2 minutes on one core, and less with `GRADIFY_WORKER_THREADS` > 1.

## What these results mean for teachers

- **Multiple choice and true/false (bubbles, checkboxes, circled words):** reliable. About 99.5% are accepted automatically, with no silent errors in this test.
- **Handwritten answers:** handwriting that matches the key is accepted automatically. Most other handwriting goes to the review screen: about 64–80% of short-answer, matching and fill-in answers, and about 70% of numeric answers. Each item there shows the crop, the reading and a one-click confirm. For mostly handwritten worksheets, expect to review a large share of answers. Gradify still saves time on layout, totals, finalization and exports, but it does not replace reading the handwriting.
- **Blurred or low-resolution photos:** flagged on upload (all 41 low-resolution pages and 18 of 43 blurred pages were marked unusable, and the rest got a warning). On these pages, Gradify never auto-accepts handwriting.
- **Answer-key reading:** bubbles are read perfectly. Handwritten key answers are read correctly 60–80% of the time, which is why the teacher must check and confirm the key before grading starts.

## Known limitations

- Faint, small handwriting (a thin "1") on dim or rotated photos can be read as blank. That is 4 of 990 answers in those conditions.
- Decimal points in handwriting are sometimes missed ("4.75" → "475"). Rule 2 sends these to the teacher, because they grade as wrong.
- Handwritten words are read with Tesseract, which is not designed for handwriting. A dedicated handwriting model (TrOCR or PaddleOCR) would raise the share of handwriting that is accepted automatically. It cannot be downloaded in the environment where this was built; the recognizer interface is ready for it.
- Student names are read from the name field with the same handwriting OCR. Expect to correct many names, or name the files after the students.

## History of measured changes (same held-out set, 2,640 answers)

| Run | Change | Silent errors |
|---|---|---|
| 1 | Baseline: only low-confidence answers and unusable pages required review | 32 (counting only *auto* answers; flagged answers were not counted yet) |
| 2 | Page-trust rule for blurry and low-resolution pages; medium-confidence handwriting must be reviewed | 20 (auto + flagged) |
| 3 | Pen-stroke blank check (a small "1" is no longer "blank"); handwriting graded wrong must be confirmed | **4** (auto + flagged) |
