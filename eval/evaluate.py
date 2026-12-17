"""Measure Gradify's recognition and grading pipeline on a held-out synthetic test set.

    python -m eval.evaluate --seeds 3            # writes eval/output/results.{json,md}

What is measured (all numbers come from running the real pipeline code):

* layout      – question detection on blank worksheets: recall/precision of question numbers,
                answer-element type and option count.
* key         – reading a filled-in answer key (what the teacher is asked to verify).
* extraction  – per student answer: was the response read exactly right; confidence level.
* grading     – does the grade from the read response equal the grade from the true response?
                Split into answers Gradify would auto-accept vs. ones it sends to the teacher.
                "Silent errors" (auto-accepted AND wrongly graded) are the key safety number.
* quality     – how often each kind of degraded page is flagged unusable.

Data split: the recognizer and thresholds were developed on synthetic seeds < 1000 (and on
public MNIST for digits). This script uses seeds from --start (default 1000) upwards, never
seen during development. The data is synthetic: printed worksheets rendered with open fonts,
"handwriting" drawn with handwriting-style fonts. Real handwriting is harder; these results
are an upper bound for handwriting and a reasonable estimate for bubbles/checkboxes.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from eval import synth
from gradify.grading.engine import QuestionSpec, grade, review_decision
from gradify.grading.normalize import normalize_text
from gradify.grading.numeric import numbers_equal, parse_number
from gradify.processing.align import align_page, features, warp_to_template
from gradify.processing.enhance import normalize_page
from gradify.processing.extract import apply_page_trust, extract_answer
from gradify.processing.layout import analyze_layout
from gradify.processing.quality import assess

LAYOUTS = ["mixed", "mc", "mc_beside", "short", "math", "tf", "matching"]
KINDS = ["clean", "scan", "photo", "photo_dim", "photo_blur", "rotated90", "rotated180", "lowres"]
CHOICE_STYLES = {"mc_inside", "mc_beside", "mc_check", "tf_bubble", "tf_words"}


def same_value(qtype: str, got: Any, truth: Any) -> bool:
    if truth in (None, "", []):
        return got in (None, "", []) or (isinstance(got, list) and not any(got))
    if qtype == "fill_blank":
        g = got if isinstance(got, list) else [got]
        t = truth if isinstance(truth, list) else [truth]
        return len(g) == len(t) and all(same_value("short_answer", a, b) for a, b in zip(g, t))
    if qtype == "numeric":
        a, b = parse_number(str(got)) if got is not None else None, parse_number(str(truth))
        return a is not None and b is not None and numbers_equal(a, b)[0]
    if isinstance(truth, list) or isinstance(got, list):
        return sorted(map(str, got if isinstance(got, list) else [got])) == sorted(map(str, truth if isinstance(truth, list) else [truth]))
    return normalize_text(str(got)) == normalize_text(str(truth))


def spec_for(q: synth.QSpec) -> QuestionSpec:
    return QuestionSpec(number=q.number, qtype=q.qtype, correct=q.correct, options=list(q.options),
                        partial_credit=q.qtype == "fill_blank")


def run_sheet(job: tuple[str, int, str]) -> dict[str, Any]:
    layout, seed, kind = job
    rng = random.Random(seed * 7919 + LAYOUTS.index(layout) * 31 + KINDS.index(kind))
    sheet = synth.make_sheet(rng, layout)
    blanks = synth.render_blank(sheet)
    tpl = [normalize_page(np.array(b.convert("RGB")), fix_orientation=False).gray for b in blanks]
    out: dict[str, Any] = {"layout": layout, "seed": seed, "kind": kind, "answers": [], "layout_eval": None, "key": [], "pages": []}

    # --- layout detection on the blank template (only once per sheet: kind == clean)
    detected: dict[str, dict] = {}
    for pi, g in enumerate(tpl):
        for d in analyze_layout(g, page_index=pi).questions:
            detected.setdefault(d["number"], d)
    if kind == "clean":
        gt = {q.number: q for q in sheet.questions}
        le = {"truth": len(gt), "found": len(detected), "matched": 0, "type_ok": 0, "options_ok": 0, "extra": 0}
        for num, d in detected.items():
            q = gt.get(num)
            if q is None:
                le["extra"] += 1
                continue
            le["matched"] += 1
            is_choice = q.style in CHOICE_STYLES  # bubbles, checkboxes or circled words (matching uses written letters)
            if (d["region"]["kind"] == "choice") == is_choice:
                le["type_ok"] += 1
            if not is_choice or len(d["options"]) == len(q.options):
                le["options_ok"] += 1
        out["layout_eval"] = le
        # --- reading a filled key
        key_pages = synth.fill_sheet(sheet, blanks, rng, synth.key_answers(sheet), None)
        for pi, p in enumerate(key_pages):
            g = normalize_page(synth.degrade(p, rng, "clean")).gray
            for q in sheet.questions:
                d = detected.get(q.number)
                if d is None or d["region"]["page"] != pi:
                    continue
                ex = extract_answer(g, d["region"], q.qtype, None)
                out["key"].append({"qtype": q.qtype, "ok": same_value(q.qtype, ex.value, q.correct), "level": ex.level})

    # --- student sheet
    answers = synth.random_answers(sheet, rng, p_correct=0.6, p_blank=0.08)
    pages = synth.fill_sheet(sheet, blanks, rng, answers, "Sam Lee")
    tfeat = [features(g) for g in tpl]
    aligned: dict[int, np.ndarray] = {}
    for p in pages:
        raw = synth.degrade(p, rng, kind)
        t0 = time.perf_counter()
        n = normalize_page(raw)
        qual = assess(raw, n, None, False)
        a = align_page(n.gray, tfeat)
        out["pages"].append({"quality": qual["level"], "aligned": a.H is not None, "seconds": time.perf_counter() - t0})
        if a.H is not None and a.template_index not in aligned:
            aligned[a.template_index] = (warp_to_template(n.gray, a.H, tpl[a.template_index].shape), qual, a.method)
    for q in sheet.questions:
        truth = answers.get(q.number)
        d = detected.get(q.number)
        rec = {"qtype": q.qtype, "style": q.style, "blank": truth in (None, "", [])}
        page = aligned.get(d["region"]["page"]) if d else None
        if d is None or page is None:
            rec.update(read_ok=False, level="missing", state="required", grade_ok=False, page_quality=None)
            out["answers"].append(rec)
            continue
        g, qual, method = page
        ex = extract_answer(g, d["region"], q.qtype, tpl[d["region"]["page"]],
                            multi=isinstance(q.correct, list))
        ex = apply_page_trust(ex, method, qual)  # same rule the grading pipeline applies
        spec = spec_for(q)
        level = ex.level
        got = grade(spec, ex.value, "high" if level == "blank" else level)
        want = grade(spec, truth, "high")
        state, _ = review_decision(level, ex.confidence, got, handwritten=ex.method != "choice")  # default settings
        rec.update(read_ok=same_value(q.qtype, ex.value, truth), level=ex.level, state=state, page_quality=qual["level"],
                   grade_ok=(got.status == want.status and got.points == want.points),
                   got=repr(ex.value), truth=repr(truth), conf=round(float(ex.confidence), 2))
        out["answers"].append(rec)
    return out


def _init_worker() -> None:
    import cv2

    cv2.setNumThreads(1)


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}%" if b else "—"


def summarize(results: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    S: dict[str, Any] = {}
    md: list[str] = []
    # layout
    le = [r["layout_eval"] for r in results if r["layout_eval"]]
    tot = Counter()
    for x in le:
        tot.update(x)
    S["layout"] = dict(tot)
    md += ["## Question detection (blank worksheets)", "",
           f"- Sheets: {len(le)}; questions in ground truth: {tot['truth']}",
           f"- Question numbers found (recall): {tot['matched']}/{tot['truth']} = {pct(tot['matched'], tot['truth'])}",
           f"- Spurious questions: {tot['extra']}",
           f"- Answer element type correct (choice vs. written): {pct(tot['type_ok'], tot['matched'])}",
           f"- Correct number of options/bubbles: {pct(tot['options_ok'], tot['matched'])}", ""]
    # key
    keys = [k for r in results for k in r["key"]]
    md += ["## Reading a filled-in answer key (teacher verifies before grading)", "", "| Type | Read exactly | n |", "|---|---|---|"]
    by = defaultdict(list)
    for k in keys:
        by[k["qtype"]].append(k)
    S["key"] = {}
    for t, ks in sorted(by.items()):
        ok = sum(k["ok"] for k in ks)
        S["key"][t] = {"ok": ok, "n": len(ks)}
        md.append(f"| {t} | {pct(ok, len(ks))} | {len(ks)} |")
    md.append("")

    # student answers by degradation
    def buckets(ans: list[dict]) -> dict[str, Any]:
        n = len(ans)
        auto = [a for a in ans if a["state"] == "auto"]
        flagged = [a for a in ans if a["state"] == "flagged"]
        required = n - len(auto) - len(flagged)
        unattended = auto + flagged  # could be finalized without the teacher acting on them
        silent = sum(1 for a in unattended if not a["grade_ok"])
        return {"answers": n, "read_ok": sum(a["read_ok"] for a in ans), "grade_ok": sum(a["grade_ok"] for a in ans),
                "auto": len(auto), "flagged": len(flagged), "required": required, "silent_errors": silent,
                "silent_errors_auto": sum(1 for a in auto if not a["grade_ok"]), "unattended": len(unattended)}

    md += ["## Student answers by page condition", "",
           "- **Read exactly**: the response was extracted exactly as written.",
           "- **Auto**: confident, no action needed. **Flagged**: graded and highlighted (medium confidence); it does not block "
           "finalizing unless *Require review of medium-confidence answers* is on. **Required**: the teacher must resolve it before finalizing.",
           "- **Silent errors**: auto or flagged answers whose grade differs from the grade of the true response. These are the "
           "errors that could reach a final grade if the teacher does not look. This is the safety metric.",
           "- **Grade correct if teacher resolves required items**: assumes every *required* answer is fixed by the teacher.", "",
           "| Condition | Answers | Read exactly | Auto | Flagged | Required | Silent errors | Grade correct if teacher resolves required items | Pages flagged unusable |",
           "|---|---|---|---|---|---|---|---|---|"]
    S["by_kind"] = {}
    for kind in KINDS:
        rs = [r for r in results if r["kind"] == kind]
        if not rs:
            continue
        ans = [a for r in rs for a in r["answers"]]
        pages = [p for r in rs for p in r["pages"]]
        b = buckets(ans)
        n = b["answers"]
        unusable = sum(p["quality"] == "unusable" for p in pages)
        b.update(pages=len(pages), pages_unusable=unusable,
                 mean_seconds_per_page=round(float(np.mean([p["seconds"] for p in pages])), 2) if pages else None)
        S["by_kind"][kind] = b
        md.append(f"| {kind} | {n} | {pct(b['read_ok'], n)} | {pct(b['auto'], n)} | {pct(b['flagged'], n)} | {pct(b['required'], n)} "
                  f"| {b['silent_errors']} ({pct(b['silent_errors'], n)}) | {pct(n - b['silent_errors'], n)} | {unusable}/{len(pages)} |")
    md.append("")

    usable = ["clean", "scan", "photo", "photo_dim", "rotated90", "rotated180"]
    md += ["## Student answers by question type (clean, scan, photo, dim photo, rotated)", "",
           "| Type | Answers | Read exactly | Auto | Flagged | Required | Silent errors |", "|---|---|---|---|---|---|---|"]
    S["by_type"] = {}
    bt = defaultdict(list)
    for r in results:
        if r["kind"] in usable:
            for a in r["answers"]:
                bt[a["qtype"]].append(a)
    for t, ans in sorted(bt.items()):
        b = buckets(ans)
        n = b["answers"]
        S["by_type"][t] = b
        md.append(f"| {t} | {n} | {pct(b['read_ok'], n)} | {pct(b['auto'], n)} | {pct(b['flagged'], n)} | {pct(b['required'], n)} "
                  f"| {b['silent_errors']} ({pct(b['silent_errors'], n)}) |")
    md.append("")
    S["silent_error_examples"] = [{"kind": r["kind"], "layout": r["layout"], **{k: a.get(k) for k in ("qtype", "style", "truth", "got", "conf", "level", "state")}}
                                  for r in results for a in r["answers"] if a["state"] in ("auto", "flagged") and not a["grade_ok"]]
    return S, "\n".join(md)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--layouts", default=",".join(LAYOUTS))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    jobs = [(l, s, k) for l in args.layouts.split(",") for s in range(args.start, args.start + args.seeds) for k in args.kinds.split(",")]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init_worker) as ex:
        results = list(ex.map(run_sheet, jobs))
    S, md = summarize(results)
    S["meta"] = {"sheets": len(jobs), "seeds": [args.start, args.start + args.seeds - 1], "seconds": round(time.time() - t0, 1)}
    out = Path(__file__).parent / "output"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(S, indent=2))
    header = (f"# Gradify evaluation (synthetic, held-out seeds {args.start}–{args.start + args.seeds - 1})\n\n"
              f"{len(jobs)} student sheets ({len(args.layouts.split(','))} layouts × {args.seeds} seeds × "
              f"{len(args.kinds.split(','))} page conditions). Generated by `python -m eval.evaluate`.\n\n")
    (out / "results.md").write_text(header + md)
    print(header + md)


if __name__ == "__main__":
    main()
