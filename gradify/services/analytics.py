"""Class analytics, computed only from stored grading results."""
from __future__ import annotations

import statistics
from collections import Counter
from typing import Any

from ..models import Assignment, Submission


def _included(a: Assignment, finalized_only: bool) -> list[Submission]:
    ok = ("finalized",) if finalized_only else ("finalized", "graded", "needs_review")
    return [s for s in a.submissions if s.status in ok and s.points_possible]


def compute(a: Assignment, finalized_only: bool = False) -> dict[str, Any]:
    subs = _included(a, finalized_only)
    key = a.answer_key
    questions = list(key.questions) if key else []
    pct = [s.percentage or 0.0 for s in subs]
    provisional = sum(1 for s in subs if s.status != "finalized")
    summary: dict[str, Any] = {
        "submissions": len(subs), "provisional": provisional,
        "total_uploaded": len(a.submissions),
        "failed": sum(1 for s in a.submissions if s.status == "failed"),
        "average": round(statistics.mean(pct), 1) if pct else None,
        "median": round(statistics.median(pct), 1) if pct else None,
        "highest": round(max(pct), 1) if pct else None,
        "lowest": round(min(pct), 1) if pct else None,
        "std_dev": round(statistics.pstdev(pct), 1) if len(pct) > 1 else None,
        "points_possible": subs[0].points_possible if subs else (round(sum(q.points for q in questions), 2) if questions else None),
    }
    bins = [("90-100", 90, 101), ("80-89", 80, 90), ("70-79", 70, 80), ("60-69", 60, 70), ("Below 60", -1, 60)]
    summary["distribution"] = [{"label": l, "count": sum(1 for p in pct if lo <= p < hi)} for l, lo, hi in bins]

    by_q: dict[str, dict[str, Any]] = {}
    for q in questions:
        by_q[q.id] = {"question_id": q.id, "number": q.number, "qtype": q.qtype, "points": q.points,
                      "correct_answer": q.correct_answer, "notes": q.notes, "responses": 0, "correct": 0, "partial": 0,
                      "incorrect": 0, "unanswered": 0, "needs_review": 0, "earned": 0.0, "possible": 0.0,
                      "_wrong": Counter()}
    for s in subs:
        for ans in s.answers:
            d = by_q.get(ans.question_id)
            if d is None:
                continue
            d["responses"] += 1
            st = ans.status if ans.status in ("correct", "partial", "incorrect", "unanswered") else "needs_review"
            d[st] += 1
            if ans.points_awarded is not None:
                d["earned"] += ans.points_awarded
                d["possible"] += ans.max_points
            if st in ("incorrect", "partial") and ans.extracted not in (None, "", []):
                v = ", ".join(map(str, ans.extracted)) if isinstance(ans.extracted, list) else str(ans.extracted)
                d["_wrong"][v.strip()[:60]] += 1
    qstats = []
    for q in questions:
        d = by_q[q.id]
        d["accuracy"] = round(100 * d["earned"] / d["possible"], 1) if d["possible"] else None
        d["common_wrong_answers"] = [{"answer": k, "count": c} for k, c in d.pop("_wrong").most_common(3)]
        d["earned"] = round(d["earned"], 2)
        d["possible"] = round(d["possible"], 2)
        qstats.append(d)
    graded = [d for d in qstats if d["accuracy"] is not None]
    most_missed = sorted(graded, key=lambda d: d["accuracy"])[:5]
    needs_instruction = [d for d in graded if d["accuracy"] < 50 and d["responses"] >= max(3, len(subs) // 3)]
    students = sorted(({"submission_id": s.id, "student_name": s.student_name or "(unnamed)", "percentage": s.percentage,
                        "points_earned": s.points_earned, "points_possible": s.points_possible, "status": s.status} for s in subs),
                      key=lambda r: (r["student_name"] or "").lower())
    return {"summary": summary, "questions": qstats,
            "most_missed": [{"number": d["number"], "accuracy": d["accuracy"], "incorrect": d["incorrect"] + d["partial"],
                             "responses": d["responses"]} for d in most_missed],
            "needs_instruction": [{"number": d["number"], "accuracy": d["accuracy"], "notes": d["notes"]} for d in needs_instruction],
            "students": students, "finalized_only": finalized_only}
