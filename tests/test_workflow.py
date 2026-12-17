"""End-to-end workflow through the HTTP API using synthetic worksheets.

Dashboard -> create assignment -> upload key -> confirm -> upload student work
-> process -> review -> finalize -> analytics -> export, plus access control.
"""
import io
import random

import cv2
import numpy as np
import pytest
from PIL import Image

from eval import synth
from gradify.services import jobs
from tests.conftest import make_user


def _pdf(pages_bgr) -> bytes:
    pil = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)) for p in pages_bgr]
    buf = io.BytesIO()
    pil[0].save(buf, format="PDF", save_all=True, append_images=pil[1:], resolution=200)
    return buf.getvalue()


def _jpg(bgr) -> bytes:
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


@pytest.fixture(scope="module")
def sheet():
    rng = random.Random(42)
    s = synth.make_sheet(rng, "mixed")
    blanks = synth.render_blank(s)
    key_pages = synth.fill_sheet(s, blanks, rng, synth.key_answers(s), None)
    students = []
    for name in ("Ava Brown", "Ben Carter", "Cleo Diaz"):
        ans = synth.random_answers(s, rng, 0.7, 0.05)
        pages = synth.fill_sheet(s, blanks, rng, ans, name)
        students.append((name, ans, pages))
    return s, blanks, key_pages, students, rng


def test_full_workflow(app_client, sheet):
    s, blanks, key_pages, students, rng = sheet
    c = make_user(app_client, "teacher1@example.org")

    # unauthenticated / CSRF protection
    anon = type(c)(app_client.app)
    assert anon.get("/api/assignments").status_code == 401
    r = c.post("/api/assignments", json={"title": "x"}, headers={"X-CSRF-Token": "wrong"})
    assert r.status_code == 403

    a = c.post("/api/assignments", json={"title": "Unit 3 Review", "class_name": "Period 2",
                                         "settings": {"feedback_enabled": True}}).json()
    aid = a["id"]

    # bad uploads are rejected with a reason
    r = c.post(f"/api/assignments/{aid}/key/upload", files={"file": ("key.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 422 and "not a valid" in r.json()["detail"]

    # upload the filled-in answer key
    key_pdf = _pdf([synth.degrade(p, rng, "clean") for p in key_pages])
    r = c.post(f"/api/assignments/{aid}/key/upload", files={"file": ("answer key.pdf", key_pdf, "application/pdf")})
    assert r.status_code == 200, r.text
    jobs.drain()
    job = c.get(f"/api/jobs/{r.json()['job']['id']}").json()
    assert job["status"] == "done", job
    key = c.get(f"/api/assignments/{aid}/key").json()
    assert not key["confirmed"]
    found = {q["number"]: q for q in key["questions"]}
    assert set(found) == {q.number for q in s.questions}

    # student work cannot be uploaded before the key is confirmed
    r = c.post(f"/api/assignments/{aid}/submissions/upload", files=[("files", ("a.pdf", key_pdf, "application/pdf"))])
    assert r.status_code == 409

    # Teacher reviews the key: fix types and answers to the ground truth
    qs = []
    for q in s.questions:
        d = dict(found[q.number])
        d["qtype"] = q.qtype if q.qtype != "matching" else "matching"
        d["correct_answer"] = q.correct
        d["points"] = 2 if q.qtype == "fill_blank" else 1
        d["partial_credit"] = q.qtype == "fill_blank"
        qs.append(d)
    r = c.put(f"/api/assignments/{aid}/key/questions", json={"questions": qs})
    assert r.status_code == 200, r.text
    r = c.post(f"/api/assignments/{aid}/key/confirm", json={"save_layout": True})
    assert r.status_code == 200, r.text
    assert r.json()["confirmed"]

    # Batch upload: two students in ONE pdf, one student as a phone photo (+ a rejected file)
    batch = _pdf([synth.degrade(p, rng, "scan") for _, _, pages in students[:2] for p in pages])
    files = [("files", ("period2 batch.pdf", batch, "application/pdf")),
             ("files", ("notes.txt", b"hello", "text/plain"))]
    name3, _, pages3 = students[2]
    if len(pages3) == 1:
        files.append(("files", ("Cleo Diaz.jpg", _jpg(synth.degrade(pages3[0], rng, "photo")), "image/jpeg")))
    else:
        files.append(("files", ("Cleo Diaz.pdf", _pdf([synth.degrade(p, rng, "photo") for p in pages3]), "application/pdf")))
    r = c.post(f"/api/assignments/{aid}/submissions/upload", files=files)
    assert r.status_code == 200, r.text
    out = r.json()
    assert len(out["accepted"]) == 2 and len(out["rejected"]) == 1
    jobs.drain()
    subs = c.get(f"/api/assignments/{aid}/submissions").json()
    assert len(subs) == 3, [x["status"] for x in subs]
    assert all(x["status"] in ("graded", "needs_review") for x in subs), subs
    by_file_name = [x for x in subs if x["student_name"] == "Cleo Diaz"]
    assert by_file_name and by_file_name[0]["name_source"] == "filename"

    # Every bubble / circled answer must be extracted correctly
    unnamed = [x for x in subs if x["student_name"] != "Cleo Diaz"]
    for sub_summary, (name, truth, _) in zip(unnamed, students[:2]):
        det = c.get(f"/api/submissions/{sub_summary['id']}").json()
        for ans in det["answers"]:
            q = next(q for q in s.questions if q.number == ans["question_number"])
            if q.qtype in ("multiple_choice", "true_false"):
                assert (ans["extracted"] or None) == truth[q.number], (name, q.number, ans["extraction_detail"], ans["confidence_level"])
                assert ans["confidence_level"] in ("high", "medium", "blank")

    # Review: resolve everything, assign names, finalize
    for i, sub_summary in enumerate(subs):
        det = c.get(f"/api/submissions/{sub_summary['id']}").json()
        for ans in det["answers"]:
            if ans["review_state"] == "required":
                r = c.patch(f"/api/answers/{ans['id']}", json={"action": "override", "points_awarded": 0})
                assert r.status_code == 200, r.text
        if not det["student_name"]:
            r = c.post(f"/api/submissions/{sub_summary['id']}/finalize")
            assert r.status_code == 409  # name required
            c.patch(f"/api/submissions/{sub_summary['id']}", json={"student_name": f"Student {i}"})
        r = c.post(f"/api/submissions/{sub_summary['id']}/finalize")
        assert r.status_code == 200, r.text
        assert r.json()["status"] == "finalized"

    # overrides are traceable
    log = c.get(f"/api/assignments/{aid}/audit").json()
    assert any(e["action"] == "submission.finalize" for e in log)

    # finalized answers cannot be edited without unlocking
    det = c.get(f"/api/submissions/{subs[0]['id']}").json()
    r = c.patch(f"/api/answers/{det['answers'][0]['id']}", json={"action": "override", "points_awarded": 0})
    assert r.status_code == 409

    # analytics & exports
    an = c.get(f"/api/assignments/{aid}/analytics").json()
    assert an["summary"]["submissions"] == 3 and an["summary"]["average"] is not None
    assert len(an["questions"]) == len(s.questions)
    for kind, magic in (("grades.csv", b"\xef\xbb\xbfStudent"), ("questions.csv", b"\xef\xbb\xbfQuestion"),
                        ("gradebook.xlsx", b"PK"), ("class-report.pdf", b"%PDF")):
        r = c.get(f"/api/assignments/{aid}/export/{kind}")
        assert r.status_code == 200 and r.content.startswith(magic), kind
    r = c.get(f"/api/submissions/{subs[0]['id']}/report.pdf")
    assert r.content.startswith(b"%PDF")
    r = c.get(f"/api/submissions/{subs[0]['id']}/feedback.pdf")
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
    r = c.post(f"/api/assignments/{aid}/feedback/release", json={"released": True})
    assert r.status_code == 200 and r.json()["feedback_released"]

    # crops are served only to the owner
    ans_id = det["answers"][0]["id"]
    assert c.get(f"/api/answers/{ans_id}/crop").status_code == 200
    other = make_user(app_client, "teacher2@example.org")
    assert other.get(f"/api/answers/{ans_id}/crop").status_code == 404
    assert other.get(f"/api/assignments/{aid}").status_code == 404
    assert other.get(f"/api/submissions/{subs[0]['id']}").status_code == 404
    assert other.delete(f"/api/assignments/{aid}").status_code == 404

    # layout memory: a second assignment with the same worksheet reuses the confirmed layout
    a2 = c.post("/api/assignments", json={"title": "Unit 3 Review (retake)"}).json()
    r = c.post(f"/api/assignments/{a2['id']}/key/upload",
               files={"file": ("blank.pdf", _pdf([synth.degrade(b, rng, "scan") for b in blanks]), "application/pdf")})
    jobs.drain()
    k2 = c.get(f"/api/assignments/{a2['id']}/key").json()
    assert k2["detection_report"].get("reused_layout"), k2["detection_report"]
    assert {q["number"] for q in k2["questions"]} == {q.number for q in s.questions}

    # deleting an assignment removes its files
    from gradify import storage
    from gradify.db import new_session
    from gradify.models import Document

    db = new_session()
    paths = [d.stored_path for d in db.query(Document).filter(Document.assignment_id == aid)]
    db.close()
    assert paths and all(storage.abs_path(p).exists() for p in paths)
    assert c.delete(f"/api/assignments/{aid}").status_code == 200
    assert not any(storage.abs_path(p).exists() for p in paths)
    assert c.get(f"/api/assignments/{aid}").status_code == 404


def test_unusable_photo_is_flagged(app_client, sheet):
    s, blanks, key_pages, students, rng = sheet
    c = make_user(app_client, "teacher3@example.org")
    a = c.post("/api/assignments", json={"title": "Blur test"}).json()
    c.post(f"/api/assignments/{a['id']}/key/upload", files={"file": ("k.pdf", _pdf([synth.degrade(p, rng, 'clean') for p in key_pages]), "application/pdf")})
    jobs.drain()
    key = c.get(f"/api/assignments/{a['id']}/key").json()
    qs = [{**q, "correct_answer": next(x.correct for x in s.questions if x.number == q["number"])} for q in key["questions"]]
    c.put(f"/api/assignments/{a['id']}/key/questions", json={"questions": qs})
    assert c.post(f"/api/assignments/{a['id']}/key/confirm", json={}).status_code == 200
    _, _, pages = students[0]
    blurry = _pdf([synth.degrade(p, rng, "photo_blur") for p in pages[:1]])
    c.post(f"/api/assignments/{a['id']}/submissions/upload", files=[("files", ("blurry.pdf", blurry, "application/pdf"))])
    jobs.drain()
    subs = c.get(f"/api/assignments/{a['id']}/submissions").json()
    assert len(subs) == 1
    sub = subs[0]
    # never silently graded: the submission is held for review with a quality issue
    assert sub["status"] in ("needs_review", "failed")
    assert sub["issues"] or sub["error"]
