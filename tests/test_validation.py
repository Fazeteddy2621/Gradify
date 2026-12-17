"""Upload validation, layout helpers and handwriting-preserving line removal."""
import numpy as np
import pytest

from tests.conftest import make_user


def test_upload_rejects_disguised_and_unsupported_files(app_client):
    c = make_user(app_client, "uploads@example.org")
    from gradify.storage import UploadRejected, store_upload

    with pytest.raises(UploadRejected):
        store_upload("u1", "worksheet.pdf", b"<html>not a pdf</html>")
    with pytest.raises(UploadRejected):
        store_upload("u1", "notes.docx", b"PK\x03\x04 something")
    with pytest.raises(UploadRejected):
        store_upload("u1", "empty.png", b"")
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    with pytest.raises(UploadRejected):  # PNG bytes under a .pdf name
        store_upload("u1", "fake.pdf", png)
    # through the API: bad files are reported, never silently dropped
    a = c.post("/api/assignments", json={"title": "Validation"}).json()
    r = c.post(f"/api/assignments/{a['id']}/key/upload", files={"file": ("key.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code in (400, 415, 422)


def test_math_prompt_detection():
    from gradify.processing.layout import looks_like_math_prompt

    assert looks_like_math_prompt("45 / 9 =")
    assert looks_like_math_prompt("-6 + 2 =")
    assert looks_like_math_prompt("3 × 4 =")
    assert not looks_like_math_prompt("Opposite of hot:")
    assert not looks_like_math_prompt("Name the largest planet =")
    assert not looks_like_math_prompt("12 + 5")  # no '=': could be anything
    assert not looks_like_math_prompt("")


def test_line_removal_keeps_strokes_crossing_the_line():
    from gradify.processing.extract import _remove_form_lines

    img = np.full((60, 300), 255, np.uint8)
    img[45:48, :] = 0          # printed answer line
    img[10:58, 150:154] = 0    # handwritten vertical stroke crossing it
    out = _remove_form_lines(img)
    assert out[46, 20] == 255 and out[46, 280] == 255   # line erased away from writing
    assert out[46, 151] < 128                           # stroke kept where it crosses the line
    assert (out[10:45, 150:154] < 128).all()
