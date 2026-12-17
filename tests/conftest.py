import os
import sys
import tempfile
from pathlib import Path

import pytest

_TMP = tempfile.mkdtemp(prefix="gradify-test-")
os.environ["GRADIFY_DATA_DIR"] = _TMP
os.environ["GRADIFY_RUN_WORKER"] = "0"  # tests drain the job queue synchronously
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def app_client():
    from fastapi.testclient import TestClient

    from gradify.main import app

    with TestClient(app) as c:
        yield c


def make_user(client, email: str):
    from fastapi.testclient import TestClient

    c = TestClient(client.app)
    c.__enter__ = None  # not used
    r = c.post("/api/auth/register", json={"email": email, "name": "Teacher " + email.split("@")[0], "password": "correct horse 42"})
    assert r.status_code == 200, r.text
    c.headers["X-CSRF-Token"] = r.json()["csrf_token"]
    return c
