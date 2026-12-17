"""Protected file storage.

Files are written under `<data_dir>/files/<owner_id>/` with random names; the
original filename is only kept as metadata. Files are never served directly
by the web server — every download goes through an authenticated,
ownership-checked endpoint.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

from .config import settings

ALLOWED = {
    "application/pdf": ".pdf",
    "image/png": ".png",
    "image/jpeg": ".jpg",
}
ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}


class UploadRejected(ValueError):
    pass


def sniff_mime(head: bytes) -> str | None:
    if head.startswith(b"%PDF-"):
        return "application/pdf"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    return None


@dataclass
class StoredFile:
    rel_path: str
    sha256: str
    mime: str
    size: int


def _safe_rel(path: Path) -> str:
    return str(path.resolve().relative_to(settings.data_dir))


def abs_path(rel_path: str) -> Path:
    p = (settings.data_dir / rel_path).resolve()
    if settings.data_dir not in p.parents and p != settings.data_dir:
        raise PermissionError("Path escapes data directory")
    return p


def owner_dir(owner_id: str, sub: str = "") -> Path:
    d = settings.files_dir / owner_id / sub if sub else settings.files_dir / owner_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def store_upload(owner_id: str, filename: str, data: bytes) -> StoredFile:
    """Validate and store an uploaded file. Raises UploadRejected."""
    limit = settings.max_upload_mb * 1024 * 1024
    if len(data) == 0:
        raise UploadRejected(f"{filename}: the file is empty.")
    if len(data) > limit:
        raise UploadRejected(f"{filename}: larger than the {settings.max_upload_mb} MB limit.")
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadRejected(f"{filename}: unsupported file type. Use PDF, JPG or PNG.")
    mime = sniff_mime(data[:16])
    if mime is None:
        raise UploadRejected(f"{filename}: the file contents are not a valid PDF, JPG or PNG.")
    if (ext == ".pdf") != (mime == "application/pdf"):
        raise UploadRejected(f"{filename}: the file extension does not match its contents.")
    digest = hashlib.sha256(data).hexdigest()
    d = owner_dir(owner_id, "uploads")
    path = d / f"{uuid.uuid4().hex}{ALLOWED[mime]}"
    with open(path, "wb") as f:
        f.write(data)
    os.chmod(path, 0o600)
    return StoredFile(rel_path=_safe_rel(path), sha256=digest, mime=mime, size=len(data))


def save_derived(owner_id: str, sub: str, suffix: str, data: bytes) -> str:
    d = owner_dir(owner_id, sub)
    path = d / f"{uuid.uuid4().hex}{suffix}"
    with open(path, "wb") as f:
        f.write(data)
    os.chmod(path, 0o600)
    return _safe_rel(path)


def delete_rel(rel_path: str | None) -> None:
    if not rel_path:
        return
    try:
        p = abs_path(rel_path)
        if p.is_file():
            p.unlink()
    except (OSError, PermissionError):
        pass


def delete_owner_tree(owner_id: str) -> None:
    shutil.rmtree(settings.files_dir / owner_id, ignore_errors=True)
