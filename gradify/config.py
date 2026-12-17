"""Runtime configuration, read from environment variables.

All settings have safe local defaults so `uvicorn gradify.main:app` works
out of the box; production deployments override them via environment.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("GRADIFY_DATA_DIR", "data")).resolve())
    database_url: str = ""
    # Upload limits
    max_upload_mb: int = field(default_factory=lambda: _env_int("GRADIFY_MAX_UPLOAD_MB", 40))
    max_pages_per_file: int = field(default_factory=lambda: _env_int("GRADIFY_MAX_PAGES", 200))
    max_image_pixels: int = 60_000_000  # decompression-bomb guard
    render_dpi: int = field(default_factory=lambda: _env_int("GRADIFY_RENDER_DPI", 200))
    # Auth
    session_hours: int = field(default_factory=lambda: _env_int("GRADIFY_SESSION_HOURS", 12))
    secure_cookies: bool = field(default_factory=lambda: _env_bool("GRADIFY_SECURE_COOKIES", False))
    allow_registration: bool = field(default_factory=lambda: _env_bool("GRADIFY_ALLOW_REGISTRATION", True))
    # Retention: default days to keep uploaded documents (0 = keep until deleted)
    default_retention_days: int = field(default_factory=lambda: _env_int("GRADIFY_RETENTION_DAYS", 365))
    # Background worker
    run_worker: bool = field(default_factory=lambda: _env_bool("GRADIFY_RUN_WORKER", True))
    worker_threads: int = field(default_factory=lambda: _env_int("GRADIFY_WORKER_THREADS", 1))
    # Recognition backends, comma separated, in order of preference for handwriting
    handwriting_backends: str = field(default_factory=lambda: os.environ.get("GRADIFY_HANDWRITING_BACKENDS", "digits,trocr,tesseract"))

    def __post_init__(self) -> None:
        if not self.database_url:
            self.database_url = os.environ.get(
                "GRADIFY_DATABASE_URL", f"sqlite:///{self.data_dir / 'gradify.db'}"
            )

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def models_dir(self) -> Path:
        return Path(os.environ.get("GRADIFY_MODELS_DIR", Path(__file__).resolve().parent.parent / "models"))

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.files_dir, self.cache_dir):
            d.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(d, 0o700)
            except OSError:
                pass


settings = Settings()
