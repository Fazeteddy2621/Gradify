"""Gradify web application.

Run:  uvicorn gradify.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .api import assignments, auth, reports, submissions
from .config import settings
from .db import init_engine
from .services import jobs, retention

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
WEB = Path(__file__).parent / "web"


def _retention_loop(stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            retention.purge_expired()
        except Exception:
            logging.getLogger(__name__).exception("retention purge failed")
        stop.wait(6 * 3600)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    init_engine()
    stop = threading.Event()
    if settings.run_worker:
        jobs.start_workers(settings.worker_threads)
        threading.Thread(target=_retention_loop, args=(stop,), daemon=True, name="gradify-retention").start()
    yield
    stop.set()
    jobs.stop_workers()


def create_app() -> FastAPI:
    app = FastAPI(title="Gradify", version="1.0.0", lifespan=lifespan, docs_url="/api/docs", redoc_url=None)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        if not request.url.path.startswith("/api/docs"):
            resp.headers.setdefault("Content-Security-Policy",
                                    "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
                                    "object-src 'none'; frame-ancestors 'none'; base-uri 'self'")
        if request.url.path.startswith("/api/"):
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        msgs = []
        for e in exc.errors():
            loc = ".".join(str(x) for x in e.get("loc", [])[1:])
            msgs.append(f"{loc}: {e.get('msg')}" if loc else e.get("msg"))
        return JSONResponse({"detail": {"message": "Some fields are invalid.", "problems": msgs}}, status_code=422)

    for r in (auth.router, assignments.router, submissions.router, reports.router):
        app.include_router(r)

    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB / "index.html")

    return app


app = create_app()
