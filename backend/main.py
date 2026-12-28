"""FastAPI application: local REST API + static single-page frontend."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .service import ReviewService, UserError

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "static"

app = FastAPI(title="OffsideIQ", version="1.0.0", docs_url="/api/docs", redoc_url=None)
service = ReviewService()

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.exception_handler(UserError)
async def user_error_handler(_: Request, exc: UserError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(KeyError)
async def session_missing_handler(_: Request, exc: KeyError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": "This review session has expired. Please load the photo again."})


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": app.version,
        "models_ready": service.models_ready,
        "demos": len(service.demo_manifest),
    }


@app.get("/api/demos")
def demos() -> dict:
    return {"demos": service.demos()}


@app.post("/api/demos/{slug}")
def load_demo(slug: str, body: dict | None = None) -> dict:
    return service.load_demo(slug, body or {})


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    return await run_in_threadpool(service.create_upload, raw, file.filename)


@app.post("/api/sessions/{session_id}/analyze")
def analyze_session_endpoint(session_id: str, body: dict | None = None) -> dict:
    return service.analyze(session_id, body or {})


@app.post("/api/sessions/{session_id}/calibrate")
def calibrate_endpoint(session_id: str, body: dict | None = None) -> dict:
    return service.calibrate(session_id, body or {})


@app.get("/api/sessions/{session_id}/image")
def image_endpoint(session_id: str) -> FileResponse:
    path = service.image_path(session_id)
    return FileResponse(str(path), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"), headers={"Cache-Control": "no-cache"})


@app.get("/{path:path}")
def spa_fallback(path: str):
    if path.startswith("api/") or path.startswith("static/"):
        raise HTTPException(status_code=404, detail="Not found")
    candidate = (STATIC_DIR / path).resolve()
    if STATIC_DIR.resolve() in candidate.parents and candidate.is_file():
        return FileResponse(str(candidate))
    return FileResponse(str(STATIC_DIR / "index.html"), headers={"Cache-Control": "no-cache"})
