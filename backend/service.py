"""Session cache, demo loader and the upload -> analysis orchestration."""

from __future__ import annotations

import io
import json
import logging
import os
import pickle
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .engine.analyze import AnalyzeOptions, analyze_session, prepare_session
from .engine.calibrate import calibrate_single, keypoints_from_points
from .engine.detect import DetectorHub
from .engine.types import SessionState

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
UPLOAD_DIR = DATA_DIR / "sessions"
DEMO_DIR = DATA_DIR / "demos"
DEMO_CACHE_DIR = DATA_DIR / "demo_cache"
DEMOS_MANIFEST = DATA_DIR / "demos.json"

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_DIMENSION = 1920
MIN_SIDE = 240
# Sessions are persisted to disk forever; only the in-memory cache is bounded.
MAX_SESSIONS = 64
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "MPO"}


class UserError(Exception):
    """Validation problem that should be shown to the user (HTTP 400)."""


def decode_upload(raw: bytes) -> tuple[np.ndarray, bytes]:
    """Validate and normalise an uploaded photo. Returns (BGR frame, JPEG bytes)."""
    if not raw:
        raise UserError("The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise UserError("That photo is larger than 20 MB. Please upload a smaller version.")
    try:
        Image.MAX_IMAGE_PIXELS = 80_000_000
        im = Image.open(io.BytesIO(raw))
        im.load()
        fmt = (im.format or "").upper()
        if fmt not in ALLOWED_FORMATS:
            raise UserError(f"Unsupported image format ({fmt or 'unknown'}). Use JPG, PNG or WEBP.")
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (10, 18, 15))
            bg.paste(rgba, mask=rgba.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
    except UserError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise UserError("We could not read that image. Please try a JPG, PNG or WEBP photo.") from exc

    w, h = im.size
    if min(w, h) < MIN_SIDE:
        raise UserError("That photo is too small. Please upload an image at least 240 px on its shorter side.")
    if w > MAX_DIMENSION or h > MAX_DIMENSION:
        scale = MAX_DIMENSION / float(max(w, h))
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    im.save(out, format="JPEG", quality=95, subsampling=0)
    jpeg = out.getvalue()
    bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    return bgr, jpeg


class ReviewService:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: "OrderedDict[str, SessionState]" = OrderedDict()
        self._hub: DetectorHub | None = None
        self.demo_manifest: list[dict[str, Any]] = []
        self._load_manifest()
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self._cleanup_uploads()

    # ---- setup ----
    def _load_manifest(self) -> None:
        if DEMOS_MANIFEST.exists():
            try:
                self.demo_manifest = json.loads(DEMOS_MANIFEST.read_text(encoding="utf-8"))
            except Exception:
                logger.exception("Could not read demos manifest")
                self.demo_manifest = []

    def _cleanup_uploads(self) -> None:
        # Temporary files are gone; persisted sessions are kept indefinitely.
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        try:
            for f in UPLOAD_DIR.glob("*.tmp"):
                try:
                    f.unlink()
                except OSError:
                    pass
        except Exception:
            pass

    # ---- persistent sessions ----
    def _session_pickle_path(self, session_id: str) -> Path:
        return UPLOAD_DIR / f"{session_id}.pkl"

    def _persist(self, session: SessionState) -> None:
        """Write the expensive session state to disk so it survives forever."""
        try:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            target = self._session_pickle_path(session.id)
            tmp = target.with_suffix(".pkl.tmp")
            with open(tmp, "wb") as fh:
                pickle.dump(session, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, target)
        except Exception:
            logger.exception("Could not persist session %s", session.id)

    def _restore(self, session_id: str) -> SessionState | None:
        path = self._session_pickle_path(session_id)
        if not path.exists():
            return None
        try:
            with open(path, "rb") as fh:
                session: SessionState = pickle.load(fh)
            if not Path(session.image_path).exists():
                return None
            return session
        except Exception:
            logger.exception("Could not restore session %s", session_id)
            return None

    @property
    def hub(self) -> DetectorHub:
        if self._hub is None:
            self._hub = DetectorHub.instance()
        return self._hub

    @property
    def models_ready(self) -> bool:
        return self._hub is not None

    def warmup(self) -> None:
        """Load player/detector weights ahead of the first upload (optional)."""
        with self._lock:
            _ = self.hub

    # ---- demo API ----
    def demos(self) -> list[dict[str, Any]]:
        out = []
        for item in self.demo_manifest:
            cache = DEMO_CACHE_DIR / f"{item['slug']}.json"
            summary = {}
            if cache.exists():
                try:
                    summary = json.loads(cache.read_text(encoding="utf-8"))
                except Exception:
                    summary = {}
            out.append({
                "slug": item["slug"],
                "title": item["title"],
                "kicker": item.get("kicker", ""),
                "blurb": item.get("blurb", ""),
                "credit": item.get("credit", ""),
                "thumb": f"/static/demo_thumbs/{item['slug']}.jpg",
                "verdict": summary.get("verdict"),
                "margin_cm": summary.get("margin_cm"),
                "ready": bool(summary),
            })
        return out

    def load_demo(self, slug: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            item = next((d for d in self.demo_manifest if d["slug"] == slug), None)
            if item is None:
                raise UserError("That demo scenario does not exist.")
            image_path = DEMO_DIR / f"{slug}.jpg"
            if not image_path.exists():
                raise UserError("This demo image is missing from the installation. Run scripts/prepare_demos.py.")
            cache_pkl = DEMO_CACHE_DIR / f"{slug}.pkl"
            sid = uuid.uuid4().hex[:12]
            frame = None
            if cache_pkl.exists():
                try:
                    with open(cache_pkl, "rb") as fh:
                        cached: SessionState = pickle.load(fh)
                    session = replace(cached, id=sid, image_path=str(image_path), demo_slug=slug, title=item["title"])
                except Exception:
                    logger.exception("Demo cache unreadable, recomputing %s", slug)
                    session = None
            else:
                session = None
            if session is None:
                frame = cv2.imread(str(image_path))
                if frame is None:
                    raise UserError("This demo image could not be read.")
                session = prepare_session(sid, str(image_path), frame, self.hub, demo_slug=slug, title=item["title"])
            self._remember(session)
            if frame is None:
                frame = cv2.imread(session.image_path)
            opts = AnalyzeOptions.from_dict(options)
            return analyze_session(session, frame, opts)

    # ---- upload & analysis ----
    def create_upload(self, raw: bytes, filename: str | None = None) -> dict[str, Any]:
        frame, jpeg = decode_upload(raw)
        with self._lock:
            sid = uuid.uuid4().hex[:12]
            path = UPLOAD_DIR / f"{sid}.jpg"
            path.write_bytes(jpeg)
            title = (filename or "Uploaded photo").strip()[:80] or "Uploaded photo"
            t0 = time.time()
            session = prepare_session(sid, str(path), frame, self.hub, demo_slug=None, title=title)
            logger.info(
                "prepared upload %s in %.1fs (calibration=%s/%s, detections=%d)",
                sid, time.time() - t0, session.auto_calib_source, session.auto_calibration.status.value,
                len(session.detections),
            )
            self._persist(session)
            self._remember(session)
            return analyze_session(session, frame, AnalyzeOptions())

    def _remember(self, session: SessionState) -> None:
        self._sessions[session.id] = session
        self._sessions.move_to_end(session.id)
        # Evict only from memory; the session stays on disk and reloads on demand.
        while len(self._sessions) > MAX_SESSIONS:
            self._sessions.popitem(last=False)

    def get(self, session_id: str) -> SessionState:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                session = self._restore(session_id)
                if session is None:
                    raise KeyError(session_id)
                self._sessions[session_id] = session
            self._sessions.move_to_end(session_id)
            return session

    def image_path(self, session_id: str) -> Path:
        session = self.get(session_id)
        path = Path(session.image_path)
        if not path.exists():
            raise KeyError(session_id)
        return path

    def analyze(self, session_id: str, options: dict[str, Any] | None) -> dict[str, Any]:
        with self._lock:
            session = self.get(session_id)
            frame = cv2.imread(session.image_path)
            if frame is None:
                raise KeyError(session_id)
            opts = AnalyzeOptions.from_dict(options)
            return analyze_session(session, frame, opts)

    def calibrate(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            session = self.get(session_id)
            frame = cv2.imread(session.image_path)
            if frame is None:
                raise KeyError(session_id)
            reset = bool(body.get("reset"))
            raw_points = body.get("keypoints")
            if reset or raw_points is None:
                session.manual_keypoints = None
                session.manual_calibration = None
            else:
                points = _parse_keypoints(raw_points)
                session.manual_keypoints = points
                kps = keypoints_from_points(points)
                session.manual_calibration = calibrate_single(frame, kps, check_lines=False, manual=True)
            # Persist manual calibration changes with the session.
            if str(session.image_path).startswith(str(UPLOAD_DIR)):
                self._persist(session)
            opts = AnalyzeOptions.from_dict(body.get("options") or {})
            return analyze_session(session, frame, opts)


def _parse_keypoints(raw: Any) -> dict[int, tuple[float, float]]:
    points: dict[int, tuple[float, float]] = {}
    if isinstance(raw, dict):
        iterator = raw.items()
    elif isinstance(raw, list):
        iterator = []
        for item in raw:
            if isinstance(item, dict) and "index" in item:
                iterator.append((item["index"], item))
    else:
        raise UserError("keypoints must be an object mapping landmark index -> [x, y].")
    for key, value in iterator:
        try:
            idx = int(key)
        except (TypeError, ValueError) as exc:
            raise UserError("Landmark indices must be integers between 0 and 31.") from exc
        if not 0 <= idx < 32:
            raise UserError("Landmark indices must be between 0 and 31.")
        if isinstance(value, dict):
            x, y = value.get("x"), value.get("y")
        else:
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise UserError("Each landmark must be [x, y] pixel coordinates.")
            x, y = value
        try:
            fx, fy = float(x), float(y)
        except (TypeError, ValueError) as exc:
            raise UserError("Landmark coordinates must be numbers.") from exc
        if not (np.isfinite(fx) and np.isfinite(fy)):
            raise UserError("Landmark coordinates must be finite numbers.")
        if abs(fx) > 20000 or abs(fy) > 20000:
            raise UserError("Landmark coordinates are unreasonably far outside the image.")
        points[idx] = (fx, fy)
    if len(points) > 32:
        raise UserError("At most 32 landmarks are allowed.")
    return points
