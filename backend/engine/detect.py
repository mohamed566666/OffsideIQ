"""Deep-learning detectors: football players/ball, pitch landmarks, PnLCalib."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from .types import FrameDetections, Keypoints

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
PLAYER_WEIGHTS = MODELS_DIR / "yolo-football-player-detection.pt"
BALL_WEIGHTS = MODELS_DIR / "yolo-football-ball-detection.pt"
PITCH_WEIGHTS = MODELS_DIR / "yolo-football-pitch-detection.pt"
COCO_WEIGHTS = MODELS_DIR / "yolo11m-coco.pt"

N_KEYPOINTS = 32
PLAYER_CONF = 0.25
PITCH_CONF = 0.30
BALL_CONF = 0.25


def _load_yolo(weights: Path):
    if not weights.exists():
        raise FileNotFoundError(f"{weights} missing: run `python scripts/fetch_models.py`")
    from ultralytics import YOLO

    return YOLO(str(weights))


class PlayerDetector:
    """YOLO11m football detector + optional dedicated ball detector."""

    def __init__(self, use_ball_model: bool = True):
        self.model = _load_yolo(PLAYER_WEIGHTS)
        self.ball_model = _load_yolo(BALL_WEIGHTS) if use_ball_model and BALL_WEIGHTS.exists() else None
        self._coco_model = None
        self._coco_checked = False
        self.last_fallback = False
        self.imgsz = 1280
        self.device = "cpu"

    @property
    def coco_model(self):
        if not self._coco_checked:
            self._coco_checked = True
            if COCO_WEIGHTS.exists():
                try:
                    self._coco_model = _load_yolo(COCO_WEIGHTS)
                except Exception:
                    logger.exception("Could not load generic COCO fallback detector")
        return self._coco_model

    def _predict(self, frame: np.ndarray, model, conf: float, agnostic: bool = True):
        return model.predict(
            frame, conf=conf, imgsz=self.imgsz, device=self.device, verbose=False, agnostic_nms=agnostic
        )[0]

    def detect(self, frame: np.ndarray) -> FrameDetections:
        self.last_fallback = False
        result = self._predict(frame, self.model, PLAYER_CONF, agnostic=True)
        boxes = result.boxes
        names = result.names
        xyxy = boxes.xyxy.cpu().numpy().astype(np.float64).reshape(-1, 4)
        classes = [str(names[int(c)]) for c in boxes.cls.cpu().numpy()]
        confs = boxes.conf.cpu().numpy().astype(np.float64).reshape(-1)

        # Generic COCO fallback for photos outside broadcast/tactical football footage
        # (amateur matches, ground-level photos) where the football-tuned detector sees nobody.
        n_people = sum(1 for c in classes if c in ("player", "goalkeeper"))
        if n_people < 2 and self.coco_model is not None:
            coco_res = self._predict(frame, self.coco_model, 0.25, agnostic=False)
            cb = coco_res.boxes
            if cb is not None and len(cb) > 0:
                cnames = coco_res.names
                cxy = cb.xyxy.cpu().numpy().astype(np.float64).reshape(-1, 4)
                ccls = [str(cnames[int(c)]) for c in cb.cls.cpu().numpy()]
                cconf = cb.conf.cpu().numpy().astype(np.float64).reshape(-1)
                f_boxes, f_classes, f_confs = [], [], []
                for b, c, cf in zip(cxy, ccls, cconf):
                    if c == "person":
                        f_boxes.append(b); f_classes.append("player"); f_confs.append(cf)
                    elif c == "sports ball":
                        f_boxes.append(b); f_classes.append("ball"); f_confs.append(cf)
                n_fallback_people = sum(1 for c in f_classes if c == "player")
                if n_fallback_people > n_people and n_fallback_people >= 1:
                    self.last_fallback = True
                    # Keep a high-confidence ball from the primary/football model if one was found.
                    for i, c in enumerate(classes):
                        if c == "ball":
                            f_boxes.append(xyxy[i]); f_classes.append("ball"); f_confs.append(confs[i])
                    xyxy = np.asarray(f_boxes, dtype=np.float64).reshape(-1, 4)
                    classes = f_classes
                    confs = np.asarray(f_confs, dtype=np.float64).reshape(-1)

        # Dedicated ball detector: catches balls the multi-class player model misses.
        if self.ball_model is not None:
            ball_res = self._predict(frame, self.ball_model, BALL_CONF, agnostic=True)
            bb = ball_res.boxes
            if bb is not None and len(bb) > 0:
                bxy = bb.xyxy.cpu().numpy().astype(np.float64).reshape(-1, 4)
                bconf = bb.conf.cpu().numpy().astype(np.float64).reshape(-1)
                existing = [i for i, c in enumerate(classes) if c == "ball"]
                for k in range(len(bxy)):
                    # Skip if overlapping an existing ball box.
                    dup = False
                    for i in existing:
                        a, b = xyxy[i], bxy[k]
                        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
                        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
                        if small > 0 and inter / small > 0.3:
                            dup = True
                            if bconf[k] > confs[i]:
                                xyxy[i], confs[i] = bxy[k], bconf[k]
                            break
                    if not dup:
                        xyxy = np.vstack([xyxy, bxy[k]])
                        confs = np.append(confs, bconf[k])
                        classes.append("ball")
                        existing.append(len(classes) - 1)

        return FrameDetections(boxes=xyxy, classes=tuple(classes), confidences=confs)


class PitchKeypointDetector:
    """YOLOv8x-pose pitch landmark model; used as a fallback / manual-editing base."""

    def __init__(self):
        self.model = _load_yolo(PITCH_WEIGHTS)
        self.device = "cpu"
        self.conf = PITCH_CONF

    def detect(self, frame: np.ndarray) -> Keypoints:
        result = self.model.predict(frame, conf=self.conf, imgsz=640, device=self.device, verbose=False)[0]
        if result.keypoints is None or len(result.boxes) == 0:
            return Keypoints(xy=np.zeros((N_KEYPOINTS, 2)), conf=np.zeros(N_KEYPOINTS))
        best = int(result.boxes.conf.argmax())
        data = result.keypoints.data[best].cpu().numpy().astype(np.float64)
        if data.shape[0] != N_KEYPOINTS:
            return Keypoints(xy=np.zeros((N_KEYPOINTS, 2)), conf=np.zeros(N_KEYPOINTS))
        return Keypoints(xy=data[:, :2].copy(), conf=data[:, 2].copy())


class DetectorHub:
    """Process-wide lazy singleton for all model weights."""

    _instance: "DetectorHub | None" = None

    def __init__(self):
        import torch

        try:
            torch.set_num_threads(min(8, os.cpu_count() or 4))
        except Exception:
            pass
        self.players = PlayerDetector()
        self._pitch_keypoints: PitchKeypointDetector | None = None
        self._pnlcalib = None
        self._pnlcalib_checked = False

    @classmethod
    def instance(cls) -> "DetectorHub":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @property
    def pitch_keypoints(self) -> PitchKeypointDetector:
        if self._pitch_keypoints is None:
            self._pitch_keypoints = PitchKeypointDetector()
        return self._pitch_keypoints

    @property
    def pnlcalib(self):
        if not self._pnlcalib_checked:
            from . import pnlcalib

            self._pnlcalib_checked = True
            if pnlcalib.available() and os.environ.get("OFFSIDE_PITCH_MODEL", "pnlcalib") == "pnlcalib":
                try:
                    self._pnlcalib = pnlcalib.PnLCalibDetector()
                except Exception:
                    logger.exception("Could not load PnLCalib; will fall back to the YOLO pitch model")
                    self._pnlcalib = None
        return self._pnlcalib
