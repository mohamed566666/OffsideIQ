"""Deep-learning detectors: football players/ball, pitch landmarks, PnLCalib."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
import numpy as np

from .types import FrameDetections, Keypoints

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
PLAYER_WEIGHTS = MODELS_DIR / "yolo-football-player-detection.pt"
BALL_WEIGHTS = MODELS_DIR / "yolo-football-ball-detection.pt"
PITCH_WEIGHTS = MODELS_DIR / "yolo-football-pitch-detection.pt"
COCO_WEIGHTS = MODELS_DIR / "yolo11m-coco.pt"
AGG_PLAYER_WEIGHTS = MODELS_DIR / "yolo-football-player-detection-agg.pt"
AGG_PITCH_WEIGHTS = MODELS_DIR / "yolo-football-pitch-detection-agg.pt"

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
        self._agg_model = None
        self._agg_checked = False
        self.last_fallback = False
        self.imgsz = 1280
        self.device = "cpu"

    @property
    def agg_model(self):
        """Aggressive-augmentation fine-tuned nano detector (last-resort recall boost)."""
        if not self._agg_checked:
            self._agg_checked = True
            if AGG_PLAYER_WEIGHTS.exists():
                try:
                    self._agg_model = _load_yolo(AGG_PLAYER_WEIGHTS)
                except Exception:
                    logger.exception("Could not load aggressive player detector")
        return self._agg_model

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

    @staticmethod
    def _overlap_stats(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
        """Return (IoU, inter/area(a), inter/area(b)) for two xyxy boxes."""
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        if area_a <= 0 or area_b <= 0:
            return 0.0, 0.0, 0.0
        return inter / (area_a + area_b - inter), inter / area_a, inter / area_b

    def _dedupe(self, xyxy: np.ndarray, classes: list[str], confs: np.ndarray) -> tuple[np.ndarray, list[str], np.ndarray]:
        """Remove duplicate/partial detections of the same person or ball.

        Football detectors occasionally emit two overlapping boxes for one occluded player
        (a full box and a torso/leg box). We drop a box when most of its area is contained
        in a higher-confidence box of the same class.
        """
        n = len(classes)
        if n < 2:
            return xyxy, classes, confs
        order = np.argsort(-confs)
        keep = np.ones(n, dtype=bool)
        for pos, i in enumerate(order):
            if not keep[i]:
                continue
            for j in order[pos + 1:]:
                if not keep[j]:
                    continue
                if classes[i] != classes[j]:
                    continue
                if classes[i] == "ball":
                    iou, ca, cb = self._overlap_stats(xyxy[i], xyxy[j])
                    if max(iou, ca, cb) > 0.45:
                        keep[j] = False
                    continue
                if classes[i] not in ("player", "goalkeeper"):
                    continue
                iou, ca, cb = self._overlap_stats(xyxy[i], xyxy[j])
                # j is mostly inside the stronger box i (partial duplicate).
                if cb >= 0.72 or iou >= 0.55:
                    # Only treat as a duplicate if the vertical ground points are close;
                    # a genuinely separate player standing behind has a different foot line.
                    dy = abs(float(xyxy[i][3]) - float(xyxy[j][3]))
                    hi = max(20.0, 0.55 * max(xyxy[i][3] - xyxy[i][1], xyxy[j][3] - xyxy[j][1]))
                    if dy <= hi:
                        keep[j] = False
        idx = np.flatnonzero(keep)
        return xyxy[idx], [classes[i] for i in idx], confs[idx]

    def _filter_false_paint_boxes(
        self, frame: np.ndarray, xyxy: np.ndarray, classes: list[str], confs: np.ndarray
    ) -> tuple[np.ndarray, list[str], np.ndarray]:
        """Drop low-confidence 'player' boxes that are really a painted pitch line.

        A white penalty-box line on grass can fool the player detector (a tall thin
        box on the paint). Such boxes contain almost only grass + white paint and no
        player colours/skin/shadows.
        """
        if len(classes) == 0:
            return xyxy, classes, confs
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w = frame.shape[:2]
        keep = np.ones(len(classes), dtype=bool)
        for i, (box, cls, conf) in enumerate(zip(xyxy, classes, confs)):
            if cls not in ("player", "goalkeeper") or conf >= 0.65:
                continue
            x1, y1 = int(max(0, np.floor(box[0]))), int(max(0, np.floor(box[1])))
            x2, y2 = int(min(w, np.ceil(box[2]))), int(min(h, np.ceil(box[3])))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crop = hsv[y1:y2, x1:x2]
            hh = crop[..., 0].astype(np.int16)
            ss = crop[..., 1].astype(np.int16)
            vv = crop[..., 2].astype(np.int16)
            grass = (hh >= 28) & (hh <= 95) & (ss >= 35)
            whiteish = (ss < 60) & (vv > 130)
            person_like = (~grass) & (~whiteish)
            if float(grass.mean()) > 0.88 and float(person_like.mean()) < 0.08:
                keep[i] = False
        idx = np.flatnonzero(keep)
        if len(idx) == len(classes):
            return xyxy, classes, confs
        return xyxy[idx], [classes[i] for i in idx], confs[idx]

    def detect(self, frame: np.ndarray) -> FrameDetections:
        self.last_fallback = False
        result = self._predict(frame, self.model, PLAYER_CONF, agnostic=True)
        boxes = result.boxes
        names = result.names
        xyxy = boxes.xyxy.cpu().numpy().astype(np.float64).reshape(-1, 4)
        classes = [str(names[int(c)]) for c in boxes.cls.cpu().numpy()]
        confs = boxes.conf.cpu().numpy().astype(np.float64).reshape(-1)

        n_people = sum(1 for c in classes if c in ("player", "goalkeeper"))
        has_keeper = any(c == "goalkeeper" for c in classes)
        # Fusion with the generic COCO detector: recovers players missed by the
        # football-tuned model (occluded keepers, crowded penalty areas) and serves
        # as the full fallback for amateur/close-up photos where nobody is found.
        # Run it when the specialist detector is sparse, has no keeper, or sees nobody.
        if self.coco_model is not None and (n_people < 2 or n_people < 14 or not has_keeper):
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
                        if cf < 0.48:
                            continue
                        bw, bh = b[2] - b[0], b[3] - b[1]
                        if bh < 28 or bw < 10:
                            continue
                        f_boxes.append(b); f_classes.append("player"); f_confs.append(cf)
                    elif c == "sports ball":
                        if cf < 0.33:
                            continue
                        f_boxes.append(b); f_classes.append("ball"); f_confs.append(cf)
                n_fallback_people = sum(1 for c in f_classes if c == "player")
                if n_people < 2 and n_fallback_people >= 1:
                    # Full fallback: replace the specialist people/ball detections.
                    self.last_fallback = True
                    for i, c in enumerate(classes):
                        if c == "ball" and not any(fc == "ball" for fc in f_classes):
                            f_boxes.append(xyxy[i]); f_classes.append("ball"); f_confs.append(confs[i])
                    xyxy = np.asarray(f_boxes, dtype=np.float64).reshape(-1, 4)
                    classes = f_classes
                    confs = np.asarray(f_confs, dtype=np.float64).reshape(-1)
                else:
                    # Fusion: add COCO people/ball boxes that are not duplicates of specialist boxes.
                    for b, c, cf in zip(f_boxes, f_classes, f_confs):
                        dup = False
                        for i in range(len(classes)):
                            if c == "ball" and classes[i] != "ball":
                                continue
                            if c != "ball" and classes[i] not in ("player", "goalkeeper", "referee"):
                                continue
                            iou, ca, cb_ = self._overlap_stats(xyxy[i], b)  # ca: inter/area(existing), cb_: inter/area(new)
                            if c == "ball":
                                if max(iou, ca, cb_) > 0.3:
                                    dup = True
                                    if cf > confs[i]:
                                        xyxy[i], confs[i] = b, cf
                                    break
                            else:
                                # new COCO box overlaps an existing person: skip it (specialist wins),
                                # unless it is tiny (almost contained -> definitely duplicate).
                                if iou >= 0.35 or cb_ >= 0.55 or ca >= 0.85:
                                    dup = True
                                    break
                        if not dup:
                            xyxy = np.vstack([xyxy, b]) if len(xyxy) else b.reshape(1, 4)
                            confs = np.append(confs, cf)
                            classes.append(c)

        # Last-resort recall boost: if both the specialist and COCO found no people,
        # try the aggressively augmented nano detector (trained by scripts/train_aggressive.py).
        if sum(1 for c in classes if c in ("player", "goalkeeper")) < 1 and self.agg_model is not None:
            try:
                agg_res = self._predict(frame, self.agg_model, 0.30, agnostic=True)
                ab = agg_res.boxes
                if ab is not None and len(ab) > 0:
                    anames = agg_res.names
                    axy = ab.xyxy.cpu().numpy().astype(np.float64).reshape(-1, 4)
                    acls = [str(anames[int(c)]).lower() for c in ab.cls.cpu().numpy()]
                    aconf = ab.conf.cpu().numpy().astype(np.float64).reshape(-1)
                    keep = [i for i, c in enumerate(acls) if c in ("player", "goalkeeper", "referee", "ball")]
                    if any(acls[i] in ("player", "goalkeeper") for i in keep):
                        xyxy = axy[keep] if len(xyxy) == 0 else np.vstack([xyxy, axy[keep]])
                        confs = np.concatenate([confs, aconf[keep]])
                        classes = classes + [acls[i] for i in keep]
                        self.last_fallback = True
            except Exception:
                logger.exception("Aggressive player detector failed")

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

        xyxy, classes, confs = self._dedupe(np.asarray(xyxy, dtype=np.float64).reshape(-1, 4), classes, np.asarray(confs, dtype=np.float64))
        xyxy, classes, confs = self._filter_false_paint_boxes(frame, xyxy, classes, confs)
        return FrameDetections(boxes=xyxy, classes=tuple(classes), confidences=confs)


class PitchKeypointDetector:
    """YOLO pose pitch landmark model; used as a fallback / manual-editing base."""

    def __init__(self, weights: Path = PITCH_WEIGHTS, conf: float = PITCH_CONF):
        self.model = _load_yolo(weights)
        self.device = "cpu"
        self.conf = conf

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
        self._pitch_keypoints_agg: PitchKeypointDetector | None = None
        self._pitch_keypoints_agg_checked = False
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
    def pitch_keypoints_agg(self) -> PitchKeypointDetector | None:
        if not self._pitch_keypoints_agg_checked:
            self._pitch_keypoints_agg_checked = True
            if AGG_PITCH_WEIGHTS.exists():
                try:
                    self._pitch_keypoints_agg = PitchKeypointDetector(AGG_PITCH_WEIGHTS, conf=0.15)
                except Exception:
                    logger.exception("Could not load aggressive pitch detector")
        return self._pitch_keypoints_agg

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
