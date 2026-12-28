"""Shared data types for the offside engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


@dataclass(frozen=True)
class FrameDetections:
    boxes: np.ndarray            # (N, 4) float64, xyxy pixels
    classes: tuple[str, ...]     # player | goalkeeper | referee | ball
    confidences: np.ndarray      # (N,) float64

    def __len__(self) -> int:
        return len(self.classes)


@dataclass(frozen=True)
class Keypoints:
    xy: np.ndarray               # (32, 2) pixels; row i <-> pitch.VERTICES_M[i]
    conf: np.ndarray             # (32,)


class CalibStatus(str, Enum):
    OK = "ok"
    FAILED = "failed"


@dataclass(frozen=True)
class Calibration:
    H_p2i: np.ndarray | None
    H_i2p: np.ndarray | None
    status: CalibStatus
    flags: tuple[str, ...]
    keypoints: Keypoints
    inlier_mask: np.ndarray      # (32,) bool
    reproj_error_px: float
    line_score: float = float("nan")  # median projected-line distance, 1/1000 image width
    line_ok: bool | None = None       # None when it cannot be judged


class Verdict(str, Enum):
    OFFSIDE = "offside"
    ONSIDE = "onside"
    TOO_CLOSE = "too_close"
    NOT_APPLICABLE = "not_applicable"
    UNDECIDABLE = "undecidable"


@dataclass(frozen=True)
class OffsideDecision:
    verdict: Verdict
    offside_line_x_m: float | None
    defender_line_x_m: float | None
    ball_line_x_m: float | None
    halfway_line_x_m: float | None
    governing_line: str | None             # defender | ball | halfway
    second_last_defender_idx: int | None   # index into the defenders array given to decide_offside
    margin_m: float | None                 # attacker depth minus governing depth (>0 = beyond line)
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class MarginEstimate:
    mean_m: float
    std_m: float
    n_valid: int
    p_beyond: float = float("nan")


@dataclass
class SessionState:
    """Everything expensive about one uploaded photo, cached for fast re-analysis."""

    id: str
    image_path: str
    image_shape: tuple[int, int]
    detections: FrameDetections
    base_team_ids: np.ndarray          # player ids 0/1, goalkeeper -1, rest -1
    auto_keypoints: Keypoints
    auto_calibration: Calibration
    auto_calib_source: str             # pnlcalib | yolo | none
    manual_keypoints: dict[int, tuple[float, float]] | None = None
    manual_calibration: Calibration | None = None
    manual_line_score: float = float("nan")
    demo_slug: str | None = None
    title: str | None = None
    extra: dict = field(default_factory=dict)
