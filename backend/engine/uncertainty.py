"""Monte Carlo uncertainty of the offside margin.

Each sample jitters the pitch landmarks, re-fits the pitch->image homography
directly (no RANSAC), jitters each player's ground point, adds an unknown
body-extent offset and re-applies Law 11. The spread of the resulting margins
is the measurement uncertainty for this situation.
"""

from __future__ import annotations

import cv2
import numpy as np

from .offside import decide_offside
from .pitch import VERTICES_M
from .types import Keypoints, MarginEstimate

KP_SIGMA_PX = 3.0
OFF_FRAME_SIGMA_FACTOR = 3.0
BOX_SIGMA_PX = 2.0
BODY_SIGMA_M = 0.2
N_SAMPLES = 200
BAND_FLOOR_M = 0.10


def tolerance_from(estimate: MarginEstimate) -> float:
    """Half-width of the 'too close to call' band: max(2σ, 10 cm)."""
    if estimate.n_valid < 2 or not np.isfinite(estimate.std_m):
        return float("inf")
    return max(2.0 * estimate.std_m, BAND_FLOOR_M)


def _apply_h(H: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply a homography to (N,2) points; returns (projected (N,2), valid mask)."""
    h = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    w = h[:, 2]
    ok = np.abs(w) > 1e-12
    out = np.full((len(pts), 2), np.nan, dtype=np.float64)
    out[ok] = h[ok, :2] / w[ok, None]
    return out, ok


def _ground_points(boxes: np.ndarray, rng: np.random.Generator, sigma_px: float) -> np.ndarray:
    """Jittered bottom-centre points of xyxy boxes (noise in image pixels)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    pts = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2.0, boxes[:, 3]])
    if sigma_px > 0 and len(pts):
        pts = pts + np.column_stack([
            rng.normal(0.0, sigma_px / np.sqrt(2.0), len(pts)),
            rng.normal(0.0, sigma_px, len(pts)),
        ])
    return pts


def estimate_margin(
    frame: np.ndarray,
    keypoints: Keypoints,
    attacker_box: np.ndarray,
    defender_boxes: np.ndarray,
    ball_box: np.ndarray | None,
    attack_dir: int,
    pitch_length: float,
    *,
    ground_point: str = "bottom_center",
    kp_sigma_px: float = KP_SIGMA_PX,
    box_sigma_px: float = BOX_SIGMA_PX,
    n_samples: int = N_SAMPLES,
    seed: int = 0,
    fixed_defenders_m: np.ndarray | None = None,
    body_sigma_m: float = BODY_SIGMA_M,
    inlier_mask: np.ndarray | None = None,
    line_shift_m: float = 0.0,
) -> MarginEstimate:
    rng = np.random.default_rng(seed)
    attacker_box = np.asarray(attacker_box, dtype=np.float64).reshape(1, 4)
    defender_boxes = np.asarray(defender_boxes, dtype=np.float64).reshape(-1, 4)
    ball_box = None if ball_box is None else np.asarray(ball_box, dtype=np.float64).reshape(1, 4)

    h, w = frame.shape[:2]
    active = keypoints.conf >= 0.5
    if inlier_mask is not None:
        active &= np.asarray(inlier_mask, dtype=bool)
    active &= (np.abs(keypoints.xy).max(axis=1) < 1e6)
    pitch_pts = VERTICES_M[active]
    xy0 = keypoints.xy[active].copy()
    if len(pitch_pts) < 4:
        nan = float("nan")
        return MarginEstimate(nan, nan, 0, nan)
    off_frame = (xy0[:, 0] < 0) | (xy0[:, 1] < 0) | (xy0[:, 0] >= w) | (xy0[:, 1] >= h)
    kp_sigma = np.where(off_frame, kp_sigma_px * OFF_FRAME_SIGMA_FACTOR, kp_sigma_px)[:, None]

    n_att = 1
    n_def = len(defender_boxes)
    n_ball = 0 if ball_box is None else 1
    # Jittered ground points for every box: attacker, defenders, optional ball.
    stack = [attacker_box, defender_boxes] + ([ball_box] if ball_box is not None else [])
    all_boxes = np.vstack(stack)
    if ground_point != "bottom_center":
        # Only the centroid alternative is supported for completeness.
        base_pts = np.column_stack([(all_boxes[:, 0] + all_boxes[:, 2]) / 2.0, (all_boxes[:, 1] + all_boxes[:, 3]) / 2.0])
    else:
        base_pts = np.column_stack([(all_boxes[:, 0] + all_boxes[:, 2]) / 2.0, all_boxes[:, 3]])

    margins: list[float] = []
    for _ in range(n_samples):
        if kp_sigma_px > 0:
            # Per-point sigma: rows repeat the sigma vector over x and y.
            xy = xy0 + rng.normal(0.0, 1.0, xy0.shape) * np.repeat(kp_sigma, 2, axis=1)
        else:
            xy = xy0
        H_p2i, _ = cv2.findHomography(pitch_pts, xy.astype(np.float32), 0)
        if H_p2i is None or not np.all(np.isfinite(H_p2i)) or abs(H_p2i[2, 2]) < 1e-12:
            continue
        try:
            H_i2p = np.linalg.inv(H_p2i)
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(H_i2p)):
            continue
        pts = base_pts
        if box_sigma_px > 0:
            pts = pts + np.column_stack([
                rng.normal(0.0, box_sigma_px / np.sqrt(2.0), len(pts)),
                rng.normal(0.0, box_sigma_px, len(pts)),
            ])
        proj, ok = _apply_h(H_i2p, pts)
        if not ok.all():
            continue
        att_m = proj[0].copy()
        def_m = proj[1 : 1 + n_def].copy()
        ball_m = None if n_ball == 0 else proj[1 + n_def].copy()
        if body_sigma_m > 0:
            att_m = att_m + (rng.normal(0.0, body_sigma_m), 0.0)
            if len(def_m):
                def_m = def_m + np.column_stack([
                    rng.normal(0.0, body_sigma_m, len(def_m)), np.zeros(len(def_m))
                ])
        if fixed_defenders_m is not None:
            def_m = np.vstack([def_m, np.asarray(fixed_defenders_m, dtype=np.float64).reshape(-1, 2)])
        if len(def_m) < 2:
            continue
        decision = decide_offside(att_m, ball_m, def_m, attack_dir, pitch_length, line_shift_m=line_shift_m)
        if decision.margin_m is not None:
            margins.append(decision.margin_m)

    n_valid = len(margins)
    if n_valid == 0:
        nan = float("nan")
        return MarginEstimate(nan, nan, 0, nan)
    values = np.asarray(margins, dtype=np.float64)
    std = float(values.std(ddof=1)) if n_valid > 1 else float("nan")
    return MarginEstimate(float(values.mean()), std, n_valid, float((values > 0).mean()))
