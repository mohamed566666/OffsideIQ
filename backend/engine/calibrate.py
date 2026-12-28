"""Camera calibration from pitch landmarks.

Turns pixel landmarks into an image <-> pitch homography, with geometric
validation and a painted-line agreement check. Calibration approach adapted
from the AGPL-3.0 offside-assistant project (see THIRD_PARTY_NOTICES.md).
"""

from __future__ import annotations

import cv2
import numpy as np

from .pitch import EDGE_SAMPLES_M, EDGES_1B, VERTICES_M
from .project import pitch_to_image
from .types import CalibStatus, Calibration, Keypoints

KP_CONF_THRESHOLD = 0.5
MIN_POINTS = 4
RANSAC_THRESH_PX = 10.0
MIN_SPREAD_RATIO = 0.05
MIN_HULL_AREA_FRAC = 0.01
MAX_NORM_COND = 1e7
MAX_REPROJ_PX = 8.0
MAX_LINE_DIST = 9.0  # thousandths of image width; good fits score 1-5, wrong labels 13-32
MIN_LINE_SAMPLES = 50


def select_correspondences(
    kps: Keypoints, conf_thr: float = KP_CONF_THRESHOLD
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xy = np.asarray(kps.xy, dtype=np.float64)
    conf = np.asarray(kps.conf, dtype=np.float64)
    finite = np.all(np.isfinite(xy), axis=1)
    mask = (conf >= conf_thr) & finite
    return xy[mask], np.asarray(VERTICES_M, dtype=np.float64)[mask], mask


def fit_homography(
    img_pts: np.ndarray, pitch_pts: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, float]:
    """Fit pitch -> image homography with RANSAC; return (H_p2i, H_i2p, inliers, mean reproj px)."""
    img_pts = np.asarray(img_pts, dtype=np.float64)
    pitch_pts = np.asarray(pitch_pts, dtype=np.float64)
    k = img_pts.shape[0]

    def fail():
        return None, None, np.zeros(k, dtype=bool), float("nan")

    if k < MIN_POINTS:
        return fail()
    H_p2i, mask = cv2.findHomography(pitch_pts, img_pts, cv2.RANSAC, RANSAC_THRESH_PX)
    if H_p2i is None:
        return fail()
    H_p2i = np.asarray(H_p2i, dtype=np.float64)
    if not np.all(np.isfinite(H_p2i)) or abs(H_p2i[2, 2]) < 1e-12:
        return fail()
    H_p2i = H_p2i / H_p2i[2, 2]
    if np.linalg.matrix_rank(H_p2i) < 3:
        return fail()
    try:
        H_i2p = np.linalg.inv(H_p2i)
    except np.linalg.LinAlgError:
        return fail()
    if not np.all(np.isfinite(H_i2p)) or abs(H_i2p[2, 2]) < 1e-12:
        return fail()
    H_i2p = H_i2p / H_i2p[2, 2]

    inliers = np.zeros(k, dtype=bool) if mask is None else np.asarray(mask, dtype=bool).reshape(k)
    if inliers.sum() == 0:
        reproj = float("nan")
    else:
        proj = pitch_to_image(H_p2i, pitch_pts[inliers])
        reproj = float(np.mean(np.linalg.norm(proj - img_pts[inliers], axis=1)))
    return H_p2i, H_i2p, inliers, reproj


def check_point_geometry(img_pts: np.ndarray, image_shape: tuple[int, ...]) -> tuple[str, ...]:
    img_pts = np.asarray(img_pts, dtype=np.float64)
    k = img_pts.shape[0]
    if k < 3:
        return ("near_collinear", "clustered")
    h, w = image_shape[:2]
    flags: list[str] = []
    centred = img_pts - img_pts.mean(axis=0)
    s = np.linalg.svd(centred, compute_uv=False)
    if s[0] == 0 or s[1] / s[0] < MIN_SPREAD_RATIO:
        flags.append("near_collinear")
    hull = cv2.convexHull(img_pts.astype(np.float32))
    if cv2.contourArea(hull) / (h * w) < MIN_HULL_AREA_FRAC:
        flags.append("clustered")
    return tuple(flags)


def _hartley_normalizer(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    c = pts.mean(axis=0)
    mean_dist = float(np.linalg.norm(pts - c, axis=1).mean())
    scale = np.sqrt(2.0) / mean_dist if mean_dist != 0 else 1.0
    return np.array(
        [[scale, 0.0, -scale * c[0]], [0.0, scale, -scale * c[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def normalized_condition(H_p2i: np.ndarray, img_pts: np.ndarray, pitch_pts: np.ndarray) -> float:
    T_img = _hartley_normalizer(img_pts)
    T_pitch = _hartley_normalizer(pitch_pts)
    Hn = T_img @ np.asarray(H_p2i, dtype=np.float64) @ np.linalg.inv(T_pitch)
    cond = np.linalg.cond(Hn)
    return float(cond) if np.isfinite(cond) else float("inf")


def line_distance_map(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(distance in px to the nearest painted-line pixel, playable-grass mask)."""
    w = frame.shape[1]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grass = ((hsv[..., 0] >= 28) & (hsv[..., 0] <= 95) & (hsv[..., 1] >= 40)).astype(np.uint8)
    k = max(5, w // 40) | 1
    field = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kk = max(3, w // 120) | 1
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kk, kk)))
    white = (tophat > 20) & (hsv[..., 1] < 85) & (field > 0)
    dist = cv2.distanceTransform((~white).astype(np.uint8), cv2.DIST_L2, 3)
    return dist, field


def line_distance(frame: np.ndarray, H_p2i: np.ndarray) -> float:
    """Median projected-line distance to painted lines, in 1/1000 of image width.

    Returns nan when too few projected points fall on grass (the check cannot judge).
    """
    w = frame.shape[1]
    dist, field = line_distance_map(frame)
    h = dist.shape[0]
    p = pitch_to_image(H_p2i, EDGE_SAMPLES_M)
    inside = np.isfinite(p).all(axis=1) & (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    q = p[inside].astype(int)
    q = q[field[q[:, 1], q[:, 0]] > 0]
    if len(q) < MIN_LINE_SAMPLES:
        return float("nan")
    return float(np.median(dist[q[:, 1], q[:, 0]]) / w * 1000.0)


def _inverse(H_p2i: np.ndarray) -> np.ndarray:
    H_i2p = np.linalg.inv(H_p2i)
    return H_i2p / H_i2p[2, 2]


def calibrate_single(
    frame: np.ndarray, keypoints: Keypoints, check_lines: bool = True, *, manual: bool = False
) -> Calibration:
    """Fit & validate a homography for one frame.

    check_lines=True enforces the painted-line agreement check (automatic modes).
    check_lines=False skips the check as a failure condition (manual / user-confirmed
    landmarks); the score is still computed for display.
    """
    kps = keypoints
    img_pts, pitch_pts, mask = select_correspondences(kps)
    no_inliers = np.zeros(len(mask), dtype=bool)

    def failed(*flags: str, inliers: np.ndarray = no_inliers, reproj: float = float("nan"),
               score: float = float("nan")) -> Calibration:
        return Calibration(None, None, CalibStatus.FAILED, flags, kps, inliers, reproj, score, None)

    if len(img_pts) < MIN_POINTS:
        return failed("few_points")
    geom = check_point_geometry(img_pts, frame.shape)
    if geom:
        return failed(*geom)
    H_p2i, H_i2p, inliers, reproj = fit_homography(img_pts, pitch_pts)
    full_inliers = no_inliers.copy()
    full_inliers[np.flatnonzero(mask)] = inliers
    if H_p2i is None or H_i2p is None:
        return failed("ill_conditioned")
    if inliers.sum() < MIN_POINTS:
        return failed("few_points", inliers=full_inliers, reproj=reproj)
    score = line_distance(frame, H_p2i)
    if normalized_condition(H_p2i, img_pts[inliers], pitch_pts[inliers]) > MAX_NORM_COND:
        return failed("ill_conditioned", inliers=full_inliers, reproj=reproj, score=score)
    if reproj > MAX_REPROJ_PX:
        return failed("high_reproj", inliers=full_inliers, reproj=reproj, score=score)
    line_ok: bool | None = None if np.isnan(score) else (score <= MAX_LINE_DIST)
    if check_lines and line_ok is False:
        return failed("line_mismatch", inliers=full_inliers, reproj=reproj, score=score)
    return Calibration(
        H_p2i, H_i2p, CalibStatus.OK, (), kps, full_inliers, float(reproj), float(score), line_ok
    )


def keypoints_from_points(points: dict[int, tuple[float, float]], n: int = 32) -> Keypoints:
    """Build a Keypoints set (conf 1.0 on active landmarks, 0.0 elsewhere)."""
    xy = np.zeros((n, 2), dtype=np.float64)
    conf = np.zeros(n, dtype=np.float64)
    for idx, (x, y) in points.items():
        i = int(idx)
        if not 0 <= i < n:
            raise ValueError(f"landmark index out of range: {i}")
        xy[i] = (float(x), float(y))
        conf[i] = 1.0
    return Keypoints(xy=xy, conf=conf)


def with_manual_points(
    base: Keypoints, points: dict[int, tuple[float, float]], removed: set[int] | None = None
) -> Keypoints:
    removed = removed or set()
    xy = np.array(base.xy, dtype=np.float64, copy=True)
    conf = np.array(base.conf, dtype=np.float64, copy=True)
    for i in removed:
        conf[int(i)] = 0.0
    for i, (x, y) in points.items():
        j = int(i)
        xy[j] = (float(x), float(y))
        conf[j] = 1.0
    return Keypoints(xy=xy, conf=conf)
