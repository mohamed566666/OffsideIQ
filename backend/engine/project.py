"""Ground-point extraction and image <-> pitch projection helpers."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np


def bottom_center(boxes: np.ndarray) -> np.ndarray:
    """Bottom-centre of each xyxy box: ((x1+x2)/2, y2)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2.0, boxes[:, 3]], axis=1)


def centroid(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2.0, (boxes[:, 1] + boxes[:, 3]) / 2.0], axis=1)


GROUND_POINTS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "bottom_center": bottom_center,
    "centroid": centroid,
}


def _project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    H = np.asarray(H, dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 2)
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    out = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H)
    return out.reshape(-1, 2)


def image_to_pitch(H_i2p: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return _project(H_i2p, pts)


def pitch_to_image(H_p2i: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return _project(H_p2i, pts)


def select_player(boxes: np.ndarray, click_xy: np.ndarray, max_dist_px: float = 50.0) -> int | None:
    """Index of the box containing the click (smallest wins), else nearest bottom-centre."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if boxes.shape[0] == 0:
        return None
    click = np.asarray(click_xy, dtype=np.float64).reshape(2)
    inside = (
        (boxes[:, 0] <= click[0])
        & (click[0] <= boxes[:, 2])
        & (boxes[:, 1] <= click[1])
        & (click[1] <= boxes[:, 3])
    )
    if inside.any():
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        candidates = np.flatnonzero(inside)
        return int(candidates[np.argmin(areas[candidates])])
    dist = np.linalg.norm(bottom_center(boxes) - click, axis=1)
    i = int(np.argmin(dist))
    return i if dist[i] <= max_dist_px else None


def clip_segment(
    p1: np.ndarray, p2: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Clip a 2-D segment to the image rectangle [0, width] x [0, height]."""
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    if not np.isfinite(p1).all() or not np.isfinite(p2).all():
        return None
    # Liang-Barsky clipping (works in continuous float coordinates).
    d = p2 - p1
    t0, t1 = 0.0, 1.0
    for p, q in ((-d[0], p1[0]), (d[0], width - p1[0]), (-d[1], p1[1]), (d[1], height - p1[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return None
                t0 = max(t0, r)
            else:
                if r < t0:
                    return None
                t1 = min(t1, r)
    if t0 > t1:
        return None
    return p1 + t0 * d, p1 + t1 * d


def project_pitch_segment(
    H_p2i: np.ndarray, a_m: tuple[float, float] | np.ndarray, b_m: tuple[float, float] | np.ndarray,
    image_shape: tuple[int, ...],
) -> list[list[float]] | None:
    """Project a metric pitch segment to the image, clipped to the image. Returns [[x1,y1],[x2,y2]] or None."""
    h, w = image_shape[:2]
    pts = pitch_to_image(H_p2i, np.asarray([a_m, b_m], dtype=np.float64))
    if not np.isfinite(pts).all():
        return None
    # Reject points behind a projective camera / absurdly far away.
    clipped = clip_segment(pts[0], pts[1], w, h)
    if clipped is None:
        return None
    return [[round(float(v), 2) for v in clipped[0]], [round(float(v), 2) for v in clipped[1]]]


def clip_polyline(
    pts_px: np.ndarray, width: int, height: int
) -> list[list[list[float]]]:
    """Clip a projected polyline into the image, returning contiguous visible pieces."""
    pieces: list[list[list[float]]] = []
    current: list[list[float]] = []
    for i in range(len(pts_px) - 1):
        a, b = pts_px[i], pts_px[i + 1]
        seg = clip_segment(a, b, width, height)
        if seg is None:
            if current:
                if len(current) >= 2:
                    pieces.append(current)
                current = []
            continue
        ca, cb = seg
        if not current:
            current = [[round(float(v), 2) for v in ca], [round(float(v), 2) for v in cb]]
        else:
            # Extend if this piece continues from the previous clipped end.
            prev = current[-1]
            if abs(prev[0] - ca[0]) < 0.75 and abs(prev[1] - ca[1]) < 0.75:
                current.append([round(float(v), 2) for v in cb])
            else:
                if len(current) >= 2:
                    pieces.append(current)
                current = [[round(float(v), 2) for v in ca], [round(float(v), 2) for v in cb]]
        # If the original point b was outside the image, this piece ends here.
        if not (0 <= b[0] <= width and 0 <= b[1] <= height):
            if len(current) >= 2:
                pieces.append(current)
            current = []
    if len(current) >= 2:
        pieces.append(current)
    return pieces
