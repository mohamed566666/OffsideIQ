"""Team split from shirt colour, goalkeeper assignment and attack-direction helpers."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .types import FrameDetections

NO_TEAM = -1

OUTLIER_FRAC = 0.15
OUTLIER_SPREAD = 3.0
OUTLIER_RATIO = 0.4


def player_crops(frame: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
    h, w = frame.shape[:2]
    crops = []
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=np.float64).reshape(-1, 4):
        x1, x2 = int(max(0, np.floor(x1))), int(min(w, np.ceil(x2)))
        y1, y2 = int(max(0, np.floor(y1))), int(min(h, np.ceil(y2)))
        crops.append(frame[y1:y2, x1:x2])
    return crops


def _shirt_colour(crop: np.ndarray) -> np.ndarray:
    """Median Lab colour of the torso, ignoring grass-green background pixels."""
    h, w = crop.shape[:2]
    y0, y1 = int(0.18 * h), max(int(0.55 * h), int(0.18 * h) + 1)
    x0, x1 = int(0.22 * w), max(int(0.78 * w), int(0.22 * w) + 1)
    torso = crop[y0:y1, x0:x1]
    if torso.size == 0:
        return np.array([128.0, 128.0, 128.0])
    lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    # OpenCV 8-bit Lab: green vegetation has a* < 124 and b* > 131.
    not_grass = ~((lab[:, 1] < 123.5) & (lab[:, 2] > 132.0))
    # Drop deep shadow pixels, which carry little colour information.
    keep = not_grass & (lab[:, 0] > 22)
    pts = lab[keep] if keep.sum() >= max(8, int(0.12 * len(lab))) else lab[not_grass]
    if len(pts) < 4:
        pts = lab
    return np.median(pts, axis=0)


def _feature(lab: np.ndarray) -> np.ndarray:
    # Emphasise chromaticity over lightness so floodlit and shaded kits still match.
    out = np.array(lab, dtype=np.float64, copy=True)
    out[:, 0] *= 0.45
    out[:, 1:] *= 1.35
    return out


def _two_teams(colours: np.ndarray) -> np.ndarray:
    feats = _feature(colours)
    two = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(feats)
    if len(colours) < 5:
        return two.astype(np.int64)
    three = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(feats)
    sizes = np.bincount(three, minlength=3)
    small = int(np.argmin(sizes))
    if sizes[small] > max(1, round(OUTLIER_FRAC * len(colours))):
        return two.astype(np.int64)
    teams = [c for c in range(3) if c != small]
    out = np.full(len(colours), NO_TEAM, dtype=np.int64)
    out[three == teams[0]], out[three == teams[1]] = 0, 1
    centres = [feats[out == t].mean(axis=0) for t in (0, 1)]
    spreads = [np.linalg.norm(feats[out == t] - centres[t], axis=1).mean() + 1e-6 for t in (0, 1)]
    for i in np.flatnonzero(three == small):
        dist = [float(np.linalg.norm(feats[i] - centres[t])) for t in (0, 1)]
        near = int(np.argmin(dist))
        if dist[near] / spreads[near] <= OUTLIER_SPREAD or dist[near] <= OUTLIER_RATIO * dist[1 - near]:
            out[i] = near
    return out


def split_by_colour(frame: np.ndarray, detections: FrameDetections) -> np.ndarray:
    """Team id per detection: 0/1 for outfield players, -1 for everything else."""
    ids = np.full(len(detections), NO_TEAM, dtype=np.int64)
    player_idx = np.array([i for i, c in enumerate(detections.classes) if c == "player"], dtype=np.int64)
    if len(player_idx) < 2:
        return ids
    crops = player_crops(frame, detections.boxes[player_idx])
    colours = np.array([_shirt_colour(c) if c.size else np.array([128.0, 128.0, 128.0]) for c in crops])
    ids[player_idx] = _two_teams(colours)
    return ids


def assign_goalkeepers(
    gk_xy: np.ndarray, outfield_xy: np.ndarray, outfield_team: np.ndarray
) -> np.ndarray:
    gk_xy = np.asarray(gk_xy, dtype=np.float64).reshape(-1, 2)
    outfield_xy = np.asarray(outfield_xy, dtype=np.float64).reshape(-1, 2)
    outfield_team = np.asarray(outfield_team, dtype=np.int64).reshape(-1)
    g = gk_xy.shape[0]
    if g == 0:
        return np.empty((0,), dtype=np.int64)
    centroids = {}
    for team in (0, 1):
        mask = outfield_team == team
        if mask.any():
            centroids[team] = outfield_xy[mask].mean(axis=0)
    if not centroids:
        return np.full(g, NO_TEAM, dtype=np.int64)
    if len(centroids) == 1:
        return np.full(g, next(iter(centroids)), dtype=np.int64)
    c0, c1 = centroids[0], centroids[1]
    d0 = np.linalg.norm(gk_xy - c0, axis=1)
    d1 = np.linalg.norm(gk_xy - c1, axis=1)
    return np.where(d0 <= d1, 0, 1).astype(np.int64)


def assign_teams(
    frame: np.ndarray, detections: FrameDetections, pitch_xy: np.ndarray | None
) -> np.ndarray:
    """Full team ids: colour-cluster outfield players, then assign each goalkeeper to the nearer team."""
    ids = split_by_colour(frame, detections)
    if pitch_xy is None:
        return ids
    is_player = np.array([c == "player" for c in detections.classes], dtype=bool)
    is_gk = np.array([c == "goalkeeper" for c in detections.classes], dtype=bool)
    valid = np.isfinite(pitch_xy).all(axis=1)
    outfield = is_player & (ids != NO_TEAM) & valid
    gks = np.flatnonzero(is_gk & valid)
    if len(gks) and outfield.any():
        ids[gks] = assign_goalkeepers(
            pitch_xy[gks], pitch_xy[outfield], ids[outfield]
        )
    return ids


def infer_attack_direction(
    def_outfield_xy: np.ndarray, def_gk_xy: np.ndarray | None, pitch_length: float
) -> tuple[int, str]:
    """Direction (+1 towards x=length, -1 towards x=0) the defending team's goal is at."""
    half = float(pitch_length) / 2.0
    if def_gk_xy is not None:
        gk = np.asarray(def_gk_xy, dtype=np.float64).reshape(-1, 2)
        return (1 if gk[0, 0] > half else -1), "defending_goalkeeper"
    outfield = np.asarray(def_outfield_xy, dtype=np.float64).reshape(-1, 2)
    if outfield.shape[0] == 0:
        raise ValueError("no goalkeeper and no defending outfield players")
    return (1 if outfield[:, 0].mean() > half else -1), "defending_team_mean_x"
