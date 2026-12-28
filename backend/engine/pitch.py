"""Pitch geometry for a UEFA/FIFA standard 105 x 68 m football pitch.

The 32 pitch landmarks follow the ordering used by the football-field-detection
keypoint model and by PnLCalib (via roboflow/sports' SoccerPitchConfiguration).
All public coordinates are in metres; x runs along the length (0 = left goal
line, 105 = right goal line), y across the width (0 = top touchline, 68 = bottom).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
PENALTY_BOX_LENGTH_M = 16.5
PENALTY_BOX_WIDTH_M = 40.32
GOAL_BOX_LENGTH_M = 5.5
GOAL_BOX_WIDTH_M = 18.32
PENALTY_SPOT_M = 11.0
CENTRE_CIRCLE_RADIUS_M = 9.15
HALFWAY_X_M = PITCH_LENGTH_M / 2.0

_SPOT_ARC_HALF_CHORD = float(
    np.sqrt(CENTRE_CIRCLE_RADIUS_M**2 - (PENALTY_BOX_LENGTH_M - PENALTY_SPOT_M) ** 2)
)


def _vertices() -> np.ndarray:
    """32 pitch landmarks (metres), in the order of the keypoint model."""
    w, l = PITCH_WIDTH_M, PITCH_LENGTH_M
    pw, pbw = PENALTY_BOX_WIDTH_M, PENALTY_BOX_WIDTH_M
    gw, gbw = GOAL_BOX_WIDTH_M, GOAL_BOX_WIDTH_M
    pl, gl = PENALTY_BOX_LENGTH_M, GOAL_BOX_LENGTH_M
    cy = w / 2.0
    pts = [
        (0.0, 0.0),                                   # 0  left corner, top
        (0.0, (w - pbw) / 2.0),                        # 1  left goal line x penalty area, top
        (0.0, (w - gbw) / 2.0),                        # 2  left goal line x goal area, top
        (0.0, (w + gbw) / 2.0),                        # 3  left goal line x goal area, bottom
        (0.0, (w + pbw) / 2.0),                        # 4  left goal line x penalty area, bottom
        (0.0, w),                                      # 5  left corner, bottom
        (gl, (w - gbw) / 2.0),                         # 6  left goal area, front top
        (gl, (w + gbw) / 2.0),                         # 7  left goal area, front bottom
        (PENALTY_SPOT_M, cy),                          # 8  left penalty spot
        (pl, (w - pw) / 2.0),                          # 9  left penalty area, front top
        (pl, cy - _SPOT_ARC_HALF_CHORD),               # 10 left penalty arc x front edge, top
        (pl, cy + _SPOT_ARC_HALF_CHORD),               # 11 left penalty arc x front edge, bottom
        (pl, (w + pw) / 2.0),                          # 12 left penalty area, front bottom
        (l / 2.0, 0.0),                                # 13 halfway x touchline, top
        (l / 2.0, cy - CENTRE_CIRCLE_RADIUS_M),        # 14 halfway x centre circle, top
        (l / 2.0, cy + CENTRE_CIRCLE_RADIUS_M),        # 15 halfway x centre circle, bottom
        (l / 2.0, w),                                  # 16 halfway x touchline, bottom
        (l - pl, (w - pw) / 2.0),                      # 17 right penalty area, front top
        (l - pl, cy - _SPOT_ARC_HALF_CHORD),           # 18 right penalty arc x front edge, top
        (l - pl, cy + _SPOT_ARC_HALF_CHORD),           # 19 right penalty arc x front edge, bottom
        (l - pl, (w + pw) / 2.0),                      # 20 right penalty area, front bottom
        (l - PENALTY_SPOT_M, cy),                      # 21 right penalty spot
        (l - gl, (w - gbw) / 2.0),                     # 22 right goal area, front top
        (l - gl, (w + gbw) / 2.0),                     # 23 right goal area, front bottom
        (l, 0.0),                                      # 24 right corner, top
        (l, (w - pbw) / 2.0),                          # 25 right goal line x penalty area, top
        (l, (w - gbw) / 2.0),                          # 26 right goal line x goal area, top
        (l, (w + gbw) / 2.0),                          # 27 right goal line x goal area, bottom
        (l, (w + pbw) / 2.0),                          # 28 right goal line x penalty area, bottom
        (l, w),                                        # 29 right corner, bottom
        (l / 2.0 - CENTRE_CIRCLE_RADIUS_M, cy),        # 30 centre circle, left point
        (l / 2.0 + CENTRE_CIRCLE_RADIUS_M, cy),        # 31 centre circle, right point
    ]
    return np.asarray(pts, dtype=np.float64)


@dataclass(frozen=True)
class PitchSpec:
    length: float = PITCH_LENGTH_M
    width: float = PITCH_WIDTH_M
    vertices: np.ndarray = None  # type: ignore[assignment]
    edges: tuple[tuple[int, int], ...] = ()  # 1-based, as in the sports config
    names: tuple[str, ...] = ()


# 1-based edges, matching SoccerPitchConfiguration.edges (used by PnLCalib's line check).
EDGES_1B: tuple[tuple[int, int], ...] = (
    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8),
    (10, 11), (11, 12), (12, 13), (14, 15), (15, 16), (16, 17),
    (18, 19), (19, 20), (20, 21), (23, 24),
    (25, 26), (26, 27), (27, 28), (28, 29), (29, 30),
    (1, 14), (2, 10), (3, 7), (4, 8), (5, 13), (6, 17),
    (14, 25), (18, 26), (23, 27), (24, 28), (21, 29), (17, 30),
)

LANDMARK_NAMES: tuple[str, ...] = (
    "Left corner · top touchline",
    "Left goal line × penalty area · top",
    "Left goal line × goal area · top",
    "Left goal line × goal area · bottom",
    "Left goal line × penalty area · bottom",
    "Left corner · bottom touchline",
    "Left goal area · front top corner",
    "Left goal area · front bottom corner",
    "Left penalty spot",
    "Left penalty area · front top corner",
    "Left penalty arc × penalty area · top",
    "Left penalty arc × penalty area · bottom",
    "Left penalty area · front bottom corner",
    "Halfway line × top touchline",
    "Halfway line × centre circle · top",
    "Halfway line × centre circle · bottom",
    "Halfway line × bottom touchline",
    "Right penalty area · front top corner",
    "Right penalty arc × penalty area · top",
    "Right penalty arc × penalty area · bottom",
    "Right penalty area · front bottom corner",
    "Right penalty spot",
    "Right goal area · front top corner",
    "Right goal area · front bottom corner",
    "Right corner · top touchline",
    "Right goal line × penalty area · top",
    "Right goal line × goal area · top",
    "Right goal line × goal area · bottom",
    "Right goal line × penalty area · bottom",
    "Right corner · bottom touchline",
    "Centre circle · left point",
    "Centre circle · right point",
)

VERTICES_M: np.ndarray = _vertices()

PITCH = PitchSpec(
    vertices=VERTICES_M,
    edges=EDGES_1B,
    names=LANDMARK_NAMES,
)


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int = 28) -> np.ndarray:
    th = np.linspace(a0, a1, n)
    return np.column_stack([cx + r * np.cos(th), cy + r * np.sin(th)])


def _pitch_markings() -> list[np.ndarray]:
    """Visible pitch markings as metric polylines (straight lines + arcs)."""
    marks: list[np.ndarray] = []
    for i, j in EDGES_1B:
        marks.append(VERTICES_M[[i - 1, j - 1]])
    # Centre circle.
    marks.append(_arc(HALFWAY_X_M, PITCH_WIDTH_M / 2.0, CENTRE_CIRCLE_RADIUS_M, 0.0, 2 * np.pi, 64))
    # Penalty arcs (only the portion outside the penalty area).
    half_angle = float(np.arccos((PENALTY_BOX_LENGTH_M - PENALTY_SPOT_M) / CENTRE_CIRCLE_RADIUS_M))
    marks.append(_arc(PENALTY_SPOT_M, PITCH_WIDTH_M / 2.0, CENTRE_CIRCLE_RADIUS_M, -half_angle, half_angle))
    marks.append(
        _arc(PITCH_LENGTH_M - PENALTY_SPOT_M, PITCH_WIDTH_M / 2.0, CENTRE_CIRCLE_RADIUS_M,
             np.pi - half_angle, np.pi + half_angle)
    )
    # Corner arcs (1 m).
    r = 1.0
    marks.append(_arc(0.0, 0.0, r, 0.0, np.pi / 2, 10))
    marks.append(_arc(0.0, PITCH_WIDTH_M, r, -np.pi / 2, 0.0, 10))
    marks.append(_arc(PITCH_LENGTH_M, 0.0, r, np.pi / 2, np.pi, 10))
    marks.append(_arc(PITCH_LENGTH_M, PITCH_WIDTH_M, r, np.pi, 1.5 * np.pi, 10))
    return marks


MARKINGS_M: list[np.ndarray] = _pitch_markings()


def edge_samples(step_m: float = 0.5) -> np.ndarray:
    """Points sampled along every pitch edge (for the painted-line check)."""
    pts = []
    for i, j in EDGES_1B:
        a, b = VERTICES_M[i - 1], VERTICES_M[j - 1]
        n = max(2, int(np.linalg.norm(b - a) / step_m))
        pts.append(a + (b - a) * np.linspace(0.0, 1.0, n)[:, None])
    return np.vstack(pts)


EDGE_SAMPLES_M: np.ndarray = edge_samples()
