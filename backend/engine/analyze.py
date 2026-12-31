"""Offside analysis: turn cached detections + calibration into a full decision payload."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .calibrate import (
    KP_CONF_THRESHOLD,
    MAX_LINE_DIST,
    MIN_POINTS,
    calibrate_single,
    keypoints_from_points,
)
from .detect import DetectorHub
from .offside import RESTART_LABELS, depth_of, decide_offside
from .pitch import (
    HALFWAY_X_M,
    LANDMARK_NAMES,
    MARKINGS_M,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    VERTICES_M,
)
from .project import bottom_center, clip_polyline, clip_segment, image_to_pitch
from .teams import NO_TEAM, assign_goalkeepers, infer_attack_direction
from .types import (
    CalibStatus,
    Calibration,
    FrameDetections,
    Keypoints,
    MarginEstimate,
    OffsideDecision,
    SessionState,
    Verdict,
)
from .uncertainty import N_SAMPLES, estimate_margin, tolerance_from

BALL_SPOT_EXCLUSION_M = 1.0
PENALTY_AREA_DEPTH_M = 16.5
LINE_SHIFT_LIMIT_M = 3.0  # maximum manual nudge of the offside line (metres)
SPOTS_M = np.array(
    [VERTICES_M[8], VERTICES_M[21], [PITCH_LENGTH_M / 2.0, PITCH_WIDTH_M / 2.0]], dtype=np.float64
)


@dataclass
class AnalyzeOptions:
    receiver_id: int | None = None
    defender_id: int | None = None
    direction: str = "auto"        # auto | screen_left | screen_right
    restart: str = "open_play"     # open_play | goal_kick | throw_in | corner_kick
    line_shift_m: float = 0.0      # manual nudge of the offside line along the attack direction (+ = toward goal)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AnalyzeOptions":
        data = data or {}
        direction = str(data.get("direction") or "auto")
        if direction not in ("auto", "screen_left", "screen_right"):
            direction = "auto"
        restart = str(data.get("restart") or "open_play")
        if restart not in RESTART_LABELS:
            restart = "open_play"
        try:
            line_shift = float(data.get("line_shift_m") or 0.0)
            if not np.isfinite(line_shift):
                line_shift = 0.0
        except (TypeError, ValueError):
            line_shift = 0.0
        line_shift = float(np.clip(round(line_shift, 2), -LINE_SHIFT_LIMIT_M, LINE_SHIFT_LIMIT_M))

        def as_index(value):
            if value is None or value == "":
                return None
            try:
                return int(value)
            except (TypeError, ValueError):
                return None

        return cls(
            receiver_id=as_index(data.get("receiver_id")),
            defender_id=as_index(data.get("defender_id")),
            direction=direction,
            restart=restart,
            line_shift_m=line_shift,
        )


# ---------------------------------------------------------------------------
# Calibration orchestration & session preparation
# ---------------------------------------------------------------------------


def compute_auto_calibration(
    frame: np.ndarray, hub: DetectorHub
) -> tuple[Keypoints, Calibration, str]:
    """PnLCalib first (best cross-broadcast accuracy), YOLO pitch landmarks as fallback."""
    attempts: list[tuple[Keypoints, Calibration, str]] = []
    pnl = hub.pnlcalib
    if pnl is not None:
        try:
            kps = pnl.detect(frame)
            cal = calibrate_single(frame, kps, check_lines=True)
            attempts.append((kps, cal, "pnlcalib"))
            if cal.status == CalibStatus.OK:
                return kps, cal, "pnlcalib"
        except Exception:
            pass
    try:
        kps = hub.pitch_keypoints.detect(frame)
        cal = calibrate_single(frame, kps, check_lines=True)
        attempts.append((kps, cal, "yolo"))
        if cal.status == CalibStatus.OK:
            return kps, cal, "yolo"
    except Exception:
        pass
    # Sparse-marking views (wide tactical cameras, close-ups with only arcs/lines
    # visible): fit the camera directly to the painted pitch geometry.
    try:
        from .geometric_calib import calibrate_geometric

        gcal = calibrate_geometric(frame)
        if gcal is not None and gcal.status == CalibStatus.OK:
            return gcal.keypoints, gcal, "geometric"
    except Exception:
        pass
    # Last automatic attempt: aggressively augmented nano pitch model (optional weights
    # produced by scripts/train_aggressive.py).
    try:
        agg = hub.pitch_keypoints_agg
        if agg is not None:
            kps = agg.detect(frame)
            cal = calibrate_single(frame, kps, check_lines=True)
            attempts.append((kps, cal, "agg_pitch"))
            if cal.status == CalibStatus.OK and np.isfinite(cal.line_score) and cal.line_score <= 5.0:
                return kps, cal, "agg_pitch"
    except Exception:
        pass
    if not attempts:
        empty = Keypoints(xy=np.zeros((32, 2)), conf=np.zeros(32))
        return empty, calibrate_single(frame, empty, check_lines=True), "none"
    # Keep the most informative failed attempt for manual editing.
    attempts.sort(key=lambda a: int((a[0].conf >= KP_CONF_THRESHOLD).sum()), reverse=True)
    return attempts[0]


def prepare_session(
    session_id: str, image_path: str, frame: np.ndarray, hub: DetectorHub,
    *, demo_slug: str | None = None, title: str | None = None,
) -> SessionState:
    detections = hub.players.detect(frame)
    fallback_detector = bool(getattr(hub.players, "last_fallback", False))
    auto_kps, auto_cal, source = compute_auto_calibration(frame, hub)
    # Shirt-colour clustering does not depend on camera calibration.
    base_ids = _split_teams_only(frame, detections)
    return SessionState(
        id=session_id,
        image_path=image_path,
        image_shape=(int(frame.shape[0]), int(frame.shape[1])),
        detections=detections,
        base_team_ids=base_ids,
        auto_keypoints=auto_kps,
        auto_calibration=auto_cal,
        auto_calib_source=source,
        demo_slug=demo_slug,
        title=title,
        extra={"fallback_detector": fallback_detector},
    )


def _split_teams_only(frame: np.ndarray, detections: FrameDetections) -> np.ndarray:
    from .teams import split_by_colour

    return split_by_colour(frame, detections)


def _pitch_xy(detections: FrameDetections, calib: Calibration) -> np.ndarray:
    xy = np.full((len(detections), 2), np.nan, dtype=np.float64)
    if calib.H_i2p is None or len(detections) == 0:
        return xy
    pts = image_to_pitch(calib.H_i2p, bottom_center(detections.boxes))
    finite = np.isfinite(pts).all(axis=1)
    pts[~finite] = np.nan
    return pts


def _valid_xy(pitch_xy: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return (
            np.isfinite(pitch_xy).all(axis=1)
            & (pitch_xy[:, 0] > -4.0) & (pitch_xy[:, 0] < PITCH_LENGTH_M + 4.0)
            & (pitch_xy[:, 1] > -4.0) & (pitch_xy[:, 1] < PITCH_WIDTH_M + 4.0)
        )


def _refresh_team_ids(
    session: SessionState, pitch_xy: np.ndarray, classes: np.ndarray | None = None
) -> np.ndarray:
    ids = session.base_team_ids.copy()
    det = session.detections
    if classes is None:
        classes = np.asarray(det.classes)
    valid = _valid_xy(pitch_xy)
    is_player = classes == "player"
    is_gk = classes == "goalkeeper"
    outfield = is_player & (ids != NO_TEAM) & valid
    gks = np.flatnonzero(is_gk & valid)
    if len(gks) and outfield.any():
        ids[gks] = assign_goalkeepers(pitch_xy[gks], pitch_xy[outfield], ids[outfield])
    return ids


def _active_calibration(session: SessionState) -> tuple[Calibration, Keypoints, str]:
    if session.manual_keypoints is not None and session.manual_calibration is not None:
        kps = keypoints_from_points(session.manual_keypoints)
        return session.manual_calibration, kps, "manual"
    return session.auto_calibration, session.auto_keypoints, session.auto_calib_source


# ---------------------------------------------------------------------------
# Geometry helpers for rendering
# ---------------------------------------------------------------------------


def _visible_pitch_polyline(
    H_p2i: np.ndarray, poly: np.ndarray, shape: tuple[int, ...]
) -> list[list[list[float]]]:
    """Project a metric polyline, keeping only pieces in front of the camera and inside the image."""
    h, w = shape[:2]
    pts = np.asarray(poly, dtype=np.float64)
    hpts = np.column_stack([pts, np.ones(len(pts))]) @ H_p2i.T
    ws = hpts[:, 2]
    # A homography sign convention can differ; visible points have positive w relative to H[2,2].
    scale_sign = 1.0 if H_p2i[2, 2] >= 0 else -1.0
    vis = (ws * scale_sign) > 1e-9
    with np.errstate(divide="ignore", invalid="ignore"):
        px = hpts[:, :2] / ws[:, None]
    out: list[list[list[float]]] = []
    run: list[np.ndarray] = []

    def flush():
        nonlocal run
        if len(run) >= 2:
            out.extend(clip_polyline(np.asarray(run), w, h))
        run = []

    for i in range(len(px)):
        if vis[i] and np.isfinite(px[i]).all() and abs(px[i]).max() < 1e6:
            run.append(px[i])
        else:
            flush()
    flush()
    return out


def _visible_pitch_segment(
    H_p2i: np.ndarray, x_m: float, shape: tuple[int, ...]
) -> list[list[float]] | None:
    h, w = shape[:2]
    a = np.array([[x_m, 0.0, 1.0]])
    b = np.array([[x_m, PITCH_WIDTH_M, 1.0]])
    sig = 1.0 if H_p2i[2, 2] >= 0 else -1.0
    ha, hb = a @ H_p2i.T, b @ H_p2i.T
    if ha[0, 2] * sig <= 1e-9 or hb[0, 2] * sig <= 1e-9:
        return None
    pa, pb = ha[0, :2] / ha[0, 2], hb[0, :2] / hb[0, 2]
    seg = clip_segment(pa, pb, w, h)
    if seg is None:
        return None
    return [[round(float(v), 2) for v in seg[0]], [round(float(v), 2) for v in seg[1]]]


def _visible(H_p2i: np.ndarray, image_shape: tuple[int, ...], point: tuple[float, float]) -> bool:
    h, w = image_shape[:2]
    sig = 1.0 if H_p2i[2, 2] >= 0 else -1.0
    hp = H_p2i @ np.array([point[0], point[1], 1.0])
    if hp[2] * sig <= 1e-9:
        return False
    u, v = hp[0] / hp[2], hp[1] / hp[2]
    return bool(0 <= u < w and 0 <= v < h)


def _calibration_markings(calib: Calibration, shape: tuple[int, ...]) -> list[list[list[float]]]:
    if calib.H_p2i is None:
        return []
    pieces: list[list[list[float]]] = []
    for poly in MARKINGS_M:
        pieces.extend(_visible_pitch_polyline(calib.H_p2i, poly, shape))
    return pieces


# ---------------------------------------------------------------------------
# Decision context
# ---------------------------------------------------------------------------


@dataclass
class _Context:
    receiver: int
    attack_team: int
    attack_dir: int
    direction_basis: str
    defenders: np.ndarray            # detection indices (real players, in pitch-array order)
    virtual_keeper: np.ndarray | None
    ball: int | None
    ids: np.ndarray
    note: str | None = None


def _team_directions(
    team_ids: np.ndarray, classes: np.ndarray, pitch_xy: np.ndarray
) -> dict[int, tuple[int, str]]:
    """Plausible attacking direction per team (teams must attack opposite goals)."""
    valid = _valid_xy(pitch_xy)
    is_player = classes == "player"
    is_gk = classes == "goalkeeper"
    out: dict[int, tuple[int, str]] = {}
    raw: dict[int, int] = {}
    for team in (0, 1):
        opp_mask = (is_player | is_gk) & (team_ids == 1 - team) & valid
        if not opp_mask.any():
            continue
        opp_gk = opp_mask & is_gk
        if opp_gk.any():
            gx = pitch_xy[opp_gk, 0].mean()
            raw[team] = 1 if gx > PITCH_LENGTH_M / 2 else -1
        else:
            mx = pitch_xy[opp_mask & is_player, 0].mean()
            raw[team] = 1 if mx > PITCH_LENGTH_M / 2 else -1
    # If exactly one team has goalkeeper evidence, the other team must attack the other way.
    # (Using the mean x of an outfield team is unreliable when the whole play is in one half.)
    if len(raw) == 1:
        t_known, d_known = next(iter(raw.items()))
        out[t_known] = (d_known, "defending goalkeeper")
        out[1 - t_known] = (-d_known, "opposing goalkeeper")
        return out
    if 0 in raw and 1 in raw and raw[0] != raw[1]:
        out[0] = (raw[0], "defending goalkeeper")
        out[1] = (raw[1], "defending goalkeeper")
        return out
    # Inconsistent or missing goalkeeper evidence: fall back to team territory.
    cent = {}
    for team in (0, 1):
        mask = is_player & (team_ids == team) & valid
        if mask.any():
            cent[team] = float(pitch_xy[mask, 0].mean())
    if 0 in cent and 1 in cent:
        d0 = 1 if cent[0] < cent[1] else -1
        return {0: (d0, "team shape"), 1: (-d0, "team shape")}
    return out


def _pick_ball(classes: np.ndarray, confidences: np.ndarray, pitch_xy: np.ndarray) -> tuple[int | None, bool]:
    balls = np.flatnonzero(classes == "ball")
    if len(balls) == 0:
        return None, False
    valid = _valid_xy(pitch_xy)
    skipped = False
    for i in balls[np.argsort(-confidences[balls])]:
        if not valid[i]:
            skipped = True
            continue
        if np.linalg.norm(SPOTS_M - pitch_xy[i], axis=1).min() > BALL_SPOT_EXCLUSION_M:
            return int(i), skipped
        skipped = True
    return None, skipped


def _build_context(
    receiver: int,
    attack_dir: int,
    direction_basis: str,
    team_ids: np.ndarray,
    det: FrameDetections,
    pitch_xy: np.ndarray,
    calib: Calibration,
    shape: tuple[int, ...],
    ball_idx: int | None,
    defender_override: int | None = None,
) -> _Context | None:
    classes = np.asarray(det.classes)
    is_player = classes == "player"
    is_gk = classes == "goalkeeper"
    valid = _valid_xy(pitch_xy)
    attack_team = int(team_ids[receiver])
    if attack_team not in (0, 1) or not valid[receiver]:
        return None
    ids = team_ids.copy()
    goal_x = PITCH_LENGTH_M if attack_dir == 1 else 0.0
    keeper_candidates = is_gk | (is_player & (ids == NO_TEAM))
    with np.errstate(invalid="ignore"):
        in_defended = valid & (np.abs(pitch_xy[:, 0] - goal_x) <= PENALTY_AREA_DEPTH_M)
    ids[keeper_candidates] = NO_TEAM
    ids[keeper_candidates & in_defended] = 1 - attack_team
    virtual_keeper = None
    note = None

    if defender_override is not None:
        if not (0 <= defender_override < len(det)) or not valid[defender_override]:
            return None
        if classes[defender_override] not in ("player", "goalkeeper"):
            return None
        ids[defender_override] = 1 - attack_team
        defenders = np.array([defender_override], dtype=np.int64)
        # A keeper deeper than the chosen defender makes the chosen defender second-last.
        virtual_keeper = np.array([[goal_x, PITCH_WIDTH_M / 2.0]], dtype=np.float64)
        note = "A deeper goalkeeper is assumed so your chosen defender acts as the second-last opponent."
    else:
        defenders = np.flatnonzero((is_player | is_gk) & (ids == 1 - attack_team) & valid)
        has_box_keeper = bool((keeper_candidates & in_defended & valid).any())
        if not has_box_keeper and calib.H_p2i is not None:
            if not _visible(calib.H_p2i, shape, (goal_x, PITCH_WIDTH_M / 2.0)):
                virtual_keeper = np.array([[goal_x, PITCH_WIDTH_M / 2.0]], dtype=np.float64)
                note = "Goalkeeper is out of view — assumed to be on the goal line."
    return _Context(
        receiver=int(receiver),
        attack_team=attack_team,
        attack_dir=int(attack_dir),
        direction_basis=direction_basis,
        defenders=defenders,
        virtual_keeper=virtual_keeper,
        ball=ball_idx,
        ids=ids,
        note=note,
    )


def _defenders_xy(ctx: _Context, pitch_xy: np.ndarray) -> np.ndarray:
    parts = []
    if len(ctx.defenders):
        parts.append(pitch_xy[ctx.defenders])
    if ctx.virtual_keeper is not None:
        parts.append(ctx.virtual_keeper)
    if not parts:
        return np.empty((0, 2), dtype=np.float64)
    return np.vstack(parts)


def _context_decision(
    ctx: _Context, pitch_xy: np.ndarray, restart: str = "open_play", tolerance_m: float = 0.0,
    line_shift_m: float = 0.0,
) -> OffsideDecision:
    ball_xy = None if ctx.ball is None else pitch_xy[ctx.ball]
    return decide_offside(
        pitch_xy[ctx.receiver], ball_xy, _defenders_xy(ctx, pitch_xy), ctx.attack_dir,
        PITCH_LENGTH_M, restart=restart, tolerance_m=tolerance_m, line_shift_m=line_shift_m,
    )


def screen_to_pitch_direction(H_p2i: np.ndarray, image_shape: tuple[int, ...], side: str) -> int:
    """Pitch attack direction (+1 towards x=105) for an attack towards the left/right of the image."""
    h, w = image_shape[:2]
    H_i2p = np.linalg.inv(H_p2i)
    H_i2p = H_i2p / H_i2p[2, 2]
    centre = image_to_pitch(H_i2p, np.array([[w / 2.0, h / 2.0]]))[0]
    a = centre
    b = centre + (1.0, 0.0)
    ha = H_p2i @ np.array([a[0], a[1], 1.0])
    hb = H_p2i @ np.array([b[0], b[1], 1.0])
    plus_x_is_right = (hb[0] / hb[2]) > (ha[0] / ha[2])
    return 1 if plus_x_is_right == (side == "screen_right") else -1


def _candidate_sort_key(
    margin: float, idx: int, pitch_xy: np.ndarray, ball_idx: int | None
) -> tuple[float, float]:
    proximity = 0.0
    if ball_idx is not None and _valid_xy(pitch_xy)[ball_idx]:
        proximity = float(np.linalg.norm(pitch_xy[idx] - pitch_xy[ball_idx]))
    return (round(float(margin), 3), -proximity)


def _auto_pick(
    team_ids: np.ndarray,
    det: FrameDetections,
    pitch_xy: np.ndarray,
    calib: Calibration,
    shape: tuple[int, ...],
    dirs: dict[int, tuple[int, str]],
    ball_idx: int | None,
    fixed_user_dir: int | None,
    defender_override: int | None = None,
) -> tuple[int | None, _Context | None, OffsideDecision | None, str]:
    """Pick the attacker who defines the most offside-relevant situation in the photo."""
    classes = np.asarray(det.classes)
    is_player = classes == "player"
    valid = _valid_xy(pitch_xy)
    best = None
    best_key = None
    for team in (0, 1):
        if team not in dirs:
            continue
        d, basis = dirs[team]
        if fixed_user_dir is not None:
            if d != fixed_user_dir:
                continue
            d, basis = fixed_user_dir, "manual direction"
        for i in np.flatnonzero(is_player & (team_ids == team) & valid):
            if defender_override is not None and int(i) == int(defender_override):
                continue
            ctx = _build_context(
                int(i), d, basis, team_ids, det, pitch_xy, calib, shape, ball_idx, defender_override
            )
            if ctx is None:
                continue
            dec = _context_decision(ctx, pitch_xy)
            if dec.margin_m is None:
                continue
            key = _candidate_sort_key(dec.margin_m, int(i), pitch_xy, ball_idx)
            if best_key is None or key > best_key:
                best_key = key
                best = (int(i), ctx, dec, basis)
    if best is None:
        return None, None, None, ""
    idx, ctx, dec, basis = best
    m = dec.margin_m or 0.0
    if m > 0.15:
        note = "Auto-selected the most advanced attacker beyond the offside line."
    elif m > -0.15:
        note = "Auto-selected the attacker closest to the offside line — this is a tight call."
    else:
        note = "Auto-selected the most advanced attacker relative to the offside line."
    return idx, ctx, dec, note


# ---------------------------------------------------------------------------
# Main entry: analyze one cached session
# ---------------------------------------------------------------------------


def analyze_session(
    session: SessionState, frame: np.ndarray, options: AnalyzeOptions,
    *, n_samples: int = N_SAMPLES,
) -> dict[str, Any]:
    det = session.detections
    shape = frame.shape
    h, w = shape[:2]
    calib, active_kps, calib_source = _active_calibration(session)
    calib_ok = calib.status == CalibStatus.OK and calib.H_p2i is not None and calib.H_i2p is not None
    pitch_xy = _pitch_xy(det, calib) if calib.H_i2p is not None else np.full((len(det), 2), np.nan)
    valid = _valid_xy(pitch_xy)
    team_ids = _refresh_team_ids(session, pitch_xy)
    classes = np.asarray(det.classes)
    is_player = classes == "player"
    is_gk = classes == "goalkeeper"

    ball_idx, ball_skipped = _pick_ball(classes, det.confidences, pitch_xy)
    if ball_idx is None and not calib_ok:
        # Still show a detected ball in the UI even when calibration failed.
        balls = np.flatnonzero(classes == "ball")
        if len(balls):
            ball_idx = int(balls[np.argmax(det.confidences[balls])])

    dirs = _team_directions(team_ids, classes, pitch_xy) if calib_ok else {}
    fixed_dir = None
    if calib_ok and options.direction in ("screen_left", "screen_right"):
        fixed_dir = screen_to_pitch_direction(calib.H_p2i, shape, options.direction)

    notes: list[str] = []
    warnings: list[str] = []
    if ball_skipped and calib_ok:
        notes.append("A ball-like detection on a painted spot was ignored.")
    auto_receiver = options.receiver_id is None
    receiver_idx: int | None = None
    ctx: _Context | None = None
    quick_dec: OffsideDecision | None = None
    auto_note = ""
    undecidable_reason: str | None = None
    direction_basis = ""

    # Validate an optional manual second-last defender override up front.
    if calib_ok and options.defender_id is not None:
        did = int(options.defender_id)
        if not (0 <= did < len(det)) or classes[did] not in ("player", "goalkeeper") or not valid[did]:
            undecidable_reason = "The selected second-last defender is not a valid player."
        elif options.receiver_id is not None and did == int(options.receiver_id):
            undecidable_reason = "The attacker and the second-last defender cannot be the same player."

    if not calib_ok:
        pass  # calibration failure handled below
    elif undecidable_reason is not None:
        pass
    elif options.receiver_id is not None:
        rid = int(options.receiver_id)
        if not (0 <= rid < len(det)) or classes[rid] not in ("player", "goalkeeper"):
            undecidable_reason = "The selected box is not a player."
        elif not valid[rid]:
            undecidable_reason = "The selected player is outside the calibrated pitch area."
        elif int(team_ids[rid]) not in (0, 1):
            undecidable_reason = "The selected player could not be assigned to a team — try choosing the attacker after adjusting calibration."
        else:
            receiver_idx = rid
            attack_team = int(team_ids[rid])
            if fixed_dir is not None:
                attack_dir, direction_basis = fixed_dir, "manual direction"
            elif attack_team in dirs:
                attack_dir, direction_basis = dirs[attack_team]
            else:
                undecidable_reason = "No opponents are visible to establish the attacking direction."
            if undecidable_reason is None:
                ctx = _build_context(
                    rid, attack_dir, direction_basis, team_ids, det, pitch_xy, calib, shape,
                    ball_idx, options.defender_id,
                )
                if ctx is None:
                    undecidable_reason = "Could not build the offside line for the selected players."
    else:
        receiver_idx, ctx, quick_dec, auto_note = _auto_pick(
            team_ids, det, pitch_xy, calib, shape, dirs, ball_idx, fixed_dir, options.defender_id
        )
        if receiver_idx is None or ctx is None:
            undecidable_reason = (
                "No attacking player could be identified automatically — click a player to choose the attacker."
            )
        else:
            direction_basis = ctx.direction_basis

    restart = options.restart
    decision: OffsideDecision | None = None
    margin_est: MarginEstimate | None = None
    tolerance = float("inf")
    line_shift = 0.0                       # effective manual nudge along attack direction (metres)
    line_shift_limits = (0.0, 0.0)         # allowed [min, max] depth shift
    base_offside_line_x = None             # automatic line before the manual nudge (pitch x)
    base_governing_line = None
    line_screen_sign = 0                   # +1: positive depth shift moves the line right in the photo; -1: left
    if calib_ok and ctx is not None and calib.H_p2i is not None:
        right_dir = screen_to_pitch_direction(calib.H_p2i, shape, "screen_right")
        line_screen_sign = 1 if ctx.attack_dir == right_dir else -1

    if undecidable_reason is not None:
        decision = OffsideDecision(Verdict.UNDECIDABLE, None, None, None, None, None, None, None, (undecidable_reason,))
    elif not calib_ok:
        flags = ", ".join(calib.flags) if calib.flags else "not enough usable pitch lines"
        decision = OffsideDecision(
            Verdict.UNDECIDABLE, None, None, None, None, None, None, None,
            (f"Automatic pitch calibration failed ({flags}). Adjust the pitch landmarks to place the offside line.",),
        )
    elif ctx is not None:
        assert receiver_idx is not None
        base_dec = _context_decision(ctx, pitch_xy, restart="open_play", tolerance_m=0.0)
        base_offside_line_x = base_dec.offside_line_x_m
        base_governing_line = base_dec.governing_line
        if restart not in ("open_play",):
            # Offside does not apply from this restart: keep the switch, but no line or nudge.
            decision = _context_decision(ctx, pitch_xy, restart=restart)
        else:
            if base_offside_line_x is not None:
                # The manual nudge is measured in depth along the attack direction. It may not move the
                # line behind the halfway line or outside the pitch.
                base_depth = float(depth_of(base_offside_line_x, ctx.attack_dir, PITCH_LENGTH_M))
                half = PITCH_LENGTH_M / 2.0
                low = float(min(0.0, max(-LINE_SHIFT_LIMIT_M, half - base_depth)))
                high = float(max(0.0, min(LINE_SHIFT_LIMIT_M, PITCH_LENGTH_M - base_depth)))
                applied = float(np.clip(options.line_shift_m, low, high))
                applied = round(applied, 2)
                applied = float(np.clip(applied, low, high))
                line_shift = applied
                line_shift_limits = (round(low, 2), round(high, 2))
            else:
                line_shift = 0.0
                line_shift_limits = (0.0, 0.0)
            # Monte Carlo uncertainty, using the same defender set and manual line nudge as the decision.
            defender_boxes = det.boxes[ctx.defenders] if len(ctx.defenders) else np.empty((0, 4))
            margin_est = estimate_margin(
                frame, active_kps, det.boxes[ctx.receiver], defender_boxes,
                None if ctx.ball is None else det.boxes[ctx.ball], ctx.attack_dir, PITCH_LENGTH_M,
                fixed_defenders_m=ctx.virtual_keeper, n_samples=n_samples,
                inlier_mask=calib.inlier_mask, line_shift_m=line_shift,
            )
            tolerance = tolerance_from(margin_est)
            if not np.isfinite(tolerance):
                tolerance = 0.25
                warnings.append("Measurement uncertainty could not be estimated reliably; a conservative ±25 cm band is used.")
            decision = _context_decision(ctx, pitch_xy, restart=restart, tolerance_m=tolerance, line_shift_m=line_shift)

    # ---- Resolve defender id & margins ----
    def decision_to_detection(ctx: _Context | None, decision: OffsideDecision) -> tuple[int | None, bool]:
        if ctx is None or decision.second_last_defender_idx is None:
            return None, False
        sl = decision.second_last_defender_idx
        if sl < len(ctx.defenders):
            return int(ctx.defenders[sl]), False
        return None, True  # assumed unseen goalkeeper is the second-last opponent

    defender_id, virtual_is_second_last = decision_to_detection(ctx, decision) if decision else (None, False)
    defender_manual = bool(options.defender_id is not None and ctx is not None)
    if ctx is not None and ctx.note:
        notes.append(ctx.note)
    if auto_note:
        notes.append(auto_note)
    if virtual_is_second_last:
        notes.append("The assumed goalkeeper on the goal line is the second-last opponent.")
        warnings.append("The second-last opponent is an assumed goalkeeper, not a visible player.")
    if defender_manual and decision is not None and decision.verdict not in (Verdict.NOT_APPLICABLE, Verdict.UNDECIDABLE):
        notes.append("Second-last defender was chosen manually.")
    if options.receiver_id is not None and ctx is not None and classes[receiver_idx] == "goalkeeper":
        warnings.append("The selected attacker is a goalkeeper.")
    if ctx is not None and decision is not None and ctx.ball is None:
        warnings.append("Ball not detected — the ball line could not be checked.")
    if decision is not None:
        notes.extend(decision.reasons)
    if abs(line_shift) > 1e-9:
        screen_word = "right" if line_shift * (line_screen_sign or 1) > 0 else "left"
        goal_word = "toward" if line_shift > 0 else "away from"
        notes.append(
            f"Offside line was manually nudged {abs(line_shift):.2f} m {screen_word} in the photo "
            f"({goal_word} the goal). The verdict uses this adjusted line."
        )
    if calib_ok and calib_source == "manual":
        notes.append("Camera calibration was confirmed manually from the pitch landmarks.")
    if calib_ok and calib_source == "yolo":
        notes.append("Camera calibration used the fallback pitch-landmark model (PnLCalib unavailable or did not solve this view).")
    if calib_ok and calib_source == "pnlcalib":
        notes.append("Camera calibration used PnLCalib (keypoint + line heatmaps).")
    if calib_ok and calib_source == "geometric":
        notes.append("Camera calibration was fitted directly to the painted pitch arcs and lines (geometric fallback).")
    if calib_ok and calib_source == "agg_pitch":
        notes.append("Camera calibration used the aggressively augmented pitch-landmark model.")
    if session.extra.get("fallback_detector"):
        notes.append("The football detector saw no players, so a generic YOLO11 person detector was used for this photo.")

    # De-duplicate notes while keeping order.
    seen: set[str] = set()
    notes = [n for n in notes if not (n in seen or seen.add(n))]

    # ---- Margins for teammates & confidence ----
    attack_dir = ctx.attack_dir if ctx is not None else None
    attack_team = ctx.attack_team if ctx is not None else None
    line_depth = None
    if decision is not None and decision.offside_line_x_m is not None and attack_dir is not None:
        line_depth = float(depth_of(decision.offside_line_x_m, attack_dir, PITCH_LENGTH_M))

    teammate_margin: dict[int, float] = {}
    if ctx is not None and line_depth is not None and attack_dir is not None and decision is not None and decision.verdict != Verdict.NOT_APPLICABLE:
        for i in np.flatnonzero(is_player & (team_ids == attack_team) & valid):
            if int(i) == receiver_idx or (defender_id is not None and int(i) == int(defender_id)):
                continue
            teammate_margin[int(i)] = float(depth_of(pitch_xy[i, 0], attack_dir, PITCH_LENGTH_M) - line_depth)

    confidence = None
    p_beyond = None
    mc_valid = 0
    lean = None
    lean_prob = None
    if margin_est is not None and margin_est.n_valid >= 2 and decision is not None:
        mc_valid = margin_est.n_valid
        p_beyond = margin_est.p_beyond if np.isfinite(margin_est.p_beyond) else None
        if p_beyond is not None:
            if decision.verdict == Verdict.OFFSIDE:
                confidence = p_beyond
            elif decision.verdict == Verdict.ONSIDE:
                confidence = 1.0 - p_beyond
            elif decision.verdict == Verdict.TOO_CLOSE:
                lean = "offside" if p_beyond >= 0.5 else "onside"
                lean_prob = max(p_beyond, 1.0 - p_beyond)

    # ---- Checks ----
    checks: list[dict[str, str]] = []
    if decision is not None and decision.margin_m is not None and attack_dir is not None and line_depth is not None:
        att_x = float(pitch_xy[receiver_idx, 0])
        att_depth = float(depth_of(att_x, attack_dir, PITCH_LENGTH_M))
        half = PITCH_LENGTH_M / 2.0
        checks.append({
            "label": "In the opponents' half",
            "status": "pass" if att_depth > half + 1e-9 else "fail",
            "detail": f"{att_depth - half:+.1f} m from the halfway line",
        })
        if decision.defender_line_x_m is not None:
            def_depth = float(depth_of(decision.defender_line_x_m, attack_dir, PITCH_LENGTH_M))
            checks.append({
                "label": "Beyond the second-last opponent",
                "status": "pass" if att_depth - def_depth > 1e-9 else "fail",
                "detail": _fmt_margin(att_depth - def_depth),
            })
        if decision.ball_line_x_m is not None:
            ball_depth = float(depth_of(decision.ball_line_x_m, attack_dir, PITCH_LENGTH_M))
            checks.append({
                "label": "Beyond the ball",
                "status": "pass" if att_depth - ball_depth > 1e-9 else "fail",
                "detail": _fmt_margin(att_depth - ball_depth),
            })
        else:
            checks.append({
                "label": "Beyond the ball",
                "status": "warn",
                "detail": "Ball not detected — cannot verify the ball line",
            })
        if abs(line_shift) > 1e-9:
            screen_word = "right" if line_shift * (line_screen_sign or 1) > 0 else "left"
            goal_word = "toward" if line_shift > 0 else "away from"
            checks.append({
                "label": "Manual offside line",
                "status": "info",
                "detail": f"Nudged {abs(line_shift) * 100:.0f} cm {screen_word} in the photo ({goal_word} the goal)",
            })
        tol_cm = tolerance * 100.0
        checks.append({
            "label": "Outside the uncertainty band",
            "status": "pass" if decision.margin_m > tolerance else ("fail" if decision.margin_m < -tolerance else "warn"),
            "detail": f"{_fmt_margin(decision.margin_m)} · band ±{tol_cm:.0f} cm",
        })
    checks.append({
        "label": "Restart type",
        "status": "pass" if restart == "open_play" else "fail",
        "detail": RESTART_LABELS.get(restart, restart) + (" — offside applies" if restart == "open_play" else " — offside does not apply directly"),
    })

    # ---- Lines ----
    lines: dict[str, Any] = {"offside": None, "defender": None, "ball": None, "halfway": None}
    if calib_ok and calib.H_p2i is not None:
        if decision is not None and decision.offside_line_x_m is not None:
            pts = _visible_pitch_segment(calib.H_p2i, decision.offside_line_x_m, shape)
            if pts is not None:
                lines["offside"] = {"points": pts, "kind": decision.governing_line, "nudged": bool(abs(line_shift) > 1e-9)}
        if decision is not None and decision.defender_line_x_m is not None:
            pts = _visible_pitch_segment(calib.H_p2i, decision.defender_line_x_m, shape)
            if pts is not None:
                hidden = (
                    decision.offside_line_x_m is not None
                    and abs(decision.defender_line_x_m - decision.offside_line_x_m) < 0.05
                )
                lines["defender"] = {"points": pts, "hidden": bool(hidden)}
        if decision is not None and decision.ball_line_x_m is not None:
            pts = _visible_pitch_segment(calib.H_p2i, decision.ball_line_x_m, shape)
            if pts is not None:
                hidden = (
                    decision.offside_line_x_m is not None
                    and abs(decision.ball_line_x_m - decision.offside_line_x_m) < 0.05
                )
                lines["ball"] = {"points": pts, "hidden": bool(hidden)}
        pts = _visible_pitch_segment(calib.H_p2i, HALFWAY_X_M, shape)
        if pts is not None:
            hidden = (
                decision is not None and decision.offside_line_x_m is not None
                and abs(decision.offside_line_x_m - HALFWAY_X_M) < 0.05
            )
            lines["halfway"] = {"points": pts, "hidden": bool(hidden)}

    # ---- Payload objects ----
    active_points = []
    for i in np.flatnonzero(active_kps.conf >= KP_CONF_THRESHOLD):
        active_points.append({
            "index": int(i),
            "x": round(float(active_kps.xy[i, 0]), 2),
            "y": round(float(active_kps.xy[i, 1]), 2),
            "inlier": bool(calib.inlier_mask[i]),
            "name": LANDMARK_NAMES[int(i)],
        })

    def round_or_none(v, nd=2):
        if v is None:
            return None
        try:
            f = float(v)
            return round(f, nd) if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    eff_tol = tolerance if decision is not None and decision.margin_m is not None and decision.verdict != Verdict.NOT_APPLICABLE else None
    offside_marking = None
    if decision is not None and decision.margin_m is not None and eff_tol is not None:
        offside_marking = bool(decision.margin_m > eff_tol)

    players_payload = []
    for i, (cls, box, conf) in enumerate(zip(det.classes, det.boxes, det.confidences)):
        if cls not in ("player", "goalkeeper"):
            continue
        is_att = bool(receiver_idx == i)
        is_def = bool(defender_id == i)
        is_teammate = bool(attack_team is not None and team_ids[i] == attack_team and not is_att)
        offside_pos = None
        margin_i = None
        if is_att and decision is not None and decision.margin_m is not None and decision.verdict != Verdict.NOT_APPLICABLE:
            offside_pos = offside_marking
            margin_i = decision.margin_m
        elif is_teammate and int(i) in teammate_margin and eff_tol is not None:
            margin_i = teammate_margin[int(i)]
            offside_pos = bool(margin_i > eff_tol)
        players_payload.append({
            "id": int(i),
            "box": [round(float(v), 1) for v in box],
            "class": cls,
            "confidence": round(float(conf), 3),
            "team": int(team_ids[i]),
            "goalkeeper": bool(cls == "goalkeeper"),
            "pitch": [round(float(pitch_xy[i, 0]), 2), round(float(pitch_xy[i, 1]), 2)] if valid[i] else None,
            "attacker": is_att,
            "defender": is_def,
            "teammate": is_teammate,
            "offside_position": offside_pos,
            "margin_m": round_or_none(margin_i, 3),
        })

    ball_payload = None
    if ball_idx is not None:
        ball_payload = {
            "id": int(ball_idx),
            "box": [round(float(v), 1) for v in det.boxes[ball_idx]],
            "confidence": round(float(det.confidences[ball_idx]), 3),
            "pitch": [round(float(pitch_xy[ball_idx, 0]), 2), round(float(pitch_xy[ball_idx, 1]), 2)] if valid[ball_idx] else None,
        }

    reproj = calib.reproj_error_px
    line_score = calib.line_score
    law_payload = {
        "verdict": decision.verdict.value if decision is not None else Verdict.UNDECIDABLE.value,
        "margin_m": round_or_none(decision.margin_m, 3) if decision else None,
        "margin_cm": round_or_none(None if decision is None or decision.margin_m is None else decision.margin_m * 100.0, 1),
        "tolerance_m": round_or_none(eff_tol, 3),
        "tolerance_cm": round_or_none(None if eff_tol is None else eff_tol * 100.0, 1),
        "confidence": round_or_none(confidence, 3),
        "p_beyond": round_or_none(p_beyond, 3),
        "leaning": lean,
        "leaning_probability": round_or_none(lean_prob, 3),
        "mc_samples": int(n_samples),
        "mc_valid": int(mc_valid),
        "mc_mean_m": round_or_none(None if margin_est is None else margin_est.mean_m, 3),
        "mc_std_m": round_or_none(None if margin_est is None else margin_est.std_m, 3),
        "offside_line_x": round_or_none(decision.offside_line_x_m if decision else None, 2),
        "defender_line_x": round_or_none(decision.defender_line_x_m if decision else None, 2),
        "ball_line_x": round_or_none(decision.ball_line_x_m if decision else None, 2),
        "halfway_line_x": round_or_none(decision.halfway_line_x_m if decision else None, 2),
        "governing_line": decision.governing_line if decision else None,
        "line_shift_m": round(float(line_shift), 2),
        "line_shift_limits_m": [round(float(line_shift_limits[0]), 2), round(float(line_shift_limits[1]), 2)],
        "line_shift_screen_sign": int(line_screen_sign),
        "base_offside_line_x": round_or_none(base_offside_line_x, 2),
        "base_governing_line": base_governing_line,
        "attacker_id": int(receiver_idx) if receiver_idx is not None else None,
        "defender_id": int(defender_id) if defender_id is not None else None,
        "defender_manual": defender_manual,
        "virtual_keeper": bool(ctx is not None and ctx.virtual_keeper is not None),
        "attack_dir": attack_dir,
        "direction_basis": direction_basis or None,
        "direction_option": options.direction,
        "restart": restart,
        "auto_receiver": bool(auto_receiver),
        "checks": checks,
        "notes": notes,
        "warnings": warnings,
    }

    calibration_payload = {
        "status": calib.status.value,
        "source": calib_source,
        "reprojection_px": round_or_none(reproj, 2),
        "inlier_count": int(calib.inlier_mask.sum()),
        "active_count": int((active_kps.conf >= KP_CONF_THRESHOLD).sum()),
        "flags": list(calib.flags),
        "line_score": round_or_none(line_score, 2),
        "line_threshold": MAX_LINE_DIST,
        "line_ok": calib.line_ok,
        "keypoints": active_points,
        "markings": _calibration_markings(calib, shape) if calib_ok else [],
    }

    return {
        "id": session.id,
        "demo": session.demo_slug,
        "title": session.title,
        "image": {"url": f"/api/sessions/{session.id}/image", "width": int(w), "height": int(h)},
        "options": {
            "receiver_id": None if auto_receiver else receiver_idx,
            "auto_receiver": bool(auto_receiver),
            "defender_id": options.defender_id,
            "direction": options.direction,
            "restart": options.restart,
            "line_shift_m": round(float(line_shift), 2),
        },
        "calibration": calibration_payload,
        "detections": {"players": players_payload, "ball": ball_payload},
        "law": law_payload,
        "lines": lines,
        "landmarks": [{"index": i, "name": n} for i, n in enumerate(LANDMARK_NAMES)],
        "pitch": {"length": PITCH_LENGTH_M, "width": PITCH_WIDTH_M},
    }


def _fmt_margin(m: float) -> str:
    if m > 0:
        return f"{m:+.2f} m beyond"
    if m < 0:
        return f"{abs(m):.2f} m behind"
    return "level"
