"""Pure Law 11 offside logic (no I/O, no globals).

Pitch coordinates are metres: x along the length [0, pitch_length], y across.
For attack_dir +1 the attackers move towards x = pitch_length, for -1 towards x = 0.
"""

from __future__ import annotations

import numpy as np

from .types import OffsideDecision, Verdict

__all__ = ["decide_offside", "depth_of"]

RESTARTS_NOT_APPLICABLE = {"goal_kick", "throw_in", "corner_kick"}
RESTART_LABELS = {
    "open_play": "Open play",
    "goal_kick": "Goal kick",
    "throw_in": "Throw-in",
    "corner_kick": "Corner kick",
}


def depth_of(x, attack_dir: int, pitch_length: float):
    """Distance progressed towards the opponents' goal line (larger = more advanced)."""
    return x if attack_dir == 1 else pitch_length - x


def decide_offside(
    attacker_xy: np.ndarray,
    ball_xy: np.ndarray | None,
    defenders_xy: np.ndarray,
    attack_dir: int,
    pitch_length: float,
    restart: str = "open_play",
    tolerance_m: float = 0.0,
    line_shift_m: float = 0.0,
) -> OffsideDecision:
    """Decide whether one attacker is in an offside position at the moment the ball is played.

    The offside line is the most advanced of:
      * the second-last opponent (goalkeeper included),
      * the ball,
      * the halfway line.

    ``line_shift_m`` is an optional manual nudge along the attacking direction
    (positive = towards the opponents' goal, negative = away from it). The
    shifted line never moves behind the halfway line.
    Level with the line is onside. A margin inside ``tolerance_m`` is TOO_CLOSE.
    """
    if attack_dir not in (1, -1):
        raise ValueError(f"attack_dir must be +1 or -1, got {attack_dir!r}")

    attacker_xy = np.asarray(attacker_xy, dtype=np.float64).reshape(2)
    defenders_xy = np.asarray(defenders_xy, dtype=np.float64).reshape(-1, 2)

    if restart in RESTARTS_NOT_APPLICABLE:
        return OffsideDecision(
            verdict=Verdict.NOT_APPLICABLE,
            offside_line_x_m=None,
            defender_line_x_m=None,
            ball_line_x_m=None,
            halfway_line_x_m=None,
            governing_line=None,
            second_last_defender_idx=None,
            margin_m=None,
            reasons=(f"Offside does not apply directly from a {RESTART_LABELS.get(restart, restart).lower()}.",),
        )

    if defenders_xy.shape[0] < 2:
        return OffsideDecision(
            verdict=Verdict.UNDECIDABLE,
            offside_line_x_m=None,
            defender_line_x_m=None,
            ball_line_x_m=None,
            halfway_line_x_m=None,
            governing_line=None,
            second_last_defender_idx=None,
            margin_m=None,
            reasons=("Fewer than two opponents are visible — the second-last opponent cannot be established.",),
        )

    half = pitch_length / 2.0
    attacker_depth = float(depth_of(attacker_xy[0], attack_dir, pitch_length))
    defender_depths = depth_of(defenders_xy[:, 0], attack_dir, pitch_length)
    order = np.argsort(-defender_depths, kind="stable")
    second_last_idx = int(order[1])
    second_last_depth = float(defender_depths[second_last_idx])
    halfway_depth = half
    ball_depth = None
    if ball_xy is not None:
        ball_depth = float(depth_of(float(np.asarray(ball_xy, dtype=np.float64).reshape(2)[0]), attack_dir, pitch_length))

    candidates = [("defender", second_last_depth), ("halfway", halfway_depth)]
    if ball_depth is not None:
        candidates.append(("ball", ball_depth))
    governing_line, base_governing_depth = max(candidates, key=lambda kv: kv[1])
    governing_depth = max(halfway_depth, base_governing_depth + float(line_shift_m))
    margin = attacker_depth - governing_depth

    # Recover the x coordinate in pitch space for depths.
    def x_at(depth: float) -> float:
        return float(depth if attack_dir == 1 else pitch_length - depth)

    reasons: list[str] = []
    own_half = attacker_depth <= half + 1e-9
    if own_half:
        reasons.append("Attacker is in their own half (level with the halfway line counts as own half).")
    if ball_xy is None:
        reasons.append("Ball not detected — the ball line is unknown and was assumed not to be beyond the defender line.")

    if own_half:
        verdict = Verdict.ONSIDE
    elif tolerance_m > 0 and abs(margin) <= tolerance_m:
        verdict = Verdict.TOO_CLOSE
    elif margin > 0:
        verdict = Verdict.OFFSIDE
    else:
        verdict = Verdict.ONSIDE

    return OffsideDecision(
        verdict=verdict,
        offside_line_x_m=x_at(governing_depth),
        defender_line_x_m=x_at(second_last_depth),
        ball_line_x_m=None if ball_depth is None else x_at(ball_depth),
        halfway_line_x_m=half,
        governing_line=governing_line,
        second_last_defender_idx=second_last_idx,
        margin_m=float(margin),
        reasons=tuple(reasons),
    )
