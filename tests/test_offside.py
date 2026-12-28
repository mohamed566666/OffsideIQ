"""Pure Law 11 tests (no models, no I/O)."""

import numpy as np
import pytest

from backend.engine.offside import decide_offside
from backend.engine.types import Verdict

L = 105.0


def test_attacker_beyond_second_last_defender_is_offside():
    d = decide_offside(np.array([92.0, 30.0]), np.array([70.0, 30.0]), np.array([[90.0, 20.0], [103.0, 34.0]]), 1, L)
    assert d.verdict is Verdict.OFFSIDE
    assert d.margin_m == pytest.approx(2.0)
    assert d.second_last_defender_idx == 0
    assert d.governing_line == "defender"
    assert d.offside_line_x_m == pytest.approx(90.0)


def test_attacker_behind_line_is_onside():
    d = decide_offside(np.array([88.0, 30.0]), np.array([70.0, 30.0]), np.array([[90.0, 20.0], [103.0, 34.0]]), 1, L)
    assert d.verdict is Verdict.ONSIDE
    assert d.margin_m == pytest.approx(-2.0)
    assert "own half" not in " ".join(d.reasons).lower()


def test_level_is_onside():
    d = decide_offside(np.array([90.0, 30.0]), np.array([70.0, 30.0]), np.array([[90.0, 20.0], [103.0, 34.0]]), 1, L)
    assert d.verdict is Verdict.ONSIDE
    assert d.margin_m == pytest.approx(0.0)


def test_mirrored_attack_direction():
    d1 = decide_offside(np.array([92.0, 30.0]), np.array([70.0, 30.0]), np.array([[90.0, 20.0], [103.0, 34.0]]), 1, L)
    d2 = decide_offside(np.array([105 - 92.0, 30.0]), np.array([105 - 70.0, 30.0]),
                        np.array([[105 - 90.0, 20.0], [105 - 103.0, 34.0]]), -1, L)
    assert d2.verdict is Verdict.OFFSIDE
    assert d2.margin_m == pytest.approx(d1.margin_m)
    assert d2.offside_line_x_m == pytest.approx(105 - 90.0)


def test_own_half_is_always_onside_even_ahead_of_defenders():
    # Every defender and the ball are deep in the attackers' half-to-be, but the attacker is in their own half.
    d = decide_offside(np.array([50.0, 30.0]), np.array([49.0, 30.0]), np.array([[45.0, 20.0], [103.0, 34.0]]), 1, L)
    assert d.verdict is Verdict.ONSIDE
    assert d.governing_line == "halfway"
    assert d.offside_line_x_m == pytest.approx(52.5)
    assert d.margin_m == pytest.approx(-2.5)
    assert any("own half" in r.lower() for r in d.reasons)


def test_ball_line_governs_when_ball_is_more_advanced_than_defenders():
    d = decide_offside(np.array([94.0, 30.0]), np.array([96.0, 30.0]), np.array([[85.0, 20.0], [103.0, 34.0]]), 1, L)
    assert d.governing_line == "ball"
    assert d.defender_line_x_m == pytest.approx(85.0)
    assert d.ball_line_x_m == pytest.approx(96.0)
    assert d.offside_line_x_m == pytest.approx(96.0)
    assert d.margin_m == pytest.approx(-2.0)
    assert d.verdict is Verdict.ONSIDE


def test_goalkeeper_is_included_and_not_assumed_to_be_deepest():
    # Depths sorted descending: 90 (defender), 85 (defender), 75 (goalkeeper who is out).
    defenders = np.array([[90.0, 20.0], [85.0, 30.0], [75.0, 34.0]])
    d = decide_offside(np.array([87.0, 30.0]), np.array([60.0, 30.0]), defenders, 1, L)
    assert d.second_last_defender_idx == 1
    assert d.defender_line_x_m == pytest.approx(85.0)
    assert d.margin_m == pytest.approx(2.0)
    assert d.verdict is Verdict.OFFSIDE


def test_goalkeeper_can_be_second_last_when_others_are_higher():
    # Depths: 95, 92 (this is the second-last), 80.
    defenders = np.array([[95.0, 20.0], [92.0, 30.0], [80.0, 34.0]])
    d = decide_offside(np.array([91.0, 30.0]), np.array([60.0, 30.0]), defenders, 1, L)
    assert d.second_last_defender_idx == 1
    assert d.offside_line_x_m == pytest.approx(92.0)
    assert d.verdict is Verdict.ONSIDE


def test_tolerance_band_gives_too_close():
    defenders = np.array([[90.0, 20.0], [103.0, 34.0]])
    args = (np.array([90.2, 30.0]), np.array([70.0, 30.0]), defenders, 1, L)
    tight = decide_offside(*args, tolerance_m=0.1)
    loose = decide_offside(*args, tolerance_m=0.25)
    assert tight.verdict is Verdict.OFFSIDE
    assert loose.verdict is Verdict.TOO_CLOSE
    assert loose.margin_m == pytest.approx(0.2)


def test_restarts_where_offside_does_not_apply():
    for restart in ("goal_kick", "throw_in", "corner_kick"):
        d = decide_offside(np.array([99.0, 30.0]), None, np.array([[80.0, 20.0], [103.0, 34.0]]), 1, L, restart=restart)
        assert d.verdict is Verdict.NOT_APPLICABLE
        assert d.margin_m is None
        assert d.offside_line_x_m is None
    d = decide_offside(np.array([99.0, 30.0]), None, np.array([[80.0, 20.0], [103.0, 34.0]]), 1, L, restart="open_play")
    assert d.verdict is Verdict.OFFSIDE


def test_fewer_than_two_defenders_is_undecidable():
    d = decide_offside(np.array([99.0, 30.0]), np.array([80.0, 30.0]), np.array([[90.0, 20.0]]), 1, L)
    assert d.verdict is Verdict.UNDECIDABLE
    assert d.margin_m is None


def test_missing_ball_falls_back_to_defender_line_and_is_flagged():
    d = decide_offside(np.array([92.0, 30.0]), None, np.array([[90.0, 20.0], [103.0, 34.0]]), 1, L)
    assert d.verdict is Verdict.OFFSIDE
    assert d.governing_line == "defender"
    assert any("Ball not detected" in r for r in d.reasons)


def test_manual_line_shift_moves_line_and_margin():
    args = (np.array([92.0, 30.0]), np.array([70.0, 30.0]), np.array([[90.0, 20.0], [103.0, 34.0]]), 1, L)
    base = decide_offside(*args)
    toward_goal = decide_offside(*args, line_shift_m=1.0)
    away_from_goal = decide_offside(*args, line_shift_m=-0.5)
    assert base.margin_m == pytest.approx(2.0)
    assert toward_goal.offside_line_x_m == pytest.approx(91.0)
    assert toward_goal.margin_m == pytest.approx(1.0)
    assert toward_goal.verdict is Verdict.OFFSIDE
    assert away_from_goal.offside_line_x_m == pytest.approx(89.5)
    assert away_from_goal.margin_m == pytest.approx(2.5)
    # Level with the manually adjusted offside line is onside.
    level = decide_offside(*args, line_shift_m=2.0)
    assert level.margin_m == pytest.approx(0.0) and level.verdict is Verdict.ONSIDE
    # Mirrored camera / attack direction shifts the other way in pitch x.
    args_m = (np.array([105 - 92.0, 30.0]), np.array([105 - 70.0, 30.0]),
              np.array([[105 - 90.0, 20.0], [105 - 103.0, 34.0]]), -1, L)
    m = decide_offside(*args_m, line_shift_m=1.0)
    assert m.offside_line_x_m == pytest.approx(105 - 91.0)


def test_manual_line_shift_cannot_cross_the_halfway_line():
    # Attacker in own half: the automatic line is the halfway line, so a backward shift is floored there.
    d = decide_offside(np.array([50.0, 30.0]), np.array([40.0, 30.0]), np.array([[45.0, 20.0], [103.0, 34.0]]), 1, L,
                       line_shift_m=-5.0)
    assert d.offside_line_x_m == pytest.approx(52.5)
    assert d.margin_m == pytest.approx(-2.5)
    assert d.verdict is Verdict.ONSIDE


def test_manual_line_shift_respects_tolerance():
    args = (np.array([92.0, 30.0]), np.array([70.0, 30.0]), np.array([[90.0, 20.0], [103.0, 34.0]]), 1, L)
    # Margin with +1.5 m shift is 0.5 m; inside a 0.6 m band -> too close, outside a 0.4 m band -> offside.
    d1 = decide_offside(*args, line_shift_m=1.5, tolerance_m=0.6)
    d2 = decide_offside(*args, line_shift_m=1.5, tolerance_m=0.4)
    assert d1.verdict is Verdict.TOO_CLOSE
    assert d2.verdict is Verdict.OFFSIDE
