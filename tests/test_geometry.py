"""Calibration / projection geometry tests with synthetic pitch views."""

import cv2
import numpy as np
import pytest

from backend.engine.analyze import screen_to_pitch_direction
from backend.engine.calibrate import calibrate_single, fit_homography, keypoints_from_points
from backend.engine.pitch import EDGES_1B, PITCH_LENGTH_M, PITCH_WIDTH_M, VERTICES_M
from backend.engine.project import clip_segment, image_to_pitch, pitch_to_image
from backend.engine.types import CalibStatus, Keypoints


def synthetic_camera():
    """A valid perspective view: real pitch corners/landmarks -> image pixels."""
    src = np.float32([[0, 0], [PITCH_LENGTH_M, 0], [PITCH_LENGTH_M, PITCH_WIDTH_M], [0, PITCH_WIDTH_M]])
    dst = np.float32([[180, 140], [1760, 130], [1900, 980], [40, 1000]])
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def all_keypoints(H):
    px = pitch_to_image(H, VERTICES_M)
    return Keypoints(xy=px, conf=np.ones(32))


def test_all_pitch_markings_project_inside_a_sane_image():
    H = synthetic_camera()
    px = pitch_to_image(H, VERTICES_M)
    assert px.shape == (32, 2)
    assert px[:, 0].min() >= 40 and px[:, 0].max() <= 1900
    assert px[:, 1].min() >= 130 and px[:, 1].max() <= 1000
    # Round trip
    back = image_to_pitch(np.linalg.inv(H), px)
    assert np.allclose(back, VERTICES_M, atol=1e-6)


def test_calibration_recovers_homography_from_synthetic_keypoints():
    H = synthetic_camera()
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    kps = all_keypoints(H)
    cal = calibrate_single(frame, kps, check_lines=True)
    assert cal.status is CalibStatus.OK
    assert cal.reproj_error_px == pytest.approx(0.0, abs=1e-3)
    # The recovered homography should map pitch vertices to the same pixels.
    proj = pitch_to_image(cal.H_p2i, VERTICES_M)
    assert np.allclose(proj, kps.xy, atol=1e-3)
    # line check cannot judge on an empty (non-grass) image: score is nan and treated as pass
    assert np.isnan(cal.line_score)
    assert cal.line_ok is None


def test_four_manual_landmarks_fit_but_three_fail():
    H = synthetic_camera()
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    px = pitch_to_image(H, VERTICES_M)
    four = {i: (float(px[i, 0]), float(px[i, 1])) for i in (0, 5, 24, 29)}
    cal = calibrate_single(frame, keypoints_from_points(four), check_lines=False)
    assert cal.status is CalibStatus.OK
    three = dict(list(four.items())[:3])
    cal3 = calibrate_single(frame, keypoints_from_points(three), check_lines=False)
    assert cal3.status is CalibStatus.FAILED
    assert "few_points" in cal3.flags


def test_collinear_landmarks_are_rejected():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    pts = {0: (100, 500), 5: (500, 500), 13: (900, 500), 29: (1300, 500)}
    cal = calibrate_single(frame, keypoints_from_points(pts), check_lines=False)
    assert cal.status is CalibStatus.FAILED
    assert "near_collinear" in cal.flags


def test_screen_direction_follows_camera_orientation():
    H = synthetic_camera()
    shape = (1080, 1920, 3)
    # In the synthetic view +x runs towards the right.
    assert screen_to_pitch_direction(H, shape, "screen_right") == 1
    assert screen_to_pitch_direction(H, shape, "screen_left") == -1
    # Mirrored labelling: pitch x now runs to the left of the screen.
    M = H @ np.array([[-1.0, 0, PITCH_LENGTH_M], [0, 1, 0], [0, 0, 1]])
    assert screen_to_pitch_direction(M, shape, "screen_right") == -1
    assert screen_to_pitch_direction(M, shape, "screen_left") == 1


def test_clip_segment_inside_and_outside():
    assert clip_segment(np.array([10.0, 10.0]), np.array([20.0, 20.0]), 100, 100) is not None
    assert clip_segment(np.array([-10.0, 10.0]), np.array([-5.0, 20.0]), 100, 100) is None
    seg = clip_segment(np.array([-50.0, 50.0]), np.array([150.0, 50.0]), 100, 100)
    assert seg is not None
    assert seg[0][0] == pytest.approx(0.0) and seg[1][0] == pytest.approx(100.0)


def test_pitch_dimensions_and_landmark_count():
    assert PITCH_LENGTH_M == 105.0 and PITCH_WIDTH_M == 68.0
    assert VERTICES_M.shape == (32, 2)
    assert len(EDGES_1B) == 33
    # Touchlines, halfway line and penalty area depths are geometrically consistent.
    assert VERTICES_M[0].tolist() == [0.0, 0.0]
    assert VERTICES_M[29].tolist() == [105.0, 68.0]
    assert VERTICES_M[13].tolist() == [52.5, 0.0]
    assert VERTICES_M[9].tolist() == [16.5, pytest.approx(13.84)]
    assert VERTICES_M[17].tolist() == [88.5, pytest.approx(13.84)]
