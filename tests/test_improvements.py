"""Tests for the robustness improvements: false-positive filtering, session persistence
and the geometric calibration helpers."""

from __future__ import annotations

import pickle

import cv2
import numpy as np

import backend.service as service_mod
from backend.engine.detect import PlayerDetector
from backend.engine.geometric_calib import _homography_from_vx_points, _valid_homography
from backend.engine.types import Calibration, CalibStatus, FrameDetections, Keypoints, SessionState


def test_false_paint_box_filter_drops_line_detection_but_keeps_player():
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    frame[:] = (60, 150, 60)  # green grass (BGR)
    cv2.line(frame, (40, 180), (160, 20), (245, 245, 245), 6)
    # A player-like blob: dark shorts + coloured shirt
    cv2.rectangle(frame, (210, 80), (250, 175), (30, 30, 160), -1)
    cv2.rectangle(frame, (215, 50), (245, 95), (120, 60, 30), -1)
    det = PlayerDetector.__new__(PlayerDetector)
    boxes = np.array([[20, 10, 180, 195], [205, 45, 255, 180]], dtype=np.float64)
    classes = ["player", "player"]
    confs = np.array([0.40, 0.45], dtype=np.float64)
    out_boxes, out_classes, out_confs = det._filter_false_paint_boxes(frame, boxes, classes, confs)
    assert out_boxes.shape == (1, 4)
    assert out_classes == ["player"]
    assert out_confs[0] == 0.45


def test_dedupe_drops_contained_duplicate_but_keeps_distinct_players():
    det = PlayerDetector.__new__(PlayerDetector)
    boxes = np.array(
        [
            [100, 100, 160, 260],   # main player box (highest conf)
            [104, 105, 140, 190],   # torso duplicate mostly inside main box
            [220, 100, 280, 260],   # a separate player
        ],
        dtype=np.float64,
    )
    classes = ["player", "player", "player"]
    confs = np.array([0.9, 0.4, 0.8])
    out_boxes, out_classes, out_confs = det._dedupe(boxes, classes, confs)
    assert out_boxes.shape == (2, 4)
    assert out_confs.tolist() == [0.9, 0.8]


def test_homography_from_vanishing_point_helper_recovers_known_camera():
    H = np.array([[40.0, 0.0, 10.0], [0.0, 35.0, 20.0], [0.002, -0.003, 1.0]])
    vx = H[:, 0] / H[2, 0]
    pairs = []
    for X in ([0.0, 0.0], [30.0, 10.0], [52.5, 40.0]):
        p = H @ np.array([X[0], X[1], 1.0])
        pairs.append((np.array(X), p[:2] / p[2]))
    H_est = _homography_from_vx_points(vx, pairs)
    assert H_est is not None
    assert _valid_homography(H_est, (1080, 1920))
    for X, P in pairs:
        q = H_est @ np.array([X[0], X[1], 1.0])
        assert np.allclose(q[:2] / q[2], P, atol=1e-3)


def test_uploaded_session_is_persisted_and_restored_after_memory_eviction(tmp_path, monkeypatch):
    monkeypatch.setattr(service_mod, "UPLOAD_DIR", tmp_path / "sessions")
    svc = service_mod.ReviewService()
    image_path = tmp_path / "sessions" / "abc123.jpg"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), np.zeros((80, 120, 3), dtype=np.uint8))
    kps = Keypoints(xy=np.zeros((32, 2)), conf=np.zeros(32))
    cal = Calibration(None, None, CalibStatus.FAILED, ("few_points",), kps, np.zeros(32, dtype=bool), float("nan"))
    session = SessionState(
        id="abc123",
        image_path=str(image_path),
        image_shape=(80, 120),
        detections=FrameDetections(np.zeros((1, 4)), ("player",), np.array([0.9])),
        base_team_ids=np.array([0]),
        auto_keypoints=kps,
        auto_calibration=cal,
        auto_calib_source="none",
        title="Saved photo",
    )
    svc._persist(session)
    svc._sessions.clear()
    restored = svc.get("abc123")
    assert restored.id == "abc123"
    assert restored.title == "Saved photo"
    assert restored.detections.classes == ("player",)
    # Manual calibration changes are persisted too.
    restored.manual_keypoints = {0: (10.0, 20.0)}
    svc._sessions.clear()
    svc._persist(restored)
    again = svc.get("abc123")
    assert again.manual_keypoints == {0: (10.0, 20.0)}
