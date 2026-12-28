"""Fast API tests. These use the pre-computed demo sessions, so no model inference is needed."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.service import UserError, decode_upload

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    from backend.main import app

    return TestClient(app)


@pytest.fixture(scope="module")
def demo_payload(client):
    r = client.post("/api/demos/clear-offside", json={})
    assert r.status_code == 200, r.text
    return r.json()


def test_health_and_demo_list(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    demos = client.get("/api/demos").json()["demos"]
    slugs = {d["slug"] for d in demos}
    assert {"clear-offside", "onside-run", "too-close", "wide-offside"} <= slugs
    by_slug = {d["slug"]: d for d in demos}
    assert by_slug["clear-offside"]["verdict"] == "offside"
    assert by_slug["onside-run"]["verdict"] == "onside"
    assert by_slug["too-close"]["verdict"] == "too_close"
    assert by_slug["clear-offside"]["ready"] is True


def test_demo_payload_structure(demo_payload):
    p = demo_payload
    assert p["law"]["verdict"] == "offside"
    assert p["law"]["margin_m"] > p["law"]["tolerance_m"] > 0
    assert p["calibration"]["status"] == "ok"
    assert p["calibration"]["source"] == "pnlcalib"
    assert len(p["calibration"]["markings"]) > 5
    assert len(p["detections"]["players"]) >= 18
    assert p["detections"]["ball"] is not None
    assert p["lines"]["offside"] is not None and len(p["lines"]["offside"]["points"]) == 2
    # exactly one attacker and one defender in the auto interpretation
    atk = [pl for pl in p["detections"]["players"] if pl["attacker"]]
    dfd = [pl for pl in p["detections"]["players"] if pl["defender"]]
    assert len(atk) == 1 and len(dfd) == 1
    assert p["law"]["attacker_id"] == atk[0]["id"] and p["law"]["defender_id"] == dfd[0]["id"]
    assert atk[0]["team"] != dfd[0]["team"]


def test_image_endpoint(client, demo_payload):
    url = demo_payload["image"]["url"]
    r = client.get(url)
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/jpeg")
    assert len(r.content) > 10_000


def test_manual_attacker_and_defender_overrides(client, demo_payload):
    sid = demo_payload["id"]
    players = demo_payload["detections"]["players"]
    attacker = next(pl for pl in players if pl["attacker"])
    other = next(pl for pl in players if pl["team"] == attacker["team"] and pl["id"] != attacker["id"])
    # Select another teammate as attacker -> becomes manual and verdict changes (onside)
    r = client.post(f"/api/sessions/{sid}/analyze", json={"receiver_id": other["id"]})
    p = r.json()
    assert r.status_code == 200
    assert p["law"]["attacker_id"] == other["id"]
    assert p["options"]["auto_receiver"] is False
    assert p["law"]["verdict"] == "onside"
    # Override the second-last defender with a different opponent
    opponent = next(pl for pl in players if pl["team"] != attacker["team"] and pl["id"] != attacker["id"] and not pl["goalkeeper"])
    r = client.post(f"/api/sessions/{sid}/analyze", json={"receiver_id": attacker["id"], "defender_id": opponent["id"]})
    p = r.json()
    assert p["law"]["defender_manual"] is True
    assert p["law"]["defender_id"] == opponent["id"]
    assert p["law"]["defender_line_x"] == pytest.approx(opponent["pitch"][0], abs=0.02)
    # Override defender while keeping auto attacker (the common UI flow)
    r = client.post(f"/api/sessions/{sid}/analyze", json={"defender_id": opponent["id"]})
    p = r.json()
    assert p["law"]["defender_manual"] is True and p["law"]["defender_id"] == opponent["id"]
    assert p["law"]["attacker_id"] != opponent["id"]


def test_bad_defender_override_is_undecidable(client, demo_payload):
    sid = demo_payload["id"]
    attacker = next(pl for pl in demo_payload["detections"]["players"] if pl["attacker"])
    r = client.post(f"/api/sessions/{sid}/analyze", json={"receiver_id": attacker["id"], "defender_id": attacker["id"]})
    p = r.json()
    assert p["law"]["verdict"] == "undecidable"


def test_direction_restart_and_reset(client, demo_payload):
    sid = demo_payload["id"]
    attacker = next(pl for pl in demo_payload["detections"]["players"] if pl["attacker"])
    base = {"receiver_id": attacker["id"], "direction": "auto", "restart": "open_play"}
    p = client.post(f"/api/sessions/{sid}/analyze", json=base).json()
    assert p["law"]["verdict"] == "offside"
    # Throw-in: offside does not apply, no line
    p = client.post(f"/api/sessions/{sid}/analyze", json={**base, "restart": "throw_in"}).json()
    assert p["law"]["verdict"] == "not_applicable"
    assert p["lines"]["offside"] is None and p["law"]["margin_m"] is None
    # Explicit left direction puts the attacker in their own half -> onside
    p = client.post(f"/api/sessions/{sid}/analyze", json={**base, "direction": "screen_left"}).json()
    assert p["law"]["attack_dir"] == -1
    assert p["law"]["verdict"] == "onside"
    # Restart and auto direction returns to the original decision
    p = client.post(f"/api/sessions/{sid}/analyze", json={"receiver_id": None, "defender_id": None, "direction": "auto", "restart": "open_play"}).json()
    assert p["options"]["auto_receiver"] is True
    assert p["law"]["attacker_id"] == attacker["id"]
    assert p["law"]["verdict"] == "offside"


def test_manual_calibration_endpoint(client, demo_payload):
    sid = demo_payload["id"]
    kps = demo_payload["calibration"]["keypoints"]
    pts = {str(k["index"]): [k["x"], k["y"]] for k in kps}
    r = client.post(f"/api/sessions/{sid}/calibrate", json={"keypoints": pts})
    p = r.json()
    assert r.status_code == 200 and p["calibration"]["source"] == "manual"
    assert p["calibration"]["status"] == "ok"
    assert p["law"]["verdict"] == "offside"
    # Removing landmarks below four breaks the solve and yields an undecidable verdict
    r = client.post(f"/api/sessions/{sid}/calibrate", json={"keypoints": dict(list(pts.items())[:3])})
    p = r.json()
    assert p["calibration"]["status"] == "failed" and "few_points" in p["calibration"]["flags"]
    assert p["law"]["verdict"] == "undecidable"
    # Invalid indices are rejected with a helpful 400
    r = client.post(f"/api/sessions/{sid}/calibrate", json={"keypoints": {"99": [0, 0]}})
    assert r.status_code == 400
    # Reset returns to the automatic PnLCalib solution
    r = client.post(f"/api/sessions/{sid}/calibrate", json={"reset": True})
    p = r.json()
    assert p["calibration"]["source"] == "pnlcalib" and p["calibration"]["status"] == "ok"
    assert p["law"]["verdict"] == "offside"


def test_manual_offside_line_shift(client, demo_payload):
    sid = demo_payload["id"]
    attacker = next(pl for pl in demo_payload["detections"]["players"] if pl["attacker"])
    sign = demo_payload["law"]["line_shift_screen_sign"]
    assert sign in (-1, 1)
    base_x = demo_payload["law"]["offside_line_x"]
    base_margin = demo_payload["law"]["margin_cm"]
    # Positive depth shift moves the line toward the goal the attackers are attacking: margin shrinks by the same amount.
    r = client.post(f"/api/sessions/{sid}/analyze", json={"receiver_id": attacker["id"], "line_shift_m": 0.5})
    p = r.json()
    assert p["law"]["line_shift_m"] == pytest.approx(0.5)
    assert p["options"]["line_shift_m"] == pytest.approx(0.5)
    assert p["law"]["base_offside_line_x"] == pytest.approx(base_x)
    assert p["law"]["offside_line_x"] == pytest.approx(base_x + 0.5 * p["law"]["attack_dir"])
    assert p["law"]["margin_cm"] == pytest.approx(base_margin - 50.0, abs=0.2)
    assert any(c["label"] == "Manual offside line" for c in p["law"]["checks"])
    assert any("manually nudged" in n for n in p["law"]["notes"])
    # Negative shift moves the line the other way and increases the margin.
    r = client.post(f"/api/sessions/{sid}/analyze", json={"receiver_id": attacker["id"], "line_shift_m": -0.4})
    p = r.json()
    assert p["law"]["line_shift_m"] == pytest.approx(-0.4)
    assert p["law"]["margin_cm"] == pytest.approx(base_margin + 40.0, abs=0.2)
    # Limits clamp large or nonsensical requests and stay inside the pitch.
    r = client.post(f"/api/sessions/{sid}/analyze", json={"receiver_id": attacker["id"], "line_shift_m": 99})
    p = r.json()
    assert p["law"]["line_shift_m"] == pytest.approx(3.0)
    assert p["options"]["line_shift_m"] == pytest.approx(3.0)
    lo, hi = p["law"]["line_shift_limits_m"]
    assert lo == pytest.approx(-3.0) and hi == pytest.approx(3.0)
    r = client.post(f"/api/sessions/{sid}/analyze", json={"receiver_id": attacker["id"], "line_shift_m": "not-a-number"})
    assert r.json()["law"]["line_shift_m"] == 0.0
    # A shift can flip the verdict: shifting 3 m toward the goal puts this attacker onside.
    r = client.post(f"/api/sessions/{sid}/analyze", json={"receiver_id": attacker["id"], "line_shift_m": 3.0})
    assert r.json()["law"]["verdict"] == "onside"


def test_line_shift_flips_a_tight_call(client):
    p = client.post("/api/demos/too-close", json={}).json()
    sid = p["id"]
    assert p["law"]["verdict"] == "too_close"
    # Nudging the line away from the goal makes the attacker clearly beyond it -> offside.
    q = client.post(f"/api/sessions/{sid}/analyze", json={"line_shift_m": -0.5}).json()
    assert q["law"]["verdict"] == "offside"
    assert q["law"]["margin_cm"] > q["law"]["tolerance_cm"]
    assert q["law"]["leaning"] is None and q["law"]["confidence"] is not None
    # Restart where offside does not apply ignores the nudge.
    q = client.post(f"/api/sessions/{sid}/analyze", json={"line_shift_m": -0.5, "restart": "corner_kick"}).json()
    assert q["law"]["verdict"] == "not_applicable" and q["law"]["line_shift_m"] == 0.0


def test_unknown_demo_and_session(client):
    assert client.post("/api/demos/does-not-exist", json={}).status_code == 400
    assert client.post("/api/sessions/nope/analyze", json={}).status_code == 404
    assert client.get("/api/sessions/nope/image").status_code == 404


def _image_bytes(w, h, mode="RGB", fmt="PNG"):
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., 1] = 128
    im = Image.fromarray(arr).convert(mode)
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def test_decode_upload_validation():
    # Valid image passes and is normalised to JPEG
    frame, jpeg = decode_upload(_image_bytes(800, 500, fmt="PNG"))
    assert frame.shape == (500, 800, 3) and jpeg[:2] == b"\xff\xd8"
    # Oversized dimensions are downscaled to <= 1920 on the long side
    frame, _ = decode_upload(_image_bytes(2600, 1300, fmt="JPEG"))
    assert max(frame.shape[:2]) == 1920
    # RGBA images flatten safely
    frame, _ = decode_upload(_image_bytes(420, 300, mode="RGBA", fmt="PNG"))
    assert frame.shape == (300, 420, 3)
    with pytest.raises(UserError):
        decode_upload(b"")
    with pytest.raises(UserError):
        decode_upload(b"not an image at all")
    with pytest.raises(UserError):
        decode_upload(_image_bytes(120, 120))  # too small


def test_upload_endpoint_rejects_bad_files(client):
    r = client.post("/api/analyze", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    r = client.post("/api/analyze", files={"file": ("tiny.png", _image_bytes(100, 100), "image/png")})
    assert r.status_code == 400
