# OffsideIQ ⚽

[![CI](https://github.com/mohamed566666/OffsideIQ/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mohamed566666/OffsideIQ/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/mohamed566666/OffsideIQ?display_name=tag&style=flat-square)](https://github.com/mohamed566666/OffsideIQ/releases)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg?style=flat-square)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)](#quick-start)

**Upload one football photo. Get a perspective-correct offside line, a Law 11 verdict, and an honest uncertainty band — all on your own machine.**

OffsideIQ is a local web application that turns a still football photo into a semi-automated offside review. It detects players and the ball, solves the camera from the pitch markings, draws the real offside line in perspective, and decides **offside**, **onside** or **too close to call** — then lets you inspect and override every judgement.

![OffsideIQ landing page](docs/screenshots/landing.jpg)

| Review studio — clear offside | Too close to call |
| --- | --- |
| ![Review studio](docs/screenshots/workspace-offside.jpg) | ![Tight call](docs/screenshots/workspace-too-close.jpg) |

| Drag pitch landmarks to recalibrate | Demo scenarios |
| --- | --- |
| ![Calibration mode](docs/screenshots/calibration.jpg) | ![Demo scenarios](docs/screenshots/demo-cards.jpg) |

| Fine-tune the offside line left or right |
| --- |
| ![Manual offside line nudge](docs/screenshots/line-nudge.jpg) |

---

## Why it is different

- **Real geometry, not a straight line on the screen.** PnLCalib and a homography map the grass plane to a 105 × 68 m pitch. The offside line is projected back through the camera, so diagonals and perspective in broadcast photos are respected.
- **Law 11 applied in metres.** The governing line is the most advanced of the **second-last opponent** (goalkeeper included), the **ball**, and the **halfway line**. Level is onside. Own half is onside. Goal kicks, throw-ins and corners are not offside.
- **Honest uncertainty.** A 200-replay Monte Carlo simulation perturbs landmarks, boxes, and unseen body extent. If the margin sits inside the resulting band (`max(2σ, 10 cm)`), the verdict is **too close to call** instead of a false sense of precision.
- **Nudge the line left or right.** If the automatic line is a few centimetres off, move it with the **← Left / Right →** buttons (10 cm per click) or the slider (5 cm steps). The line, margin, uncertainty and verdict update immediately, and the manual override is clearly flagged. **Reset line** returns to the automatic line.
- **Human-in-the-loop.** Click any player to change the attacker; click an opponent to override the second-last defender; flip the attack direction; change the restart; or drag pitch landmarks until the projected cyan lines snap onto the painted lines. Everything recalculates live.
- **Two views, one source of truth.** A broadcast-style overlay on the photo and a top-down tactical pitch show the same decision from two perspectives.
- **Export-ready.** Download an annotated PNG with the lines, roles, verdict and measurement summary baked into a shareable graphic.
- **Local and private.** No API keys, no accounts, no cloud. Models run on this computer; uploads are temporary and cleared on restart.
- **Works offline** after the one-time model download.

---

## Quick start

### Windows — one click

Double-click **`start.bat`** (or run `.\start.ps1` in PowerShell). On first launch it will:

1. create `.venv` with Python 3.11/3.12,
2. install `requirements.txt`,
3. download the model weights (~720 MB, once),
4. start the server and open `http://127.0.0.1:8000`.

### Manual start (any OS)

```bash
# Python 3.11 or 3.12 recommended (3.13 may work; 3.14 is not supported by PyTorch yet)
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_models.py
python app.py
```

Open **http://127.0.0.1:8000**. Useful flags:

```bash
python app.py --port 9000          # different port
python app.py --no-browser         # don't open a browser tab
python app.py --warmup             # load vision models before serving
python app.py --host 0.0.0.0       # optional LAN access (only on trusted networks)
```

> First analysis on a cold server typically takes **about 15–30 seconds** (models load + PnLCalib camera solve on CPU). Warm uploads take about **12–15 seconds**; demo scenarios load instantly from cache. Switching attacker/defender/direction/re-running uncertainty takes a fraction of a second. A machine with a supported GPU is much faster if PyTorch is installed with CUDA.

---

## How it works

```
Photo
  │
  ├─► 1. Detect players & ball
  │      YOLO11 football player model (player / goalkeeper / referee / ball)
  │      + dedicated football ball model
  │      + generic YOLO11m COCO fallback for amateur / close-up photos
  │
  ├─► 2. Calibrate the camera
  │      PnLCalib (HRNet keypoint + line heatmaps) → camera matrix
  │      → pitch-to-image homography, verified by a painted-line check
  │      Fallbacks: YOLO pitch-landmark model → paint-line geometry fit
  │      (arcs + straight lines) → manual landmarks
  │
  ├─► 3. Teams & direction
  │      Shirt-colour clustering in Lab + goalkeeper assignment
  │      → automatic attacking direction (or your manual choice)
  │
  ├─► 4. Apply Law 11 in pitch metres
  │      second-last opponent, ball line, halfway line
  │      → margin in metres (positive = beyond the line)
  │
  ├─► 5. Measure uncertainty
  │      200 Monte Carlo replays: ±3 px landmarks, ±2 px boxes, ±0.2 m body extent
  │      → σ, probability beyond the line, tolerance band = max(2σ, 10 cm)
  │
  └─► 6. Verdict + visuals
         OFFSIDE / ONSIDE / TOO CLOSE TO CALL / NO OFFSIDE (restart) / NEEDS REVIEW
         Perspective overlay, tactical SVG pitch, evidence panel, PNG export
```

### The offside rule as implemented

With depth measured from the attacker's own goal line towards the opponents' goal:

- `governing depth = max(second-last opponent depth, ball depth, halfway depth)`
- `margin = attacker depth − governing depth`
- **offside** if `margin > tolerance`
- **onside** if `margin ≤ −tolerance`, or the attacker is in their own half (level with halfway counts as own half)
- **too close to call** when `|margin| ≤ tolerance`
- Level with the second-last opponent or the ball is onside.
- The goalkeeper may be the second-last opponent; the code never assumes a particular defender is the keeper — it sorts all opponents by depth and takes the second deepest.
- Throw-ins, goal kicks and corner kicks: offside does not apply directly, so the verdict is **NO OFFSIDE** with no line.

### Calibration in practice

Automatic calibration is attempted in this order:

1. **PnLCalib** (camera from pitch keypoints + line heatmaps). Best cross-broadcast accuracy. Its camera solve is projected into 32 pitch landmarks, and the homography is accepted only if the projected pitch lines agree with the white paint in the photo.
2. **YOLO pitch landmarks** (fallback model trained on the football pitch detection dataset) if PnLCalib fails or is unavailable.
3. **Paint-line geometry fit** (`geometric_calib.py`) for sparse/wide views where too few landmarks are visible for the learned models. It fits ellipses to the painted centre circle and penalty arcs, extracts straight painted lines (touchlines, halfway line, box edges), proposes correspondences to the known 105 × 68 m pitch spec, and refines the homography directly against the observed white paint using robust least-squares. This recovers a full perspective offside line even when only a handful of arcs/lines are on screen.
4. **Manual calibration** if every automatic attempt fails. Every detected landmark becomes a draggable numbered handle. You can drag handles, add inactive landmarks from the library, remove outliers, or clear everything and place four or more landmarks from scratch. Manual fits are accepted as user-confirmed, but the painted-line score is still shown as advice.

---

## Using the review studio

### Review mode

- **Click any player** to make them the attacker. The model re-reads the offside line through the second-last opponent, ball and halfway line, then recalculates the verdict. **Auto pick** returns to the automatic choice (the most offside-relevant attacker).
- Switch *Click photo to pick* to **Defender** and click an opponent to override the second-last defender. The defender line moves through that player, and a deeper goalkeeper is assumed for the second-last rule.
- **Offside line position**: If the automatic line is inaccurate, click **← Left** / **Right →** to nudge it 10 cm per click in the photo, or drag the slider in 5 cm steps. Positive values move the line towards the goal being attacked (reducing the attacker's margin); the verdict, Monte Carlo confidence and markers all use the adjusted line. `Reset line` returns to automatic. Nudges are limited to ±3 m and can never move the line behind the halfway line. Changing the attacker keeps your nudge; changing the defender, attack direction, calibration or **Reset all** clears it.
- **Attack direction**: `Auto`, `← Left`, `Right →`. Left/right are screen directions and are converted to pitch directions through the camera calibration, so they work on mirrored camera angles.
- **How the phase started**: open play, goal kick, throw-in, or corner kick.
- **Layer chips** under the photo toggle the offside line, defender line, ball line, halfway line, player markers and tags.
- **Zoom** controls enlarge the photo to inspect tight margins.
- **Download PNG** exports the annotated image with a broadcast-style footer.

### Calibration mode

1. Drag numbered handles onto the painted intersections. The cyan overlay shows the pitch markings implied by the current fit; when they sit on the real paint, the calibration is good.
2. Choose an inactive landmark from the list and click its spot in the photo to add it. Use `×` to remove active landmarks.
3. At least **4 spread-out** landmarks are needed; the solve rejects collinear or clustered points.
4. **Auto reset** returns to the automatic solve. **Clear all** starts from an empty list.
5. **Done · Review** returns to the verdict.

### Tactical view

A metric 105 × 68 m top-down pitch shows every detected player, the ball, the offside line and reference lines. Ring colours mark the attacker, second-last defender and any teammates in an offside position. The small `ATTACK →` pill shows the direction used for the decision.

---

## Demo scenarios

The four pre-computed demos use real tactical-camera frames from the public football pitch detection dataset. They showcase the three possible outcomes:

| Scenario | Verdict | Margin | Uncertainty band | Notes |
| --- | --- | --- | --- | --- |
| **Clear offside** | OFFSIDE | +1.71 m | ±71 cm | 17 landmarks, PnLCalib, model agreement 100% |
| **Onside run** | ONSIDE | −2.34 m | ±75 cm | 19 landmarks, PnLCalib, model agreement 100% |
| **Too close to call** | TOO CLOSE | +23 cm | ±63 cm | Leans offside (73% of Monte Carlo replays) |
| **Offside from wide** | OFFSIDE | +1.14 m | ±77 cm | Diagonal ball into the box, 18 landmarks |

Demo images live in `data/demos/`; the pre-computed sessions are in `data/demo_cache/`. To rebuild them after changing the engine:

```bash
python scripts/prepare_demos.py
```

---

## Accuracy, assumptions & honest limits

OffsideIQ is deliberately transparent about what a single photo can and cannot tell you.

- **The moment matters.** The law is judged when the ball is played by a teammate. A still photo only approximates that moment; the app assumes the photo *is* the kick frame.
- **Single-photo camera solve.** PnLCalib is trained on broadcast-style football footage. Wide tactical and broadcast main-camera views with visible pitch markings work best. Ground-level, heavily cropped, heavily obscured, or amateur photos often fail automatic calibration; use manual calibration in that case. A generic COCO person detector improves player/ball detection on those photos, but cannot fix pitch geometry by itself.
- **Auto-selected attacker is a heuristic.** With no click, OffsideIQ selects the attacker with the largest positive margin beyond the line, otherwise the player closest to the line. This is designed to surface the most offside-relevant situation, not to identify who the pass was intended for. Always click the actual receiver if you know it.
- **Team split is heuristic.** Teams are clustered from torso colour; lighting, similar kits, or collisions can mis-assign a player. You can always pick the attacker and second-last defender manually.
- **Body extent.** The law counts head, body and feet, not hands/arms. This engine projects the bottom-centre of each bounding box to the ground and models unseen body extent as ±0.2 m noise inside the Monte Carlo band. It does not perform 3D pose estimation. Very tight calls are therefore reported as *too close to call* rather than guessed.
- **Detection fusion & clean-up.** The football detector is fused with a generic COCO person detector when players are sparse, when no goalkeeper is classified or for amateur photos, so occluded keepers and crowded penalty-area players are recovered. Partial duplicate boxes (a torso box inside a full-player box) and low-confidence boxes that sit on painted white lines are dropped before team clustering and offside selection.
- **Ball detection.** If no ball is detected, the app says so, assumes the ball is not beyond the defender line, and widens its warnings. A dedicated ball model, COCO sports-ball checks and a penalty-spot filter reduce false positives.
- **Restarts and deflections.** Offside from throw-ins, goal kicks and corners is not applicable. Deflections, deliberate plays and interfering with an opponent are judgement calls outside the scope of a single-photo geometric check.
- **Not an official VAR system.** Use it for analysis, learning, content and discussion. Final decisions belong to match officials.

---

## API reference

All endpoints are local JSON unless noted. Interactive docs are at `/api/docs`.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service status, whether models are loaded, demo count |
| `GET` | `/api/demos` | List demo scenarios with cached verdict summaries |
| `POST` | `/api/demos/{slug}` | Load a cached demo session and return a full analysis payload. Body: optional analysis options |
| `POST` | `/api/analyze` | Upload a photo (`multipart/form-data`, field `file`). Runs detection, calibration and analysis |
| `POST` | `/api/sessions/{id}/analyze` | Re-run analysis on a cached or persisted session (loaded from disk on demand). Body: `{ "receiver_id": int|null, "defender_id": int|null, "direction": "auto"|"screen_left"|"screen_right", "restart": "open_play"|"goal_kick"|"throw_in"|"corner_kick", "line_shift_m": float }`. `line_shift_m` is an optional manual offside line nudge in metres along the attacking direction (positive = towards the opponents' goal, range ±3 m; the effective value is clamped to pitch bounds and echoed back in `options` and `law`). |
| `POST` | `/api/sessions/{id}/calibrate` | Manual calibration. Body: `{ "keypoints": { "0": [x, y], ... }, "options": {...} }` or `{ "reset": true, "options": {...} }` |
| `GET` | `/api/sessions/{id}/image` | The normalised JPEG used for the session |

The analysis payload contains `calibration` (status, source, reprojection error, line score, active keypoints, projected markings), `detections` (players with boxes, team ids, pitch coordinates, roles and margins; ball), `law` (verdict, margin, Monte Carlo stats, governing line, checks, notes, warnings, plus `line_shift_m`, `line_shift_limits_m`, `line_shift_screen_sign` and `base_offside_line_x` for the manual line control), `lines` (pixel segments for overlays; the offside segment reflects any manual nudge) and `options`.

**Sessions never expire.** Every uploaded photo is persisted under `data/sessions/` (image + pickled analysis state, including manual calibration changes) so the same review session can be reopened indefinitely, even after a server restart. The browser also remembers the last uploaded session and restores it on reload.

---

## Project layout

```
app.py                      Entry point: uvicorn + auto-open browser
backend/
  main.py                   FastAPI routes, static serving, SPA fallback
  service.py                Session cache, upload validation, demo loading
  engine/
    analyze.py              Law 11 orchestration, auto-pick, payload building
    calibrate.py            Homography fit, validation, painted-line check
    geometric_calib.py      Paint-line fallback (ellipse arcs + straight lines → homography)
    detect.py               YOLO football players/ball, COCO fusion, dedupe, PnLCalib hub
    offside.py              Pure Law 11 functions
    pnlcalib.py             PnLCalib wrapper
    pitch.py                FIFA pitch geometry, landmarks, markings
    project.py              Projection and pixel clipping helpers
    teams.py                Shirt-colour team clustering, keeper assignment
    uncertainty.py          Fast Monte Carlo uncertainty estimation
    types.py                Shared dataclasses
third_party/pnlcalib/       Vendored PnLCalib inference code (GPL-2.0-or-later)
static/
  index.html, styles.css, app.js, fonts/, img/, demo_thumbs/, favicon.svg
data/
  demos.json, demos/        Curated demo photos
  demo_cache/               Pre-computed demo sessions (pickle + summary JSON)
  uploads/                  Ephemeral uploads (cleared at startup)
models/                     Downloaded weights (not committed; see fetch script)
scripts/
  fetch_models.py           Download YOLO + PnLCalib weights
  prepare_demos.py          Recompute demo sessions, summaries and thumbnails
  train_aggressive.py       Aggressive augmentation + YOLO fine-tuning pipeline
tests/                      Fast unit + API tests (pytest)
docs/screenshots/           Screenshots used in this README
```

---

## Models & data

| Asset | Source | License |
| --- | --- | --- |
| Player / referee / ball detector | [`martinjolif/yolo-football-player-detection`](https://huggingface.co/martinjolif/yolo-football-player-detection) (YOLO11m fine-tune) | AGPL-3.0 |
| Dedicated ball detector | [`martinjolif/yolo-football-ball-detection`](https://huggingface.co/martinjolif/yolo-football-ball-detection) (YOLO11n fine-tune) | AGPL-3.0 |
| Pitch landmark fallback | [`martinjolif/yolo-football-pitch-detection`](https://huggingface.co/martinjolif/yolo-football-pitch-detection) (YOLOv8x-pose fine-tune, 32 keypoints) | AGPL-3.0 |
| Generic person / sports-ball fallback | Ultralytics YOLO11m (COCO) | AGPL-3.0 |
| PnLCalib models `SV_kp`, `SV_lines` | [mguti97/PnLCalib release v1.0.0](https://github.com/mguti97/PnLCalib/releases/tag/v1.0.0) | CC BY 4.0 (code GPL-2.0-or-later) |
| Demo frames | Football pitch detection dataset (`roboflow-jvuqo/football-field-detection-f07vi`, via `martinjolif/football-pitch-detection`); originally DFL Bundesliga Data Shootout | CC BY 4.0 annotations; frames remain subject to their original terms — used here as research/demo samples |
| Fonts | Barlow Condensed, Inter (bundled WOFF2) | SIL Open Font License 1.1 |

See `THIRD_PARTY_NOTICES.md` for full attribution and license notes.

---

## Development

```bash
# fast test suite (no model inference needed; uses cached demos)
pip install -r requirements-test.txt
python -m pytest

# rebuild demo cache after engine changes
python scripts/prepare_demos.py

# auxiliary: use the YOLO pitch keypoint model instead of PnLCalib
set OFFSIDE_PITCH_MODEL=yolo        # Windows cmd
$env:OFFSIDE_PITCH_MODEL="yolo"    # PowerShell
```

### Aggressive-data training

`scripts/train_aggressive.py` builds aggressively augmented copies of the football
player/pitch datasets (perspective warps, zoom/crops, mirroring with pitch-keypoint
remapping, broadcast resolution loss, JPEG compression, motion blur, harsh lighting,
noise, scoreboard/ad-board occlusions and random erasing) while transforming every box
and 32-keypoint label analytically. It then fine-tunes a YOLO detector/pose model on
CPU and saves the weights under `models/`:

```bash
# download the raw datasets (Hugging Face: martinjolif/football-player-detection,
# martinjolif/football-pitch-detection) into data/training/raw/ then:
python scripts/train_aggressive.py --task player --copies 1 --epochs 4 --imgsz 416
python scripts/train_aggressive.py --task pitch --copies 1 --epochs 8 --imgsz 416 --freeze 10
```

The geometric calibration fallback in `backend/engine/geometric_calib.py` is the main
guard for extreme sparse-marking views; the training pipeline provides domain-robust
auxiliary weights (`models/yolo-football-player-detection-agg.pt`,
`models/yolo-football-pitch-detection-agg.pt`) and a reproducible recipe.

Environment variables: `OFFSIDE_HOST`, `OFFSIDE_PORT`, `OFFSIDE_PITCH_MODEL` (`pnlcalib` or `yolo`).

The frontend is plain HTML/CSS/JS with no build step. Canvas overlays are drawn at native image resolution; calibration overlays are fitted around off-frame landmarks so they remain draggable.

### Engineering workflow

This repository is maintained with a trunk-based, pull-request workflow:

- **`main` is always releasable and protected.** Changes land through short-lived branches (`feat/…`, `fix/…`, `docs/…`, `test/…`, `ci/…`, `chore/…`) and squash-merged pull requests.
- **Conventional Commits** are required for every commit and PR title: `feat(engine): …`, `fix(ui): …`, `docs: …`, `test: …`, `ci: …`, `chore(release): …`.
- **CI** runs the test suite on Python 3.11 and 3.12, compiles the Python sources, checks JavaScript syntax and validates JSON manifests on every push and pull request.
- **Releases** follow [Semantic Versioning](https://semver.org/). Each release has an annotated tag, a `CHANGELOG.md` entry and a GitHub Release. The current release is **v1.0.0**.

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) for the branching model, commit message rules, pull request checklist and release process. Release history lives in [`CHANGELOG.md`](CHANGELOG.md); citation metadata is in [`CITATION.cff`](CITATION.cff).

---

## Licences

This project is released under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see `LICENSE` — because it builds on AGPL-3.0 YOLO weights/models and vendors GPL-2.0-or-later PnLCalib code. If you deploy a modified version as a network service, AGPL-3.0 requires you to offer its source to users.

## Credits

- **PnLCalib** — M. Gutiérrez-Pérez and A. Agudo, *"No Bells, Just Whistles: Sports Field Registration by Leveraging Geometric Properties"* (CVPR 2024) and its extension. Inference code vendored under GPL-2.0-or-later; weights CC BY 4.0.
- **martinjolif** — football player, ball and pitch YOLO fine-tunes and the football pitch detection dataset.
- **Roboflow Sports** — `SoccerPitchConfiguration` structure and pitch topology (MIT); our pitch specification and drawing code are adapted from it.
- **Semi-Automated Offside Assistant** (`Corv0id/offside-assistant`, AGPL-3.0) — inspired and provided the reference approach for calibration validation, painted-line check, team split and Monte Carlo uncertainty. Several engine modules in this project are adapted from that work under the same license.
- **Ultralytics** — YOLO models and training framework (AGPL-3.0).

---

*Built for the beautiful game. If it's too close to call, OffsideIQ will tell you so.*
