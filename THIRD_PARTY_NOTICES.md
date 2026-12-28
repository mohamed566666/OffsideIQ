# Third-party notices & attributions

OffsideIQ is distributed under the **GNU Affero General Public License v3.0** (see `LICENSE`). It incorporates or depends on the following third-party works.

## PnLCalib (vendored inference code + weights)

- **Work:** PnLCalib — *No Bells, Just Whistles: Sports Field Registration by Leveraging Geometric Properties* (CVPR 2024) and its extension, by M. Gutiérrez-Pérez and A. Agudo.
- **Code:** https://github.com/mguti97/PnLCalib — licensed **GPL-2.0-or-later**. The inference subset is vendored in `third_party/pnlcalib/` together with its `LICENSE` file. It is used unmodified except for packaging inside this application.
- **Weights:** `SV_kp` and `SV_lines` from the PnLCalib v1.0.0 release, licensed **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/). Downloaded by `scripts/fetch_models.py`.

## Ultralytics YOLO models

- **Ultralytics YOLO** framework and pretrained weights — **AGPL-3.0**. https://github.com/ultralytics/ultralytics
- **YOLO11m (COCO)** used as the generic person / sports-ball fallback — AGPL-3.0. Downloaded from the Ultralytics assets release.

## Football fine-tuned models by martinjolif

- **YOLO Football Player Detection** — YOLO11m fine-tune for player, goalkeeper, referee and ball. https://huggingface.co/martinjolif/yolo-football-player-detection — **AGPL-3.0**.
- **YOLO Football Ball Detection** — YOLO11n fine-tune for the ball. https://huggingface.co/martinjolif/yolo-football-ball-detection — **AGPL-3.0**.
- **YOLO Football Pitch Detection** — YOLOv8x-pose fine-tune for 32 pitch landmarks. https://huggingface.co/martinjolif/yolo-football-pitch-detection — **AGPL-3.0**.

## Football pitch detection dataset / demo frames

- **Dataset:** `roboflow-jvuqo/football-field-detection-f07vi` (Roboflow Universe), mirrored as `martinjolif/football-pitch-detection` on Hugging Face. Annotations licensed **CC BY 4.0**.
- **Frames:** Sourced from the DFL Bundesliga Data Shootout (Kaggle). The dataset notes that frames are subject to competition-use terms; they are included here only as small attribution-bearing demo samples for research and demonstration. Replace `data/demos/*.jpg` and re-run `scripts/prepare_demos.py` if you need a different licence posture.
- Roboflow page: https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi

## Roboflow Sports

- **Work:** `roboflow/sports` — https://github.com/roboflow/sports — **MIT License**.
- The 32-vertex pitch layout, edge connectivity and overall pitch drawing topology in `backend/engine/pitch.py` are adapted from `sports/configs/soccer.py` (`SoccerPitchConfiguration`), with real-world 105 × 68 m dimensions and custom rendering code.

## Semi-Automated Offside Assistant (reference implementation)

- **Work:** `Corv0id/offside-assistant` — https://github.com/Corv0id/offside-assistant — **AGPL-3.0**.
- Several engine ideas and code paths in `backend/engine/` are adapted from this project under the same AGPL-3.0 licence: homography fitting and geometric checks, painted-line agreement check, team split heuristics, Law 11 pure-function structure, Monte Carlo uncertainty framework, landmark naming and the general semi-automated workflow. OffsideIQ extends the approach with a packaged ONNX-free local FastAPI web UI, interactive canvas overlays, a browser-based draggable calibration editor, tactical SVG view, a generic COCO fallback detector and export graphics.

## Fonts

- **Barlow Condensed** — Jeremy Tribby — SIL Open Font License 1.1.
- **Inter** — Rasmus Andersson — SIL Open Font License 1.1.
- Bundled as WOFF2 subsets in `static/fonts/` from Google Fonts.

## Python libraries

FastAPI, Uvicorn, Starlette, NumPy, OpenCV, Pillow, scikit-learn, SciPy, Shapely, Matplotlib, PyTorch, TorchVision, Ultralytics, pytest and their transitive dependencies are used under their respective licences (MIT, BSD, Apache-2.0, LGPL/PSF-style, etc.). See each package's metadata for details.

## Trademarks & personality rights

Club names, competition names, kits, logos, and persons that may appear in demo frames belong to their respective owners. Their appearance in sample images does not imply endorsement.
