# Aggressive-data training & robustness notes

This document records the robustness work for hard broadcast/photo cases and the
aggressive-augmentation training runs used to produce auxiliary weights.

## Data

Downloaded from Hugging Face (CC BY 4.0, `martinjolif`):

| Dataset | Images | Use |
| --- | --- | --- |
| `martinjolif/football-player-detection` | 298 train / 49 val | player, goalkeeper, referee, ball detector |
| `martinjolif/football-pitch-detection` | 255 train / 34 val | 32-keypoint pitch landmark pose model |

`scripts/train_aggressive.py` generates aggressively augmented copies before training.
Labels are transformed analytically so ground truth stays exact:

- perspective warps + zoom/crops + translation/rotation (camera shake, handheld, tactical cameras)
- horizontal mirroring with the 32-keypoint `flip_idx` remapping
- broadcast resolution down-scaling, JPEG compression, motion blur, Gaussian noise
- brightness/contrast/gamma and HSV/colour-temperature shifts
- scoreboard/ad-board strips and random erasing occlusions
- Ultralytics on-the-fly mosaic / mixup / copy-paste / erasing / HSV / translate / scale

## Runs (CPU)

```bash
python scripts/train_aggressive.py --task player --copies 1 --epochs 4 --imgsz 416 --model yolo11n.pt
python scripts/train_aggressive.py --task pitch  --copies 1 --epochs 8 --imgsz 416 --model yolo11n-pose.pt --freeze 10
```

| Run | Train images | Time | Validation metrics | Weights |
| --- | --- | --- | --- | --- |
| player (YOLO11n) | 596 (298 + 298 aggressive) | 680 s | box mAP50 0.372 · player AP50 0.787 / recall 0.867 | `models/yolo-football-player-detection-agg.pt` |
| pitch (YOLO11n-pose, 32 kpts) | 510 (255 + 255 aggressive) | 800 s | box mAP50 0.998 · pose mAP50 0.294 | `models/yolo-football-pitch-detection-agg.pt` |

The aggressive nano player detector is wired in as a last-resort recall boost only when
both the specialist football detector and the COCO detector find no people. The
aggressive pitch pose model is used only as a final automatic attempt (after PnLCalib,
the YOLO pitch model and the paint-line geometric solver), with a strict painted-line
score check.

## Bad-case fixes

| Case | Failure before | Fix | Result |
| --- | --- | --- | --- |
| `Screenshot (107).png` | PnLCalib found 0 keypoints; YOLO pitch homography hallucinated the centre circle and failed the line check (`10.57 > 9`); verdict **NEEDS REVIEW** with no offside line | Paint-line geometric solver extracts the two painted arcs + halfway/touchline, fits the homography directly to white paint (`line_score 0.50`) | Line drawn, decision **TOO CLOSE** (margin −0.31 m, inside ±0.57 m band) with 15 players |
| `Screenshot (111).png` | Missed keeper/players and ball; only 8 boxes, duplicate torso box, ball held by keeper missed | COCO person/ball fusion, dedupe, paint-line false-positive filter; ball-in-hands case still flagged as ball unknown | 9 players incl. recovered keeper & sliding attacker; line drawn through second-last defender, **TOO CLOSE** (−0.17 m) |
| `Screenshot (112).png` | White painted penalty-box line was detected as a player (box 14); COCO missed the yellow keeper; automatic line could be anchored to a false defender | Painting false-positive filter removes the line box; COCO recovers keeper; duplicate suppression cleans the crowded area | Defender/line anchored to a real defender; **OFFSIDE** (+0.55 m) |

## Performance / persistence

- Sessions are serialised under `data/sessions/` (`<id>.jpg` + `<id>.pkl`) forever;
  memory only keeps an LRU cache of 64 sessions and reloads from disk on demand.
- Manual calibration changes are written back to the session pickle.
- The frontend stores the last session id + options in `localStorage` and resumes it on
  page reload (falling back to the cached demo if a demo session expired).
