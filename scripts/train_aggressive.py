"""Build aggressively augmented football datasets and fine-tune YOLO models.

The augmentation layer simulates real broadcast/photo conditions that break naive
detectors and pitch solvers:

* extreme zoom/crops and perspective warps (camera shake, handheld, tactical cameras),
* horizontal mirroring with pitch-keypoint index remapping,
* broadcast-like resolution down-scaling, JPEG compression and motion blur,
* harsh lighting, colour-temperature shifts, gamma and noise,
* occlusions (players/ad boards/scoreboards/random erasing).

Labels (boxes and 32 pitch keypoints) are transformed analytically so every augmented
image keeps exact ground truth. The script then fine-tunes Ultralytics YOLO models:

    python scripts/train_aggressive.py --task player --copies 1 --epochs 4
    python scripts/train_aggressive.py --task pitch  --copies 1 --epochs 4

Outputs go to data/training/prepared/<task>, weights to models/ and a report next to
the prepared dataset.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "data" / "training" / "raw"
PREPARED_ROOT = ROOT / "data" / "training" / "prepared"
MODELS_DIR = ROOT / "models"

PITCH_FLIP_IDX = [
    24, 25, 26, 27, 28, 29, 22, 23, 21, 17, 18, 19, 20, 13, 14, 15, 16,
    9, 10, 11, 12, 8, 6, 7, 0, 1, 2, 3, 4, 5, 31, 30,
]
PLAYER_NAMES = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}


def _rand_homography(w: int, h: int, rng: random.Random) -> np.ndarray:
    """Random perspective warp + zoom crop + rotation around the image frame."""
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    # Zoom/crop: destination quad may extend beyond the frame; warp keeps original size.
    zoom = rng.uniform(1.0, 1.28)  # >1 = zoom in (crop)
    cx, cy = w * 0.5, h * 0.5
    base = np.float32([[cx, cy], [cx, cy], [cx, cy], [cx, cy]])
    corners = src - np.array([cx, cy], dtype=np.float32)
    corners = corners * zoom
    ang = math.radians(rng.uniform(-5.0, 5.0))
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float32)
    corners = corners @ R.T + np.array([cx, cy], dtype=np.float32)
    # random perspective jitter + shift
    amp = 0.045
    jitter = np.array([[rng.uniform(-amp, amp) * w, rng.uniform(-amp, amp) * h] for _ in range(4)], dtype=np.float32)
    dx, dy = rng.uniform(-0.06, 0.06) * w, rng.uniform(-0.06, 0.06) * h
    dst = corners + jitter + np.array([dx, dy], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32))


def _photometric(img: np.ndarray, rng: random.Random, aggressive: bool = True) -> np.ndarray:
    out = img.astype(np.float32)
    # brightness / contrast / gamma
    alpha = rng.uniform(0.75, 1.30)
    beta = rng.uniform(-25, 25)
    out = out * alpha + beta
    if aggressive and rng.random() < 0.5:
        gamma = rng.uniform(0.65, 1.55)
        out = 255.0 * np.power(np.clip(out, 0, 255) / 255.0, gamma)
    out = np.clip(out, 0, 255).astype(np.uint8)
    # HSV jitter (floodlights, sun/shade, colour cast)
    if rng.random() < 0.8:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-12, 12)) % 180
        hsv[..., 1] *= rng.uniform(0.65, 1.35)
        hsv[..., 2] *= rng.uniform(0.75, 1.25)
        out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    # resolution degradation typical of broadcast streams / screenshots
    if aggressive and rng.random() < 0.45:
        scale = rng.uniform(0.45, 0.85)
        h, w = out.shape[:2]
        small = cv2.resize(out, (max(32, int(w * scale)), max(18, int(h * scale))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    # motion blur
    if rng.random() < 0.35:
        k = rng.choice([3, 5, 7, 9])
        ker = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            ker[k // 2, :] = 1.0
        else:
            np.fill_diagonal(ker, 1.0)
        ker /= ker.sum()
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
        ker = cv2.warpAffine(ker, M, (k, k))
        ker /= max(ker.sum(), 1e-6)
        out = cv2.filter2D(out, -1, ker)
    # gaussian noise
    if rng.random() < 0.4:
        sigma = rng.uniform(4, 16)
        noise = np.random.default_rng(rng.randint(0, 10**8)).normal(0, sigma, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    # random occlusions: scoreboard bars / ad-board strips / random erasing
    h, w = out.shape[:2]
    if rng.random() < 0.35:
        for _ in range(rng.randint(1, 2)):
            bw, bh = int(w * rng.uniform(0.08, 0.28)), int(h * rng.uniform(0.02, 0.07))
            x0, y0 = rng.randint(0, max(1, w - bw)), rng.randint(0, max(1, h - bh))
            col = tuple(int(c) for c in rng.choice([(20, 20, 20), (235, 235, 235), (40, 40, 160), (40, 120, 40), (140, 60, 20)]))
            cv2.rectangle(out, (x0, y0), (x0 + bw, y0 + bh), col, -1)
    if aggressive and rng.random() < 0.35:
        for _ in range(rng.randint(1, 3)):
            bw, bh = int(w * rng.uniform(0.03, 0.12)), int(h * rng.uniform(0.04, 0.16))
            x0, y0 = rng.randint(0, max(1, w - bw)), rng.randint(0, max(1, h - bh))
            patch = out[y0:y0 + bh, x0:x0 + bw].astype(np.float32)
            out[y0:y0 + bh, x0:x0 + bw] = np.clip(patch * rng.uniform(0.25, 0.75)
                                                   + rng.uniform(5, 35), 0, 255).astype(np.uint8)
    # JPEG compression noise
    if rng.random() < 0.5:
        q = rng.randint(28, 78)
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def _augment_player(img, labels, rng):
    h, w = img.shape[:2]
    M = _rand_homography(w, h, rng)
    warped = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    flip = rng.random() < 0.5
    if flip:
        warped = cv2.flip(warped, 1)
    warped = _photometric(warped, rng)
    out_labels = []
    for cls, x, y, bw, bh in labels:
        x1, y1, x2, y2 = (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h
        corners = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
        pts = cv2.perspectiveTransform(corners, M).reshape(-1, 2)
        if flip:
            pts[:, 0] = (w - 1) - pts[:, 0]
        nx1, ny1 = pts[:, 0].min() / w, pts[:, 1].min() / h
        nx2, ny2 = pts[:, 0].max() / w, pts[:, 1].max() / h
        nx1, nx2 = max(0.0, nx1), min(1.0, nx2)
        ny1, ny2 = max(0.0, ny1), min(1.0, ny2)
        nw, nh = nx2 - nx1, ny2 - ny1
        if nw <= 0.004 or nh <= 0.008:
            continue
        # Drop mostly-cropped boxes (more than 65% outside the frame).
        orig_pts = cv2.perspectiveTransform(
            np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2), M
        ).reshape(-1, 2)
        if flip:
            orig_pts[:, 0] = (w - 1) - orig_pts[:, 0]
        vis = ((orig_pts[:, 0] >= 0) & (orig_pts[:, 0] < w) & (orig_pts[:, 1] >= 0) & (orig_pts[:, 1] < h)).sum()
        if vis < 3:
            continue
        out_labels.append((cls, (nx1 + nx2) / 2, (ny1 + ny2) / 2, nw, nh))
    return warped, out_labels


def _augment_pitch(img, labels, rng):
    h, w = img.shape[:2]
    cls, x, y, bw, bh, kps = labels
    M = _rand_homography(w, h, rng)
    warped = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    flip = rng.random() < 0.5
    if flip:
        warped = cv2.flip(warped, 1)
    warped = _photometric(warped, rng)
    kps = np.asarray(kps, dtype=np.float64).reshape(-1, 3).copy()
    if flip:
        kps = kps[PITCH_FLIP_IDX].copy()
        kps[:, 0] = 1.0 - kps[:, 0]
    px = kps[:, 0] * w
    py = kps[:, 1] * h
    pts = np.float32(np.column_stack([px, py])).reshape(-1, 1, 2)
    tpts = cv2.perspectiveTransform(pts, M).reshape(-1, 2)
    if flip:
        tpts[:, 0] = (w - 1) - tpts[:, 0]
    nx = tpts[:, 0] / w
    ny = tpts[:, 1] / h
    inside = (kps[:, 2] > 0) & (nx > -0.02) & (nx < 1.02) & (ny > -0.02) & (ny < 1.02)
    nx = np.clip(nx, 0.0, 1.0)
    ny = np.clip(ny, 0.0, 1.0)
    new_v = np.where(inside, 2.0, 0.0)
    if inside.sum() < 4:
        return None, None
    vx, vy = nx[inside], ny[inside]
    bx1, bx2 = float(vx.min()), float(vx.max())
    by1, by2 = float(vy.min()), float(vy.max())
    pad = 0.015
    bx1, by1 = max(0.0, bx1 - pad), max(0.0, by1 - pad)
    bx2, by2 = min(1.0, bx2 + pad), min(1.0, by2 + pad)
    nbw, nbh = bx2 - bx1, by2 - by1
    if nbw < 0.02 or nbh < 0.02:
        return None, None
    new_kps = np.column_stack([nx, ny, new_v]).reshape(-1)
    return warped, (cls, (bx1 + bx2) / 2, (by1 + by2) / 2, nbw, nbh, new_kps)


def _read_player_labels(path: Path):
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            out.append((int(float(parts[0])), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return out


def _write_player_labels(path: Path, labels):
    path.write_text("\n".join(
        f"{int(c)} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}" for c, x, y, bw, bh in labels
    ) + "\n")


def _read_pitch_labels(path: Path):
    if not path.exists():
        return None
    line = path.read_text().split()
    if len(line) < 5 + 32 * 3:
        return None
    cls = int(float(line[0]))
    x, y, bw, bh = map(float, line[1:5])
    kps = np.array([float(v) for v in line[5:5 + 32 * 3]], dtype=np.float64)
    return cls, x, y, bw, bh, kps


def _write_pitch_labels(path: Path, labels):
    cls, x, y, bw, bh, kps = labels
    vals = [f"{cls}", f"{x:.6f}", f"{y:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
    for i in range(0, len(kps), 3):
        vals.extend([f"{kps[i]:.6f}", f"{kps[i+1]:.6f}", f"{int(round(kps[i+2]))}"])
    path.write_text(" ".join(vals) + "\n")


def prepare_dataset(task: str, copies: int, seed: int = 0, raw_root: Path | None = None) -> Path:
    rng = random.Random(seed)
    root = raw_root or RAW_ROOT
    raw = root / ("football-player-detection" if task == "player" else "football-pitch-detection") / "data"
    out = PREPARED_ROOT / task / "data"
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val"):
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)

    raw_split_map = {"train": "train", "val": "valid"}
    for split in ("train", "val"):
        src_split = raw_split_map[split]
        img_dir = raw / src_split / "images"
        lbl_dir = raw / src_split / "labels"
        images = sorted([p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        # For very large datasets keep a deterministic subset so CPU training stays practical.
        if task == "player" and split == "train" and len(images) > 320:
            images = images[:320]
        n_copies = copies if split == "train" else 0
        for img_path in images:
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            dst_img = out / split / "images" / img_path.name
            dst_lbl = out / split / "labels" / lbl_path.name
            shutil.copy(img_path, dst_img)
            if lbl_path.exists():
                shutil.copy(lbl_path, dst_lbl)
            if n_copies <= 0:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            for k in range(n_copies):
                if task == "player":
                    labels = _read_player_labels(lbl_path)
                    aug, new_labels = _augment_player(img, labels, rng)
                    if len(new_labels) < 2:
                        continue
                    stem = f"{img_path.stem}_agg{k}"
                    cv2.imwrite(str(out / split / "images" / f"{stem}.jpg"), aug, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    _write_player_labels(out / split / "labels" / f"{stem}.txt", new_labels)
                else:
                    labels = _read_pitch_labels(lbl_path)
                    if labels is None:
                        continue
                    aug, new_labels = _augment_pitch(img, labels, rng)
                    if new_labels is None:
                        continue
                    stem = f"{img_path.stem}_agg{k}"
                    cv2.imwrite(str(out / split / "images" / f"{stem}.jpg"), aug, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    _write_pitch_labels(out / split / "labels" / f"{stem}.txt", new_labels)
        n_train = len(list((out / split / "images").glob("*")))
        print(f"[{task}] {split}: {n_train} images", flush=True)

    if task == "player":
        yaml_text = (
            f"path: {str(out).replace(chr(92), '/')}\n"
            "train: train/images\nval: val/images\n"
            "names:\n"
            + "\n".join(f"  {i}: {name}" for i, name in PLAYER_NAMES.items()) + "\n"
        )
    else:
        flip = json.dumps(PITCH_FLIP_IDX)
        yaml_text = (
            f"path: {str(out).replace(chr(92), '/')}\n"
            "train: train/images\nval: val/images\n"
            "kpt_shape: [32, 3]\n"
            f"flip_idx: {flip}\n"
            "names:\n  0: football_pitch\n"
        )
    (out / "data.yaml").write_text(yaml_text)
    return out / "data.yaml"


def train(task: str, data_yaml: Path, model: str, epochs: int, imgsz: int, batch: int, workers: int = 2, freeze: int | None = None):
    from ultralytics import YOLO

    if task == "player":
        base = Path(model) if Path(model).exists() else model
        net = YOLO(str(base))
        train_kwargs = dict(
            data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, device="cpu",
            workers=workers, project=str(PREPARED_ROOT / task / "runs"), name="train",
            exist_ok=True, seed=0, cos_lr=True, patience=max(epochs, 10), plots=False,
            # On-the-fly aggressive augmentations on top of the pre-generated hard copies.
            degrees=4.0, translate=0.08, scale=0.35, shear=2.0, perspective=0.0008,
            hsv_h=0.02, hsv_s=0.6, hsv_v=0.4, mosaic=0.8, mixup=0.1,
            fliplr=0.5, erasing=0.35, copy_paste=0.1, close_mosaic=max(1, epochs - 2),
        )
        name = "yolo-football-player-detection-agg.pt"
    else:
        base = Path(model) if Path(model).exists() else model
        net = YOLO(str(base))
        train_kwargs = dict(
            data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, device="cpu",
            workers=workers, project=str(PREPARED_ROOT / task / "runs"), name="train",
            exist_ok=True, seed=0, cos_lr=True, patience=max(epochs, 10), plots=False,
            degrees=3.0, translate=0.06, scale=0.25, shear=0.0, perspective=0.0004,
            hsv_h=0.02, hsv_s=0.5, hsv_v=0.35, mosaic=0.5, mixup=0.05,
            fliplr=0.0, erasing=0.25, close_mosaic=max(1, epochs - 2),
        )
        name = "yolo-football-pitch-detection-agg.pt"
    if freeze:
        train_kwargs["freeze"] = freeze
    t0 = time.time()
    net.train(**train_kwargs)
    elapsed = time.time() - t0
    best = PREPARED_ROOT / task / "runs" / "train" / "weights" / "best.pt"
    MODELS_DIR.mkdir(exist_ok=True)
    dst = MODELS_DIR / name
    if best.exists():
        shutil.copy(best, dst)
    report = {
        "task": task, "epochs": epochs, "imgsz": imgsz, "batch": batch,
        "train_seconds": round(elapsed, 1), "weights": str(dst),
        "data_yaml": str(data_yaml),
    }
    (PREPARED_ROOT / task / "train_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["player", "pitch"], required=True)
    ap.add_argument("--raw-dir", default=str(RAW_ROOT))
    ap.add_argument("--copies", type=int, default=1, help="aggressive copies per train image")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", default=None)
    ap.add_argument("--freeze", type=int, default=None)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()

    data_yaml = prepare_dataset(args.task, args.copies, raw_root=Path(args.raw_dir))
    if args.prepare_only:
        print(data_yaml)
        return
    default_model = "yolo11n.pt" if args.task == "player" else "yolo11n-pose.pt"
    train(args.task, data_yaml, args.model or default_model, args.epochs, args.imgsz, args.batch, args.workers, args.freeze)


if __name__ == "__main__":
    main()
