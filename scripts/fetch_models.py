"""Download all model weights required by OffsideIQ.

Usage:
    python scripts/fetch_models.py            # download what is missing
    python scripts/fetch_models.py --force    # re-download everything

About 720 MB total. Demo scenarios in data/demos/ are already pre-computed; after
downloading you can regenerate their cache with `python scripts/prepare_demos.py`.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

FILES: list[tuple[Path, str]] = [
    (
        MODELS / "yolo-football-player-detection.pt",
        "https://huggingface.co/martinjolif/yolo-football-player-detection/resolve/main/yolo-football-player-detection.pt",
    ),
    (
        MODELS / "yolo-football-ball-detection.pt",
        "https://huggingface.co/martinjolif/yolo-football-ball-detection/resolve/main/yolo-football-ball-detection.pt",
    ),
    (
        MODELS / "yolo-football-pitch-detection.pt",
        "https://huggingface.co/martinjolif/yolo-football-pitch-detection/resolve/main/yolo-football-pitch-detection.pt",
    ),
    (
        MODELS / "yolo11m-coco.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt",
    ),
    (
        MODELS / "pnlcalib" / "SV_kp",
        "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp",
    ),
    (
        MODELS / "pnlcalib" / "SV_lines",
        "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines",
    ),
]


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "OffsideIQ/1.0 model fetcher"})
    print(f"  ↓ {dest.relative_to(ROOT)}")
    start = time.time()
    last = 0.0
    with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            now = time.time()
            if now - last > 1.0:
                last = now
                if total:
                    pct = done / total * 100
                    print(f"     {done / 1e6:6.1f} / {total / 1e6:.1f} MB  ({pct:4.0f}%)", end="\r", flush=True)
                else:
                    print(f"     {done / 1e6:6.1f} MB", end="\r", flush=True)
    part.replace(dest)
    elapsed = time.time() - start
    print(f"     done in {elapsed:.1f}s" + " " * 20)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download files that already exist")
    args = parser.parse_args()
    print(f"Models directory: {MODELS}\n")
    ok = True
    for dest, url in FILES:
        if dest.exists() and dest.stat().st_size > 100_000 and not args.force:
            print(f"  ✓ {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        try:
            download(url, dest)
        except (urllib.error.URLError, OSError) as exc:
            ok = False
            print(f"\n  ✗ Failed to download {url}\n    {exc}")
    if not ok:
        print("\nSome downloads failed. Check your internet connection and run the script again.")
        return 1
    print("\nAll model weights are ready. Start the app with:  python app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
