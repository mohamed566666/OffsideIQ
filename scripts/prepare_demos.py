"""Pre-compute demo scenarios so they load instantly in the app.

Usage:  python scripts/prepare_demos.py
Reads data/demos.json, copies source frames to data/demos/, runs the full
pipeline once per demo and stores the cached session + summary + thumbnail.
"""

from __future__ import annotations

import copy
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.engine.analyze import AnalyzeOptions, analyze_session, prepare_session  # noqa: E402
from backend.engine.detect import DetectorHub  # noqa: E402


def main() -> None:
    manifest = json.loads((ROOT / "data" / "demos.json").read_text(encoding="utf-8"))
    demo_dir = ROOT / "data" / "demos"
    cache_dir = ROOT / "data" / "demo_cache"
    thumb_dir = ROOT / "static" / "demo_thumbs"
    for d in (demo_dir, cache_dir, thumb_dir):
        d.mkdir(parents=True, exist_ok=True)
    hub = DetectorHub.instance()
    for item in manifest:
        slug = item["slug"]
        src = ROOT / item.get("file", f"data/demos/{slug}.jpg")
        dst = demo_dir / f"{slug}.jpg"
        if src.resolve() != dst.resolve():
            frame = cv2.imread(str(src))
            if frame is None:
                print("MISSING source", src)
                continue
            cv2.imwrite(str(dst), frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
        frame = cv2.imread(str(dst))
        if frame is None:
            print("MISSING demo image", dst)
            continue
        t0 = time.time()
        session = prepare_session(slug, str(dst), frame, hub, demo_slug=slug, title=item["title"])
        payload = analyze_session(session, frame, AnalyzeOptions())
        # Keep cached pickles portable: load_demo() resolves the real image path for each installation.
        session.image_path = f"data/demos/{slug}.jpg"
        with open(cache_dir / f"{slug}.pkl", "wb") as fh:
            pickle.dump(session, fh)
        law = payload["law"]
        summary = {
            "slug": slug,
            "title": item["title"],
            "verdict": law["verdict"],
            "margin_cm": law["margin_cm"],
            "tolerance_cm": law["tolerance_cm"],
            "confidence": law["confidence"],
            "p_beyond": law["p_beyond"],
            "leaning": law["leaning"],
            "leaning_probability": law["leaning_probability"],
            "attack_dir": law["attack_dir"],
            "calibration": {
                "source": payload["calibration"]["source"],
                "status": payload["calibration"]["status"],
                "line_score": payload["calibration"]["line_score"],
            },
        }
        (cache_dir / f"{slug}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        im = Image.open(dst).convert("RGB")
        im.thumbnail((900, 600))
        im.save(thumb_dir / f"{slug}.jpg", quality=86)
        print(
            f"{slug:14s} {law['verdict']:10s} margin={law['margin_cm']}cm tol={law['tolerance_cm']}cm "
            f"att={law['attacker_id']} def={law['defender_id']} dir={law['attack_dir']} "
            f"cal={payload['calibration']['source']} ({time.time()-t0:.0f}s)"
        )


if __name__ == "__main__":
    main()
