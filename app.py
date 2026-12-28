"""OffsideIQ entry point.

Usage:
    python app.py                 # http://127.0.0.1:8000
    python app.py --port 9000
    python app.py --host 0.0.0.0  # expose on your local network (not recommended on public Wi-Fi)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import webbrowser
from threading import Timer

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="OffsideIQ — AI offside review from a single photo")
    parser.add_argument("--host", default=os.environ.get("OFFSIDE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("OFFSIDE_PORT", "8000")))
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically")
    parser.add_argument("--warmup", action="store_true", help="Load vision models before serving the first request")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s")
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("YOLO_VERBOSE", "False")

    if args.warmup:
        from backend.main import service

        service.warmup()

    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"
    print("\n  OffsideIQ is starting\n  ---------------------")
    print(f"  Open in your browser:  {url}\n")
    if not args.no_browser:
        Timer(1.4, lambda: webbrowser.open(url)).start()

    try:
        uvicorn.run("backend.main:app", host=args.host, port=args.port, log_level="info", access_log=False)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
