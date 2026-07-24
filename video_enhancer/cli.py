import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import argparse
import logging
import threading
import time
import webbrowser
from dataclasses import replace

import uvicorn

from video_enhancer.config.settings import AppSettings
from video_enhancer.core.logging_config import configure_logging
from video_enhancer.web.server import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AXION Vision Deck test build")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--no-detection", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    settings = AppSettings.from_environment()
    camera = settings.camera if args.camera is None else replace(settings.camera, index=args.camera)
    depth = replace(settings.depth, enabled=False) if args.no_depth else settings.depth
    detection = replace(settings.detection, enabled=False) if args.no_detection else settings.detection
    web = replace(
        settings.web,
        host=args.host or settings.web.host,
        port=args.port or settings.web.port,
        open_browser=False if args.no_browser else settings.web.open_browser,
    )
    settings = replace(settings, camera=camera, depth=depth, detection=detection, web=web)
    configure_logging(settings.runtime.log_level)

    logging.getLogger(__name__).info(
        "AXION Vision Deck: http://%s:%s | depth=%s | DETR target matching=%s",
        settings.web.host,
        settings.web.port,
        settings.depth.enabled,
        settings.detection.enabled,
    )

    if settings.web.open_browser:
        url_host = "127.0.0.1" if settings.web.host in {"0.0.0.0", "::"} else settings.web.host
        url = f"http://{url_host}:{settings.web.port}"

        def open_browser() -> None:
            time.sleep(1.25)
            webbrowser.open(url)

        threading.Thread(target=open_browser, name="open-browser", daemon=True).start()

    uvicorn.run(
        create_app(settings),
        host=settings.web.host,
        port=settings.web.port,
        log_level=settings.runtime.log_level.lower(),
        access_log=False,
    )
    return 0
