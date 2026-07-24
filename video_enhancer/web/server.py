from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from video_enhancer.config.settings import AppSettings
from video_enhancer.core.pipeline import EnhancementPipeline
from video_enhancer.web.frame_composer import FrameComposer

LOGGER = logging.getLogger(__name__)
BOUNDARY = "axionframe"


def create_app(settings: AppSettings) -> FastAPI:
    project_root = Path(__file__).resolve().parents[2]
    web_root = project_root / "web"
    pipeline = EnhancementPipeline(settings)
    composer = FrameComposer(pipeline)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        pipeline.start()
        try:
            yield
        finally:
            pipeline.stop()

    app = FastAPI(
        title="AXION Vision Deck",
        version="0.3.0-test",
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline
    app.state.composer = composer

    app.mount("/style", StaticFiles(directory=web_root / "style"), name="style")
    app.mount("/js", StaticFiles(directory=web_root), name="js")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(web_root / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "status": pipeline.telemetry()["status"]}

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return pipeline.runtime.to_dict()

    @app.patch("/api/config")
    async def patch_config(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            pipeline.runtime.update(payload)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return pipeline.runtime.to_dict()

    @app.put("/api/roi")
    async def set_roi(payload: dict[str, Any]) -> dict[str, Any]:
        points = payload.get("points", [])
        try:
            pipeline.runtime.set_roi(points)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"ok": True, "roi_points": pipeline.runtime.to_dict()["roi_points"]}

    @app.delete("/api/roi")
    async def clear_roi() -> dict[str, Any]:
        pipeline.runtime.clear_roi()
        return {"ok": True}

    @app.get("/api/classes")
    async def classes() -> dict[str, Any]:
        return {
            "ready": bool(pipeline.detection_classes),
            "classes": pipeline.detection_classes,
        }

    @app.get("/api/detections")
    async def detections() -> dict[str, Any]:
        return pipeline.telemetry()["latest_detection"]

    @app.get("/api/telemetry")
    async def telemetry() -> dict[str, Any]:
        return pipeline.telemetry()

    @app.get("/api/stream/{view}.mjpg")
    async def stream(view: str) -> StreamingResponse:
        if view not in FrameComposer.VALID_VIEWS:
            raise HTTPException(status_code=404, detail="Unknown stream view")

        async def generate():
            period = 1.0 / max(settings.web.stream_fps, 1.0)
            while True:
                jpeg = composer.encode_jpeg(view, settings.web.jpeg_quality)
                if jpeg is not None:
                    yield (
                        f"--{BOUNDARY}\r\n"
                        "Content-Type: image/jpeg\r\n"
                        f"Content-Length: {len(jpeg)}\r\n\r\n"
                    ).encode("ascii") + jpeg + b"\r\n"
                await asyncio.sleep(period)

        return StreamingResponse(
            generate(),
            media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    @app.websocket("/ws/telemetry")
    async def telemetry_socket(socket: WebSocket) -> None:
        await socket.accept()
        period = 1.0 / max(settings.web.telemetry_fps, 1.0)
        try:
            while True:
                await socket.send_json(pipeline.telemetry())
                await asyncio.sleep(period)
        except WebSocketDisconnect:
            return
        except Exception:
            LOGGER.exception("Telemetry websocket failed")
            await socket.close()

    return app
