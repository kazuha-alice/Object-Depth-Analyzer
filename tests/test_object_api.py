from pathlib import Path
import shutil

from video_enhancer.config.settings import (
    AppSettings,
    DepthSettings,
    DetectionSettings,
    EnhancementSettings,
)
from video_enhancer.web.server import create_app


def test_object_registration_and_detection_routes_are_exposed() -> None:
    root = Path("tests/reference_store_sandbox/api_routes")
    shutil.rmtree(root, ignore_errors=True)
    settings = AppSettings(
        enhancement=EnhancementSettings(backend="opencv"),
        depth=DepthSettings(enabled=False),
        detection=DetectionSettings(
            enabled=False,
            reference_store_directory=str(root),
        ),
    )
    app = create_app(settings)
    try:
        exposed = {
            (method, route.path)
            for route in app.routes
            for method in getattr(route, "methods", set())
        }
        expected = {
            ("POST", "/api/object/register-crop"),
            ("POST", "/api/object/register-view"),
            ("POST", "/api/object/complete-registration"),
            ("GET", "/api/object/references"),
            ("DELETE", "/api/object/references/{object_id}"),
            ("POST", "/api/object/detection/start"),
            ("POST", "/api/object/detection/stop"),
            ("GET", "/api/object/detection/status"),
        }
        assert expected <= exposed
    finally:
        app.state.pipeline.stop()
        shutil.rmtree(root, ignore_errors=True)
