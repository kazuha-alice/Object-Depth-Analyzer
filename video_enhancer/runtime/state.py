import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import threading
from dataclasses import asdict, dataclass, replace
from typing import Any

from video_enhancer.config.settings import AppSettings


@dataclass(frozen=True, slots=True)
class RuntimeSnapshot:
    revision: int

    rgb_denoise_strength: float
    rgb_sharpen_amount: float
    rgb_contrast: float
    rgb_gamma: float
    rgb_saturation: float
    rgb_vibrance: float
    rgb_white_balance: bool

    depth_target_fps: float
    depth_temporal_alpha: float
    depth_visual_min_meters: float
    depth_visual_max_meters: float
    depth_palette: str

    detection_enabled: bool
    detection_target_fps: float
    detection_confidence: float
    detection_iou: float
    detection_class_filter: str
    detection_roi_only: bool
    detection_select_mode: str
    detection_show_2d_box: bool
    detection_show_3d_box: bool
    detection_show_labels: bool
    detection_max_detections: int

    overlay_depth_alpha: float

    roi_points: tuple[tuple[float, float], ...]


class RuntimeControlStore:
    """Thread-safe live controls shared by GPU workers and the web API."""

    _FLOAT_LIMITS: dict[str, tuple[float, float]] = {
        "rgb_denoise_strength": (0.0, 1.0),
        "rgb_sharpen_amount": (0.0, 2.0),
        "rgb_contrast": (0.50, 2.0),
        "rgb_gamma": (0.40, 2.0),
        "rgb_saturation": (0.0, 2.5),
        "rgb_vibrance": (0.0, 1.5),
        "depth_target_fps": (0.2, 60.0),
        "depth_temporal_alpha": (0.0, 1.0),
        "depth_visual_min_meters": (0.01, 100.0),
        "depth_visual_max_meters": (0.05, 200.0),
        "detection_target_fps": (0.2, 60.0),
        "detection_confidence": (0.01, 0.99),
        "detection_iou": (0.01, 0.99),
        "overlay_depth_alpha": (0.0, 1.0),
    }

    _BOOL_FIELDS = {
        "rgb_white_balance",
        "detection_enabled",
        "detection_roi_only",
        "detection_show_2d_box",
        "detection_show_3d_box",
        "detection_show_labels",
    }

    _PALETTES = {"turbo", "inferno", "jet", "viridis", "magma"}
    _SELECT_MODES = {"best", "all"}

    def __init__(self, settings: AppSettings) -> None:
        self._lock = threading.RLock()
        self._snapshot = RuntimeSnapshot(
            revision=0,
            rgb_denoise_strength=settings.enhancement.denoise_strength,
            rgb_sharpen_amount=settings.enhancement.sharpen_amount,
            rgb_contrast=settings.enhancement.contrast,
            rgb_gamma=settings.enhancement.gamma,
            rgb_saturation=settings.enhancement.saturation,
            rgb_vibrance=settings.enhancement.vibrance,
            rgb_white_balance=settings.enhancement.white_balance,
            depth_target_fps=settings.depth.target_fps,
            depth_temporal_alpha=settings.depth.temporal_alpha,
            depth_visual_min_meters=settings.depth.visual_min_meters,
            depth_visual_max_meters=settings.depth.visual_max_meters,
            depth_palette=settings.depth.palette,
            detection_enabled=settings.detection.enabled,
            detection_target_fps=settings.detection.target_fps,
            detection_confidence=settings.detection.confidence,
            detection_iou=settings.detection.iou,
            detection_class_filter=settings.detection.class_filter,
            detection_roi_only=settings.detection.roi_only,
            detection_select_mode=settings.detection.select_mode,
            detection_show_2d_box=settings.detection.show_2d_box,
            detection_show_3d_box=settings.detection.show_3d_box,
            detection_show_labels=settings.detection.show_labels,
            detection_max_detections=settings.detection.max_detections,
            overlay_depth_alpha=settings.web.depth_overlay_alpha,
            roi_points=(),
        )

    def snapshot(self) -> RuntimeSnapshot:
        with self._lock:
            return self._snapshot

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            data = asdict(self._snapshot)
        data["roi_points"] = [list(point) for point in data["roi_points"]]
        return data

    def update(self, updates: dict[str, Any]) -> RuntimeSnapshot:
        allowed = set(RuntimeSnapshot.__dataclass_fields__) - {"revision", "roi_points"}
        unknown = set(updates) - allowed
        if unknown:
            raise ValueError(f"Unsupported runtime setting(s): {', '.join(sorted(unknown))}")

        with self._lock:
            values: dict[str, Any] = {}
            for key, raw_value in updates.items():
                if key in self._FLOAT_LIMITS:
                    minimum, maximum = self._FLOAT_LIMITS[key]
                    values[key] = min(max(float(raw_value), minimum), maximum)
                elif key in self._BOOL_FIELDS:
                    values[key] = bool(raw_value)
                elif key == "depth_palette":
                    palette = str(raw_value).strip().lower()
                    if palette not in self._PALETTES:
                        raise ValueError(f"Unsupported depth palette: {palette}")
                    values[key] = palette
                elif key == "detection_select_mode":
                    mode = str(raw_value).strip().lower()
                    if mode not in self._SELECT_MODES:
                        raise ValueError("detection_select_mode must be 'best' or 'all'")
                    values[key] = mode
                elif key == "detection_class_filter":
                    values[key] = str(raw_value).strip()
                elif key == "detection_max_detections":
                    values[key] = min(max(int(raw_value), 1), 100)
                else:
                    values[key] = raw_value

            future = replace(
                self._snapshot,
                **values,
                revision=self._snapshot.revision + 1,
            )
            if future.depth_visual_max_meters <= future.depth_visual_min_meters + 0.01:
                raise ValueError("Depth maximum must be greater than depth minimum")
            self._snapshot = future
            return future

    def set_roi(self, points: list[list[float]] | tuple[tuple[float, float], ...]) -> RuntimeSnapshot:
        if points and not 3 <= len(points) <= 16:
            raise ValueError("ROI polygon requires between 3 and 16 points")

        normalized: list[tuple[float, float]] = []
        for point in points:
            if len(point) != 2:
                raise ValueError("Every ROI point must contain x and y")
            x = min(max(float(point[0]), 0.0), 1.0)
            y = min(max(float(point[1]), 0.0), 1.0)
            normalized.append((x, y))

        with self._lock:
            self._snapshot = replace(
                self._snapshot,
                roi_points=tuple(normalized),
                revision=self._snapshot.revision + 1,
            )
            return self._snapshot

    def clear_roi(self) -> RuntimeSnapshot:
        return self.set_roi([])
