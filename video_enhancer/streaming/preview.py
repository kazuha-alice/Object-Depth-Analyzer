import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import math
import time

import cv2
import numpy as np

from video_enhancer.config.settings import PreviewSettings
from video_enhancer.core.pipeline import EnhancementPipeline
from video_enhancer.depth.models import DepthPacket
from video_enhancer.depth.visualizer import center_depth_meters


class PreviewWindow:
    VALID_MODES = {
        "rgb",
        "depth",
        "side_by_side",
        "overlay",
    }

    def __init__(self, settings: PreviewSettings) -> None:
        self._settings = settings
        self._mode = (
            settings.mode
            if settings.mode in self.VALID_MODES
            else "side_by_side"
        )

    @staticmethod
    def _resize_like(
        image: np.ndarray,
        reference: np.ndarray,
    ) -> np.ndarray:
        if image.shape[:2] == reference.shape[:2]:
            return image
        return cv2.resize(
            image,
            (reference.shape[1], reference.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    @staticmethod
    def _placeholder_depth(
        rgb: np.ndarray,
        status: str,
    ) -> np.ndarray:
        placeholder = np.zeros_like(rgb)
        text = f"Depth: {status}"
        cv2.putText(
            placeholder,
            text,
            (40, max(60, rgb.shape[0] // 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return placeholder

    @staticmethod
    def _annotate_depth(
        depth_image: np.ndarray,
        packet: DepthPacket,
    ) -> None:
        height, width = depth_image.shape[:2]
        center_x = width // 2
        center_y = height // 2

        distance = center_depth_meters(
            packet.depth_meters,
        )

        cv2.drawMarker(
            depth_image,
            (center_x, center_y),
            (255, 255, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=24,
            thickness=2,
        )

        label = (
            f"Center: {distance:.2f} m"
            if math.isfinite(distance)
            else "Center: unavailable"
        )
        cv2.putText(
            depth_image,
            label,
            (center_x + 18, center_y - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            depth_image,
            label,
            (center_x + 18, center_y - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    def _compose(
        self,
        rgb: np.ndarray,
        depth_packet: DepthPacket | None,
        pipeline: EnhancementPipeline,
    ) -> np.ndarray:
        if depth_packet is None:
            depth = self._placeholder_depth(
                rgb,
                str(pipeline.depth_status),
            )
        else:
            depth = self._resize_like(
                depth_packet.visualization_bgr.copy(),
                rgb,
            )
            self._annotate_depth(depth, depth_packet)

        if self._mode == "rgb":
            return rgb

        if self._mode == "depth":
            return depth

        if self._mode == "overlay":
            return cv2.addWeighted(
                rgb,
                0.68,
                depth,
                0.32,
                0.0,
            )

        return np.concatenate((rgb, depth), axis=1)

    def _fit_max_width(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[1] <= self._settings.max_width:
            return frame

        scale = self._settings.max_width / frame.shape[1]
        target = (
            self._settings.max_width,
            max(1, int(frame.shape[0] * scale)),
        )
        return cv2.resize(
            frame,
            target,
            interpolation=cv2.INTER_AREA,
        )

    @staticmethod
    def _draw_overlay(
        frame: np.ndarray,
        pipeline: EnhancementPipeline,
        depth_packet: DepthPacket | None,
        mode: str,
    ) -> None:
        rgb_metrics = pipeline.metrics.snapshot()
        depth_metrics = pipeline.depth_metrics.snapshot()

        depth_age_ms = 0.0
        if depth_packet is not None:
            depth_age_ms = (
                time.perf_counter_ns()
                - depth_packet.published_at_ns
            ) / 1_000_000.0

        lines = (
            f"View: {mode}",
            f"RGB: {rgb_metrics.fps:5.1f} FPS | "
            f"{rgb_metrics.processing_ms:5.1f} ms",
            f"Depth: {pipeline.depth_status} | "
            f"{depth_metrics.fps:4.1f} FPS | "
            f"{depth_metrics.inference_ms:6.1f} ms",
            f"Depth age: {depth_age_ms:6.1f} ms",
            "1 RGB | 2 Depth | 3 Split | 4 Overlay | Q/Esc quit",
        )

        x = 18
        y = 30
        for line in lines:
            cv2.putText(
                frame,
                line,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                line,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            y += 26

    def run(self, pipeline: EnhancementPipeline) -> None:
        cv2.namedWindow(
            self._settings.window_name,
            cv2.WINDOW_NORMAL,
        )
        last_rgb_sequence = -1

        try:
            while True:
                rgb_packet = pipeline.enhanced_frames.wait_for_next(
                    last_rgb_sequence,
                    timeout=1.0,
                )

                if rgb_packet is None:
                    if pipeline.last_error is not None:
                        raise RuntimeError(
                            "RGB enhancement worker failed"
                        ) from pipeline.last_error
                    continue

                last_rgb_sequence = rgb_packet.sequence
                rgb = rgb_packet.frame.copy()
                depth_packet = pipeline.depth_frames.latest()

                display = self._compose(
                    rgb,
                    depth_packet,
                    pipeline,
                )
                display = self._fit_max_width(display)

                if self._settings.show_overlay:
                    self._draw_overlay(
                        display,
                        pipeline,
                        depth_packet,
                        self._mode,
                    )

                cv2.imshow(
                    self._settings.window_name,
                    display,
                )
                key = cv2.waitKey(
                    self._settings.wait_key_ms
                ) & 0xFF

                if key in (27, ord("q"), ord("Q")):
                    break
                if key == ord("1"):
                    self._mode = "rgb"
                elif key == ord("2"):
                    self._mode = "depth"
                elif key == ord("3"):
                    self._mode = "side_by_side"
                elif key == ord("4"):
                    self._mode = "overlay"

        finally:
            cv2.destroyAllWindows()
