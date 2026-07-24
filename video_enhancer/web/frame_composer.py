from __future__ import annotations

import cv2
import numpy as np

from video_enhancer.core.pipeline import EnhancementPipeline
from video_enhancer.depth.visualizer import add_depth_legend, depth_to_colormap
from video_enhancer.detection.visualizer import render_detections


class FrameComposer:
    VALID_VIEWS = {"rgb", "depth", "annotated", "overlay", "split"}

    def __init__(self, pipeline: EnhancementPipeline) -> None:
        self._pipeline = pipeline

    @staticmethod
    def _resize_like(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
        if image.shape[:2] == reference.shape[:2]:
            return image
        return cv2.resize(
            image,
            (reference.shape[1], reference.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    @staticmethod
    def _message_frame(reference: np.ndarray, message: str) -> np.ndarray:
        output = np.zeros_like(reference)
        cv2.putText(
            output,
            message,
            (36, max(60, output.shape[0] // 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.90,
            (235, 244, 255),
            2,
            cv2.LINE_AA,
        )
        return output

    def compose(self, view: str) -> np.ndarray | None:
        view = view.lower()
        if view not in self.VALID_VIEWS:
            raise ValueError(f"Unsupported view: {view}")

        rgb_packet = self._pipeline.enhanced_frames.latest()
        if rgb_packet is None:
            return None

        controls = self._pipeline.runtime.snapshot()
        rgb = rgb_packet.frame.copy()
        detection_packet = self._pipeline.detection_frames.latest()
        annotated = render_detections(rgb, detection_packet, controls)

        depth_packet = self._pipeline.depth_frames.latest()
        if depth_packet is None:
            depth = self._message_frame(rgb, f"Depth model: {self._pipeline.depth_status}")
        else:
            depth = depth_to_colormap(
                depth_packet.depth_meters,
                min_meters=controls.depth_visual_min_meters,
                max_meters=controls.depth_visual_max_meters,
                palette=controls.depth_palette,
            )
            depth = self._resize_like(depth, rgb)
            depth = add_depth_legend(
                depth,
                min_meters=controls.depth_visual_min_meters,
                max_meters=controls.depth_visual_max_meters,
                palette=controls.depth_palette,
            )

        if view == "rgb":
            return rgb
        if view == "depth":
            return depth
        if view == "annotated":
            return annotated
        if view == "overlay":
            alpha = controls.overlay_depth_alpha
            return cv2.addWeighted(annotated, 1.0 - alpha, depth, alpha, 0.0)

        depth_without_resize = self._resize_like(depth, annotated)
        return np.concatenate((annotated, depth_without_resize), axis=1)

    def encode_jpeg(self, view: str, quality: int) -> bytes | None:
        frame = self.compose(view)
        if frame is None:
            return None
        quality = min(max(int(quality), 40), 100)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return encoded.tobytes() if ok else None
