from __future__ import annotations

import cv2
import numpy as np

from video_enhancer.config.settings import DetectionSettings
from video_enhancer.detection.detr_detector import DetrModelService


class ResNetFeatureExtractor:
    """Uses the loaded DETR ResNet backbone as the target-image encoder."""

    def __init__(
        self,
        model_service: DetrModelService,
        settings: DetectionSettings,
    ) -> None:
        self._model_service = model_service
        self._settings = settings

    def validate_crop(self, crop_bgr: np.ndarray) -> float:
        if crop_bgr is None or crop_bgr.ndim != 3 or crop_bgr.shape[2] != 3:
            raise ValueError("Reference crop must be a BGR color image")
        height, width = crop_bgr.shape[:2]
        minimum = self._settings.reference_min_crop_pixels
        if height < minimum or width < minimum:
            raise ValueError(
                f"Reference crop must be at least {minimum}x{minimum} pixels"
            )
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        mean = float(gray.mean())
        if mean < 8.0 or mean > 247.0:
            raise ValueError("Reference crop is too dark or too bright")
        sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        if sharpness < self._settings.reference_min_sharpness:
            raise ValueError(
                "Reference crop is too blurred; hold the object steady and retry"
            )
        return min(1.0, sharpness / 250.0)

    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        return self.extract_many([image_bgr])[0]

    def extract_many(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        return self._model_service.embed(images_bgr)
