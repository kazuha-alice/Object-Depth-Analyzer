import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import cv2
import numpy as np

from video_enhancer.config.settings import EnhancementSettings
from video_enhancer.core.models import BgrFrame
from video_enhancer.enhancement.base import FrameEnhancer
from video_enhancer.runtime.state import RuntimeControlStore


class OpenCvEnhancer(FrameEnhancer):
    def __init__(
        self,
        settings: EnhancementSettings,
        runtime: RuntimeControlStore,
    ) -> None:
        self._settings = settings
        self._runtime = runtime

    @property
    def name(self) -> str:
        return "opencv-cpu"

    @staticmethod
    def _white_balance(frame: BgrFrame) -> BgrFrame:
        values = frame.astype(np.float32)
        means = values.mean(axis=(0, 1), keepdims=True)
        scale = means.mean() / np.maximum(means, 1.0)
        return np.clip(values * scale, 0, 255).astype(np.uint8)

    @staticmethod
    def _gamma(frame: BgrFrame, gamma: float) -> BgrFrame:
        values = np.arange(256, dtype=np.float32) / 255.0
        lut = np.clip(np.power(values, max(gamma, 0.01)) * 255.0, 0, 255).astype(np.uint8)
        return cv2.LUT(frame, lut) # pyright: ignore[reportReturnType]

    @staticmethod
    def _color_tune(frame: BgrFrame, saturation: float, vibrance: float) -> BgrFrame:
        values = frame.astype(np.float32) / 255.0
        luma = (
            0.114 * values[..., 0:1]
            + 0.587 * values[..., 1:2]
            + 0.299 * values[..., 2:3]
        )
        maximum = values.max(axis=2, keepdims=True)
        minimum = values.min(axis=2, keepdims=True)
        current = (maximum - minimum) / np.maximum(maximum, 1e-4)
        output = luma + saturation * (1.0 + vibrance * (1.0 - current)) * (values - luma)
        return (np.clip(output, 0.0, 1.0) * 255.0).astype(np.uint8)

    def process(self, frame: BgrFrame) -> BgrFrame:
        controls = self._runtime.snapshot()
        output = frame
        if controls.rgb_white_balance:
            output = self._white_balance(output)
        output = self._gamma(output, controls.rgb_gamma)
        if controls.rgb_denoise_strength > 0.0:
            sigma = 0.4 + controls.rgb_denoise_strength * 1.5
            output = cv2.GaussianBlur(output, (0, 0), sigmaX=sigma, sigmaY=sigma)
        output = cv2.convertScaleAbs(output, alpha=controls.rgb_contrast, beta=0)
        output = self._color_tune(output, controls.rgb_saturation, controls.rgb_vibrance) # pyright: ignore[reportArgumentType]
        if controls.rgb_sharpen_amount > 0.0:
            blur = cv2.GaussianBlur(output, (0, 0), sigmaX=1.0, sigmaY=1.0)
            output = cv2.addWeighted(
                output,
                1.0 + controls.rgb_sharpen_amount,
                blur,
                -controls.rgb_sharpen_amount,
                0,
            )
        target = (self._settings.output_width, self._settings.output_height)
        if (output.shape[1], output.shape[0]) != target:
            output = cv2.resize(output, target, interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(output) # pyright: ignore[reportReturnType]
