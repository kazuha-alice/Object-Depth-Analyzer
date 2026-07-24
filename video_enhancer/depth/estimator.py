import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import logging

import cv2
import numpy as np
import torch
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
)

from video_enhancer.config.settings import DepthSettings
from video_enhancer.core.models import BgrFrame
from video_enhancer.depth.models import DepthMap

LOGGER = logging.getLogger(__name__)


class ZoeDepthEstimator:
    """
    GPU ZoeDepth estimator.

    Responsibilities:
    - Convert BGR camera frames to RGB.
    - Resize and normalize frames using the Hugging Face processor.
    - Run ZoeDepth on a dedicated CUDA stream.
    - Apply metric calibration.
    - Repair invalid and extreme isolated depth values.
    - Return a float32 metric-depth map.
    """

    def __init__(self, settings: DepthSettings) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. ZoeDepth requires an NVIDIA GPU."
            )

        self._settings = settings
        self._device = torch.device("cuda:0")
        self._autocast_enabled = settings.use_fp16

        # Keep ZoeDepth CUDA work separate from the RGB-enhancement stream.
        self._stream = torch.cuda.Stream(device=self._device)

        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

        LOGGER.info(
            "Loading ZoeDepth processor: %s",
            settings.model_id,
        )

        self._processor = AutoImageProcessor.from_pretrained(
            settings.model_id,
        )

        LOGGER.info(
            "Loading ZoeDepth model: %s",
            settings.model_id,
        )

        self._model = (
            AutoModelForDepthEstimation.from_pretrained(
                settings.model_id,
                low_cpu_mem_usage=True,
            )
            .eval()
            .to(self._device)
        )

        # Improves performance for convolution-heavy model components.
        self._model.to(memory_format=torch.channels_last)

        self._warm_up()

        LOGGER.info(
            "ZoeDepth ready: device=%s input=%sx%s fp16=%s flip=%s",
            torch.cuda.get_device_name(self._device),
            settings.input_width,
            settings.input_height,
            settings.use_fp16,
            settings.use_flip,
        )

    @property
    def name(self) -> str:
        precision = (
            "mixed-fp16"
            if self._autocast_enabled
            else "fp32"
        )

        return (
            f"{self._settings.model_id}:"
            f"{self._settings.input_width}x"
            f"{self._settings.input_height}:"
            f"{precision}"
        )

    def _prepare_inputs(
        self,
        frame_rgb: np.ndarray,
    ) -> torch.Tensor:
        """
        Resize, normalize and convert the RGB frame to a CUDA tensor.
        """
        inputs = self._processor(
            images=frame_rgb,
            return_tensors="pt",
            size={
                "height": self._settings.input_height,
                "width": self._settings.input_width,
            },
            keep_aspect_ratio=True,
            ensure_multiple_of=32,
        )

        pixel_values = inputs["pixel_values"].to(
            device=self._device,
            non_blocking=True,
        )

        return pixel_values.contiguous(
            memory_format=torch.channels_last,
        )

    def _warm_up(self) -> None:
        """
        Run one dummy frame to initialize CUDA kernels and model buffers.
        """
        dummy_frame = np.zeros(
            (
                self._settings.input_height,
                self._settings.input_width,
                3,
            ),
            dtype=np.uint8,
        )

        _ = self.predict(dummy_frame)

    def _repair_depth_map(
        self,
        depth: np.ndarray,
    ) -> np.ndarray:
        """
        Repair invalid pixels and severe isolated depth spikes.

        This does not aggressively smooth the complete depth map. It changes
        only invalid pixels and extreme values that strongly disagree with
        their local neighborhood.
        """
        repaired = depth.astype(
            np.float32,
            copy=True,
        )

        invalid_mask = (
            ~np.isfinite(repaired)
            | (repaired <= 0.01)
        )

        valid_values = repaired[~invalid_mask]

        if valid_values.size == 0:
            LOGGER.warning(
                "ZoeDepth returned no valid depth pixels. "
                "Filling the frame with visual_max_meters."
            )

            return np.full(
                repaired.shape,
                self._settings.visual_max_meters,
                dtype=np.float32,
            )

        # Fill invalid values temporarily so medianBlur can operate.
        global_median = float(
            np.median(valid_values)
        )

        temporary = repaired.copy()
        temporary[invalid_mask] = global_median

        local_median = cv2.medianBlur(
            temporary,
            5,
        )

        # Replace only NaN, Inf and non-positive values.
        repaired[invalid_mask] = local_median[
            invalid_mask
        ]

        # Recalculate local median after repairing invalid values.
        local_median = cv2.medianBlur(
            repaired,
            5,
        )

        absolute_difference = np.abs(
            repaired - local_median
        )

        local_safe = np.maximum(
            local_median,
            0.01,
        )

        ratio = repaired / local_safe

        # Replace only strong isolated metric spikes.
        #
        # A value must differ by more than 2 metres and be either:
        # - over 2.5 times its local neighborhood, or
        # - below 25% of its local neighborhood.
        spike_mask = (
            (absolute_difference > 2.0)
            & (
                (ratio > 2.5)
                | (ratio < 0.25)
            )
        )

        repaired[spike_mask] = local_median[
            spike_mask
        ]

        # Final fallback to guarantee a finite output map.
        repaired = np.nan_to_num(
            repaired,
            nan=global_median,
            posinf=self._settings.visual_max_meters,
            neginf=self._settings.visual_min_meters,
        )

        repaired = np.maximum(
            repaired,
            0.01,
        )

        return np.ascontiguousarray(
            repaired,
            dtype=np.float32,
        )

    def _log_depth_statistics(
        self,
        depth: np.ndarray,
        *,
        invalid_before_repair: int,
        non_positive_before_repair: int,
    ) -> None:
        """
        Emit depth statistics only when DEBUG logging is enabled.

        Percentile calculation is skipped during normal INFO logging.
        """
        if not LOGGER.isEnabledFor(logging.DEBUG):
            return

        valid_depth = depth[
            np.isfinite(depth)
            & (depth > 0.0)
        ]

        if valid_depth.size == 0:
            LOGGER.debug(
                "Depth statistics unavailable: no valid depth values."
            )
            return

        LOGGER.debug(
            (
                "Depth statistics: "
                "min=%.3f m "
                "median=%.3f m "
                "p95=%.3f m "
                "p99=%.3f m "
                "max=%.3f m "
                "invalid_before_repair=%d "
                "non_positive_before_repair=%d"
            ),
            float(np.min(valid_depth)),
            float(np.median(valid_depth)),
            float(np.percentile(valid_depth, 95.0)),
            float(np.percentile(valid_depth, 99.0)),
            float(np.max(valid_depth)),
            invalid_before_repair,
            non_positive_before_repair,
        )

    def predict(
        self,
        frame_bgr: BgrFrame,
    ) -> DepthMap:
        """
        Estimate metric depth from one BGR camera frame.
        """
        if frame_bgr is None:
            raise ValueError(
                "ZoeDepth received a None frame."
            )

        if (
            frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
        ):
            raise ValueError(
                "Expected BGR frame shaped [height, width, 3], "
                f"received {frame_bgr.shape!r}."
            )

        source_height, source_width = frame_bgr.shape[:2]

        frame_rgb = cv2.cvtColor(
            frame_bgr,
            cv2.COLOR_BGR2RGB,
        )

        with torch.cuda.stream(self._stream):
            pixel_values = self._prepare_inputs(
                frame_rgb,
            )

            with (
                torch.inference_mode(),
                torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=self._autocast_enabled,
                ),
            ):
                outputs = self._model(
                    pixel_values=pixel_values,
                )

                outputs_flipped = None

                if self._settings.use_flip:
                    flipped_pixel_values = torch.flip(
                        pixel_values,
                        dims=[3],
                    )

                    outputs_flipped = self._model(
                        pixel_values=flipped_pixel_values,
                    )

                processed = (
                    self._processor
                    .post_process_depth_estimation(
                        outputs,
                        source_sizes=[
                            (
                                source_height,
                                source_width,
                            )
                        ],
                        outputs_flipped=outputs_flipped,
                    )
                )

                depth_gpu = processed[0][
                    "predicted_depth"
                ].float()

        # Wait only for the ZoeDepth CUDA stream.
        self._stream.synchronize()

        depth = depth_gpu.detach().cpu().numpy()
        depth = depth.astype(
            np.float32,
            copy=False,
        )

        invalid_before_repair = int(
            np.count_nonzero(
                ~np.isfinite(depth)
            )
        )

        non_positive_before_repair = int(
            np.count_nonzero(
                np.isfinite(depth)
                & (depth <= 0.0)
            )
        )

        # Correct systematic metric error caused by different camera
        # intrinsics and different training-camera characteristics.
        depth = (
            depth
            * self._settings.calibration_scale
            + self._settings.calibration_bias_meters
        )

        depth = self._repair_depth_map(
            depth,
        )

        self._log_depth_statistics(
            depth,
            invalid_before_repair=invalid_before_repair,
            non_positive_before_repair=(
                non_positive_before_repair
            ),
        )

        return depth

    def close(self) -> None:
        """
        Release the model and CUDA allocator cache.
        """
        if hasattr(self, "_stream"):
            self._stream.synchronize()

        if hasattr(self, "_model"):
            del self._model

        if hasattr(self, "_processor"):
            del self._processor

        if torch.cuda.is_available():
            torch.cuda.empty_cache()