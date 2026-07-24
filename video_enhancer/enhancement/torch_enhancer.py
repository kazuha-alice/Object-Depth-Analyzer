import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as functional

from video_enhancer.config.settings import EnhancementSettings
from video_enhancer.core.models import BgrFrame
from video_enhancer.enhancement.base import FrameEnhancer
from video_enhancer.runtime.state import RuntimeControlStore


class TorchEnhancer(FrameEnhancer):
    def __init__(
        self,
        settings: EnhancementSettings,
        runtime: RuntimeControlStore,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")

        self._settings = settings
        self._runtime = runtime
        self._device = torch.device("cuda:0")
        self._compute_dtype = torch.float16 if settings.use_fp16 else torch.float32
        self._kernel = self._create_gaussian_kernel(5, 1.0, 3).to(
            device=self._device,
            dtype=self._compute_dtype,
        )
        self._warm_up()

    @property
    def name(self) -> str:
        precision = "fp16" if self._compute_dtype == torch.float16 else "fp32"
        return f"torch-cuda:{torch.cuda.get_device_name(self._device)}:{precision}"

    @staticmethod
    def _create_gaussian_kernel(
        kernel_size: int,
        sigma: float,
        channels: int,
    ) -> torch.Tensor:
        axis = torch.arange(kernel_size, dtype=torch.float32)
        axis -= (kernel_size - 1) / 2.0
        weights = torch.exp(-(axis.square()) / (2.0 * sigma * sigma))
        weights /= weights.sum()
        kernel = torch.outer(weights, weights)
        return kernel.expand(channels, 1, kernel_size, kernel_size).contiguous()

    def _warm_up(self) -> None:
        sample = torch.zeros(
            (1, 3, 64, 64),
            device=self._device,
            dtype=self._compute_dtype,
        )
        with torch.inference_mode():
            self._gaussian_blur(sample)
        torch.cuda.synchronize(self._device)

    def _gaussian_blur(self, tensor: torch.Tensor) -> torch.Tensor:
        pad = self._kernel.shape[-1] // 2
        tensor = functional.pad(tensor, (pad, pad, pad, pad), mode="reflect")
        return functional.conv2d(tensor, self._kernel, groups=3)

    @staticmethod
    def _white_balance(tensor: torch.Tensor) -> torch.Tensor:
        means = tensor.float().mean(dim=(2, 3), keepdim=True)
        scale = (means.mean(dim=1, keepdim=True) / means.clamp_min(1e-4)).to(tensor.dtype)
        return tensor * scale

    @staticmethod
    def _color_tune(
        tensor: torch.Tensor,
        saturation: float,
        vibrance: float,
    ) -> torch.Tensor:
        blue, green, red = tensor[:, 0:1], tensor[:, 1:2], tensor[:, 2:3]
        luma = 0.114 * blue + 0.587 * green + 0.299 * red
        maximum = tensor.amax(dim=1, keepdim=True)
        minimum = tensor.amin(dim=1, keepdim=True)
        current_saturation = (maximum - minimum) / maximum.clamp_min(1e-4)
        adaptive = 1.0 + vibrance * (1.0 - current_saturation)
        return (luma + saturation * adaptive * (tensor - luma)).clamp(0.0, 1.0)

    def process(self, frame: BgrFrame) -> BgrFrame:
        controls = self._runtime.snapshot()
        tensor = torch.from_numpy(np.ascontiguousarray(frame)).to(
            device=self._device,
            dtype=self._compute_dtype,
            non_blocking=True,
        )
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).div(255.0)

        with torch.inference_mode():
            if controls.rgb_white_balance:
                tensor = self._white_balance(tensor)

            if controls.rgb_denoise_strength > 0.0:
                blurred = self._gaussian_blur(tensor)
                tensor = torch.lerp(tensor, blurred, controls.rgb_denoise_strength)

            tensor = (tensor - 0.5) * controls.rgb_contrast + 0.5
            tensor = tensor.clamp(0.0, 1.0).pow(max(controls.rgb_gamma, 0.01))
            tensor = self._color_tune(
                tensor,
                controls.rgb_saturation,
                controls.rgb_vibrance,
            )

            if controls.rgb_sharpen_amount > 0.0:
                blurred = self._gaussian_blur(tensor)
                tensor = tensor + controls.rgb_sharpen_amount * (tensor - blurred)

            target = (self._settings.output_height, self._settings.output_width)
            if tuple(tensor.shape[-2:]) != target:
                mode = self._settings.resize_mode
                tensor = functional.interpolate(
                    tensor,
                    size=target,
                    mode=mode,
                    align_corners=False if mode in {"bilinear", "bicubic"} else None,
                    antialias=False,
                )

            tensor = tensor.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)

        output = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        return np.ascontiguousarray(output)

    def close(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize(self._device)
            torch.cuda.empty_cache()
