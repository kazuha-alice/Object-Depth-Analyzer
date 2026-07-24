import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import logging

from video_enhancer.config.settings import EnhancementSettings
from video_enhancer.enhancement.base import FrameEnhancer
from video_enhancer.enhancement.opencv_enhancer import OpenCvEnhancer
from video_enhancer.runtime.state import RuntimeControlStore

LOGGER = logging.getLogger(__name__)


def create_enhancer(
    settings: EnhancementSettings,
    runtime: RuntimeControlStore,
) -> FrameEnhancer:
    backend = settings.backend.strip().lower()

    if backend == "opencv":
        return OpenCvEnhancer(settings, runtime)

    if backend == "torch":
        try:
            from video_enhancer.enhancement.torch_enhancer import TorchEnhancer

            return TorchEnhancer(settings, runtime)
        except Exception:
            if not settings.allow_cpu_fallback:
                raise
            LOGGER.exception("Torch enhancer failed; using OpenCV CPU fallback")
            return OpenCvEnhancer(settings, runtime)

    raise ValueError(f"Unknown enhancement backend: {settings.backend!r}")
