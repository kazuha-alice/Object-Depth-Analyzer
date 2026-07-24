import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

from video_enhancer.core.pipeline import EnhancementPipeline
from video_enhancer.depth.models import DepthPacket


class DepthFrameProvider:
    def __init__(self, pipeline: EnhancementPipeline) -> None:
        self._pipeline = pipeline

    def latest(self) -> DepthPacket | None:
        return self._pipeline.depth_frames.latest()

    def wait_for_depth(
        self,
        last_source_sequence: int,
        timeout: float | None = 1.0,
    ) -> DepthPacket | None:
        return self._pipeline.depth_frames.wait_for_next(
            last_source_sequence,
            timeout,
        )
