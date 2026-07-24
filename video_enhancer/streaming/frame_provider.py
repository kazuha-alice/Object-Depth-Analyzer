import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

from video_enhancer.core.models import FramePacket
from video_enhancer.core.pipeline import EnhancementPipeline


class EnhancedFrameProvider:
    def __init__(self, pipeline: EnhancementPipeline) -> None:
        self._pipeline = pipeline

    def latest(self) -> FramePacket | None:
        return self._pipeline.enhanced_frames.latest()

    def wait_for_frame(
        self,
        last_sequence: int,
        timeout: float | None = 1.0,
    ) -> FramePacket | None:
        return self._pipeline.enhanced_frames.wait_for_next(
            last_sequence,
            timeout,
        )
