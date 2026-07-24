import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from video_enhancer.core.models import BgrFrame

DepthMap = NDArray[np.float32]


class DepthStatus(StrEnum):
    DISABLED = "disabled"
    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class DepthPacket:
    depth_meters: DepthMap
    visualization_bgr: BgrFrame
    source_sequence: int
    captured_at_ns: int
    published_at_ns: int
    inference_ms: float
