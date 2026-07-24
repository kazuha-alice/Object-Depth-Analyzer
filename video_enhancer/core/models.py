import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

BgrFrame = NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class FramePacket:
    frame: BgrFrame
    sequence: int
    captured_at_ns: int
    published_at_ns: int
