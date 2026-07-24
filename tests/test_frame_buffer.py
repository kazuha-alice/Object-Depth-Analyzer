import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import time

import numpy as np

from video_enhancer.core.frame_buffer import LatestFrameBuffer
from video_enhancer.core.models import FramePacket


def test_latest_frame_buffer_returns_new_sequence() -> None:
    buffer = LatestFrameBuffer()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    now = time.perf_counter_ns()

    buffer.publish(
        FramePacket(
            frame=frame,
            sequence=1,
            captured_at_ns=now,
            published_at_ns=now,
        )
    )

    packet = buffer.wait_for_next(last_sequence=0, timeout=0.1)

    assert packet is not None
    assert packet.sequence == 1
    assert packet.frame.shape == (4, 4, 3)
