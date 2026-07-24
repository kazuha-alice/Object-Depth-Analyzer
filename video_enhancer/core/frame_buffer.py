import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import threading
import time

from video_enhancer.core.models import FramePacket


class LatestFrameBuffer:
    """
    Thread-safe single-slot frame buffer.

    Old frames are overwritten intentionally. Real-time video should consume the
    newest frame instead of accumulating latency in an unbounded queue.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._latest: FramePacket | None = None
        self._closed = False

    def publish(self, packet: FramePacket) -> None:
        with self._condition:
            if self._closed:
                return
            self._latest = packet
            self._condition.notify_all()

    def latest(self) -> FramePacket | None:
        with self._condition:
            return self._latest

    def wait_for_next(
        self,
        last_sequence: int,
        timeout: float | None = None,
    ) -> FramePacket | None:
        deadline = None if timeout is None else time.monotonic() + timeout

        with self._condition:
            while not self._closed:
                if self._latest is not None and self._latest.sequence > last_sequence:
                    return self._latest

                if deadline is None:
                    self._condition.wait()
                    continue

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)

            return None

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
