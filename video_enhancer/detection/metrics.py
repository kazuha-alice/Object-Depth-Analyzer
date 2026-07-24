import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import threading
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DetectionMetricsSnapshot:
    fps: float
    inference_ms: float
    processed_frames: int


class DetectionMetrics:
    def __init__(self, smoothing: float = 0.15) -> None:
        self._lock = threading.Lock()
        self._smoothing = smoothing
        self._fps = 0.0
        self._inference_ms = 0.0
        self._processed = 0
        self._last_ns: int | None = None

    @staticmethod
    def _ewma(previous: float, current: float, alpha: float) -> float:
        return current if previous <= 0.0 else previous + alpha * (current - previous)

    def update(self, inference_ms: float, completed_ns: int) -> None:
        with self._lock:
            if self._last_ns is not None:
                delta = (completed_ns - self._last_ns) / 1_000_000_000.0
                if delta > 0.0:
                    self._fps = self._ewma(self._fps, 1.0 / delta, self._smoothing)
            self._inference_ms = self._ewma(self._inference_ms, inference_ms, self._smoothing)
            self._processed += 1
            self._last_ns = completed_ns

    def snapshot(self) -> DetectionMetricsSnapshot:
        with self._lock:
            return DetectionMetricsSnapshot(self._fps, self._inference_ms, self._processed)
