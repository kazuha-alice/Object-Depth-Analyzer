import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import threading
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DepthMetricsSnapshot:
    fps: float
    inference_ms: float
    processed_frames: int


class DepthMetrics:
    def __init__(self, smoothing: float = 0.15) -> None:
        self._lock = threading.Lock()
        self._smoothing = smoothing
        self._fps = 0.0
        self._inference_ms = 0.0
        self._processed_frames = 0
        self._last_completed_ns: int | None = None

    @staticmethod
    def _ewma(previous: float, current: float, alpha: float) -> float:
        if previous <= 0.0:
            return current
        return previous + alpha * (current - previous)

    def update(
        self,
        *,
        inference_ms: float,
        completed_at_ns: int,
    ) -> None:
        with self._lock:
            if self._last_completed_ns is not None:
                delta_s = (
                    completed_at_ns - self._last_completed_ns
                ) / 1_000_000_000.0
                if delta_s > 0.0:
                    self._fps = self._ewma(
                        self._fps,
                        1.0 / delta_s,
                        self._smoothing,
                    )

            self._inference_ms = self._ewma(
                self._inference_ms,
                inference_ms,
                self._smoothing,
            )
            self._processed_frames += 1
            self._last_completed_ns = completed_at_ns

    def snapshot(self) -> DepthMetricsSnapshot:
        with self._lock:
            return DepthMetricsSnapshot(
                fps=self._fps,
                inference_ms=self._inference_ms,
                processed_frames=self._processed_frames,
            )
