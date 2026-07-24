import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import threading
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MetricsSnapshot:
    fps: float
    processing_ms: float
    end_to_end_ms: float
    processed_frames: int
    skipped_input_frames: int


class PipelineMetrics:
    def __init__(self, smoothing: float = 0.10) -> None:
        self._lock = threading.Lock()
        self._smoothing = smoothing
        self._fps = 0.0
        self._processing_ms = 0.0
        self._end_to_end_ms = 0.0
        self._processed_frames = 0
        self._skipped_input_frames = 0
        self._last_completed_ns: int | None = None
        self._last_sequence: int | None = None

    @staticmethod
    def _ewma(previous: float, current: float, alpha: float) -> float:
        if previous <= 0.0:
            return current
        return previous + alpha * (current - previous)

    def update(
        self,
        *,
        sequence: int,
        captured_at_ns: int,
        processing_started_ns: int,
        completed_at_ns: int,
    ) -> None:
        processing_ms = (completed_at_ns - processing_started_ns) / 1_000_000.0
        end_to_end_ms = (completed_at_ns - captured_at_ns) / 1_000_000.0

        with self._lock:
            if self._last_completed_ns is not None:
                delta_seconds = (
                    completed_at_ns - self._last_completed_ns
                ) / 1_000_000_000.0
                if delta_seconds > 0:
                    instant_fps = 1.0 / delta_seconds
                    self._fps = self._ewma(
                        self._fps,
                        instant_fps,
                        self._smoothing,
                    )

            if (
                self._last_sequence is not None
                and sequence > self._last_sequence + 1
            ):
                self._skipped_input_frames += (
                    sequence - self._last_sequence - 1
                )

            self._processing_ms = self._ewma(
                self._processing_ms,
                processing_ms,
                self._smoothing,
            )
            self._end_to_end_ms = self._ewma(
                self._end_to_end_ms,
                end_to_end_ms,
                self._smoothing,
            )
            self._processed_frames += 1
            self._last_completed_ns = completed_at_ns
            self._last_sequence = sequence

    def snapshot(self) -> MetricsSnapshot:
        with self._lock:
            return MetricsSnapshot(
                fps=self._fps,
                processing_ms=self._processing_ms,
                end_to_end_ms=self._end_to_end_ms,
                processed_frames=self._processed_frames,
                skipped_input_frames=self._skipped_input_frames,
            )
