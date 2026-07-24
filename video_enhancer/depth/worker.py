import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import logging
import threading
import time

import numpy as np

from video_enhancer.config.settings import DepthSettings
from video_enhancer.core.frame_buffer import LatestFrameBuffer
from video_enhancer.depth.buffer import LatestDepthBuffer
from video_enhancer.depth.estimator import ZoeDepthEstimator
from video_enhancer.depth.metrics import DepthMetrics
from video_enhancer.depth.models import DepthPacket, DepthStatus
from video_enhancer.depth.visualizer import depth_to_colormap
from video_enhancer.runtime.state import RuntimeControlStore

LOGGER = logging.getLogger(__name__)


class DepthWorker:
    def __init__(
        self,
        settings: DepthSettings,
        input_frames: LatestFrameBuffer,
        output_depth: LatestDepthBuffer,
        runtime: RuntimeControlStore,
    ) -> None:
        self.settings = settings
        self.metrics = DepthMetrics()
        self._runtime = runtime
        self._input_frames = input_frames
        self._output_depth = output_depth
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._status_lock = threading.Lock()
        self._status = DepthStatus.LOADING if settings.enabled else DepthStatus.DISABLED
        self._last_error: Exception | None = None
        self._estimator_name = settings.model_id

    @property
    def status(self) -> DepthStatus:
        with self._status_lock:
            return self._status

    @property
    def last_error(self) -> Exception | None:
        return self._last_error

    @property
    def estimator_name(self) -> str:
        return self._estimator_name

    def _set_status(self, status: DepthStatus) -> None:
        with self._status_lock:
            self._status = status

    def start(self) -> None:
        if not self.settings.enabled:
            self._set_status(DepthStatus.DISABLED)
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="zoedepth-worker", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        estimator: ZoeDepthEstimator | None = None
        try:
            self._set_status(DepthStatus.LOADING)
            estimator = ZoeDepthEstimator(self.settings)
            self._estimator_name = estimator.name
            self._set_status(DepthStatus.READY)

            next_inference_at = 0.0
            last_sequence = -1
            previous_depth: np.ndarray | None = None
            failures = 0

            while not self._stop_event.is_set():
                packet = self._input_frames.wait_for_next(last_sequence, timeout=1.0)
                if packet is None:
                    continue
                last_sequence = packet.sequence
                controls = self._runtime.snapshot()
                started_at = time.monotonic()
                if started_at < next_inference_at:
                    continue
                next_inference_at = started_at + 1.0 / max(controls.depth_target_fps, 0.2)
                started_ns = time.perf_counter_ns()

                try:
                    depth = estimator.predict(packet.frame)
                    alpha = controls.depth_temporal_alpha
                    if previous_depth is not None and previous_depth.shape == depth.shape and alpha < 1.0:
                        depth = (alpha * depth + (1.0 - alpha) * previous_depth).astype(np.float32)
                    previous_depth = depth.copy()
                    visualization = depth_to_colormap(
                        depth,
                        min_meters=controls.depth_visual_min_meters,
                        max_meters=controls.depth_visual_max_meters,
                        palette=controls.depth_palette,
                    )
                    completed_ns = time.perf_counter_ns()
                    inference_ms = (completed_ns - started_ns) / 1_000_000.0
                    self._output_depth.publish(
                        DepthPacket(
                            depth_meters=depth,
                            visualization_bgr=visualization,
                            source_sequence=packet.sequence,
                            captured_at_ns=packet.captured_at_ns,
                            published_at_ns=completed_ns,
                            inference_ms=inference_ms,
                        )
                    )
                    self.metrics.update(inference_ms=inference_ms, completed_at_ns=completed_ns)
                    failures = 0
                except Exception as exc:
                    failures += 1
                    self._last_error = exc
                    LOGGER.exception(
                        "Depth inference failed sequence=%s (%s/%s)",
                        packet.sequence,
                        failures,
                        self.settings.inference_failure_limit,
                    )
                    if failures >= self.settings.inference_failure_limit:
                        self._set_status(DepthStatus.FAILED)
                        break
        except Exception as exc:
            self._last_error = exc
            self._set_status(DepthStatus.FAILED)
            LOGGER.exception("ZoeDepth initialization failed")
        finally:
            if estimator is not None:
                estimator.close()
            if self.status not in {DepthStatus.DISABLED, DepthStatus.FAILED}:
                self._set_status(DepthStatus.STOPPED)
            self._output_depth.close()

    def request_stop(self) -> None:
        self._stop_event.set()

    def join(self, timeout: float = 5.0) -> None:
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=timeout)
