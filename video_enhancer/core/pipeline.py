import logging
import threading
import time
from dataclasses import asdict
from typing import Any

from video_enhancer.config.settings import AppSettings
from video_enhancer.core.camera import CameraCapture
from video_enhancer.core.frame_buffer import LatestFrameBuffer
from video_enhancer.core.metrics import PipelineMetrics
from video_enhancer.core.models import FramePacket
from video_enhancer.depth.buffer import LatestDepthBuffer
from video_enhancer.depth.models import DepthStatus
from video_enhancer.depth.worker import DepthWorker
from video_enhancer.detection.buffer import LatestDetectionBuffer
from video_enhancer.detection.models import DetectionStatus, packet_to_dict
from video_enhancer.detection.worker import DetectionWorker
from video_enhancer.enhancement.factory import create_enhancer
from video_enhancer.runtime.state import RuntimeControlStore

LOGGER = logging.getLogger(__name__)


class EnhancementPipeline:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.runtime = RuntimeControlStore(settings)

        self.raw_frames = LatestFrameBuffer()
        self.enhanced_frames = LatestFrameBuffer()
        self.depth_frames = LatestDepthBuffer()
        self.detection_frames = LatestDetectionBuffer()
        self.metrics = PipelineMetrics()

        self._camera = CameraCapture(settings.camera, self.raw_frames)
        self._enhancer = create_enhancer(settings.enhancement, self.runtime)
        self._depth_worker = DepthWorker(
            settings.depth,
            self.raw_frames,
            self.depth_frames,
            self.runtime,
        )
        self._detection_worker = DetectionWorker(
            settings.detection,
            settings.geometry,
            self.enhanced_frames,
            self.depth_frames,
            self.detection_frames,
            self.runtime,
        )

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._last_error: Exception | None = None

    @property
    def enhancer_name(self) -> str:
        return self._enhancer.name

    @property
    def last_error(self) -> Exception | None:
        return self._last_error

    @property
    def depth_status(self) -> DepthStatus:
        return self._depth_worker.status

    @property
    def depth_error(self) -> Exception | None:
        return self._depth_worker.last_error

    @property
    def depth_estimator_name(self) -> str:
        return self._depth_worker.estimator_name

    @property
    def depth_metrics(self):
        return self._depth_worker.metrics

    @property
    def detection_status(self) -> DetectionStatus:
        return self._detection_worker.status

    @property
    def detection_error(self) -> Exception | None:
        return self._detection_worker.last_error

    @property
    def detection_metrics(self):
        return self._detection_worker.metrics

    @property
    def detector_name(self) -> str:
        return self._detection_worker.detector_name

    @property
    def detection_classes(self) -> dict[int, str]:
        return self._detection_worker.classes

    def _registration_frame(self):
        packet = self.enhanced_frames.latest()
        if packet is None:
            raise RuntimeError("No live camera frame is available for registration")
        return packet.frame.copy()

    def register_object_crop(
        self,
        *,
        name: str,
        points,
        view: str = "single-crop",
    ) -> dict[str, Any]:
        selected = points or self.runtime.snapshot().roi_points
        return self._detection_worker.register_crop(
            self._registration_frame(),
            name=name,
            points=selected,
            view=view,
        )

    def register_object_view(
        self,
        *,
        name: str,
        view: str,
        points,
        object_id: str | None = None,
    ) -> dict[str, Any]:
        selected = points or self.runtime.snapshot().roi_points
        return self._detection_worker.register_view(
            self._registration_frame(),
            name=name,
            view=view,
            points=selected,
            object_id=object_id,
        )

    def complete_object_registration(self, object_id: str) -> dict[str, Any]:
        return self._detection_worker.complete_registration(object_id)

    def object_references(self) -> dict[str, Any]:
        return self._detection_worker.references()

    def delete_object_references(self, object_id: str) -> None:
        self._detection_worker.delete_references(object_id)

    def start_object_detection(self, object_id: str) -> dict[str, Any]:
        return self._detection_worker.start_detection(object_id)

    def stop_object_detection(self) -> dict[str, Any]:
        return self._detection_worker.stop_detection()

    def object_detection_state(self) -> dict[str, Any]:
        return self._detection_worker.detection_state()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._camera.start()
        self._thread = threading.Thread(
            target=self._enhancement_loop,
            name="frame-enhancement",
            daemon=True,
        )
        self._thread.start()
        self._depth_worker.start()
        self._detection_worker.start()
        LOGGER.info(
            "Pipeline started: enhancer=%s depth=%s detection=%s",
            self._enhancer.name,
            self.settings.depth.enabled,
            self.settings.detection.enabled,
        )

    def _enhancement_loop(self) -> None:
        last_sequence = -1
        timeout = self.settings.runtime.frame_wait_timeout_seconds
        while not self._stop_event.is_set():
            packet = self.raw_frames.wait_for_next(last_sequence, timeout)
            if packet is None:
                continue
            last_sequence = packet.sequence
            started_ns = time.perf_counter_ns()
            try:
                output = self._enhancer.process(packet.frame)
            except Exception as exc:
                self._last_error = exc
                LOGGER.exception("RGB enhancement failed sequence=%s", packet.sequence)
                self._stop_event.set()
                break
            completed_ns = time.perf_counter_ns()
            self.enhanced_frames.publish(
                FramePacket(
                    frame=output,
                    sequence=packet.sequence,
                    captured_at_ns=packet.captured_at_ns,
                    published_at_ns=completed_ns,
                )
            )
            self.metrics.update(
                sequence=packet.sequence,
                captured_at_ns=packet.captured_at_ns,
                processing_started_ns=started_ns,
                completed_at_ns=completed_ns,
            )
        self.enhanced_frames.close()

    def telemetry(self) -> dict[str, Any]:
        rgb = asdict(self.metrics.snapshot())
        depth = asdict(self.depth_metrics.snapshot())
        detection = asdict(self.detection_metrics.snapshot())
        latest_detection = packet_to_dict(self.detection_frames.latest())
        return {
            "rgb": rgb,
            "depth": depth,
            "detection": detection,
            "status": {
                "camera": "ready" if self._thread is not None and self._thread.is_alive() else "stopped",
                "depth": str(self.depth_status),
                "detection": str(self.detection_status),
                "enhancer": self.enhancer_name,
                "depth_model": self.depth_estimator_name,
                "detection_model": self.detector_name,
            },
            "runtime": self.runtime.to_dict(),
            "object_detection": self.object_detection_state(),
            "latest_detection": latest_detection,
        }

    def stop(self) -> None:
        self._stop_event.set()
        self._depth_worker.request_stop()
        self._detection_worker.request_stop()
        self._camera.stop()

        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=3.0)

        self._depth_worker.join(timeout=8.0)
        self._detection_worker.join(timeout=8.0)
        self.enhanced_frames.close()
        self.depth_frames.close()
        self.detection_frames.close()
        self._enhancer.close()
        LOGGER.info("Pipeline stopped")
