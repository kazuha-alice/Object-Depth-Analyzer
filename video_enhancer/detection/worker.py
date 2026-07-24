import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import logging
import threading
import time

from video_enhancer.config.settings import DetectionSettings, GeometrySettings
from video_enhancer.core.frame_buffer import LatestFrameBuffer
from video_enhancer.depth.buffer import LatestDepthBuffer
from video_enhancer.detection.buffer import LatestDetectionBuffer
from video_enhancer.detection.detector import YOLO26Detector
from video_enhancer.detection.geometry import measure_detection
from video_enhancer.detection.metrics import DetectionMetrics
from video_enhancer.detection.models import DetectionPacket, DetectionStatus, ObjectDetection
from video_enhancer.detection.roi import box_center_inside_polygon, crop_to_polygon
from video_enhancer.runtime.state import RuntimeControlStore

LOGGER = logging.getLogger(__name__)


class DetectionWorker:
    def __init__(
        self,
        settings: DetectionSettings,
        geometry: GeometrySettings,
        input_frames: LatestFrameBuffer,
        depth_frames: LatestDepthBuffer,
        output: LatestDetectionBuffer,
        runtime: RuntimeControlStore,
    ) -> None:
        self.settings = settings
        self.metrics = DetectionMetrics()
        self._geometry = geometry
        self._input_frames = input_frames
        self._depth_frames = depth_frames
        self._output = output
        self._runtime = runtime
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._status_lock = threading.Lock()
        self._status = DetectionStatus.LOADING if settings.enabled else DetectionStatus.DISABLED
        self._last_error: Exception | None = None
        self._detector_name = settings.model_filename
        self._classes: dict[int, str] = {}

    @property
    def status(self) -> DetectionStatus:
        with self._status_lock:
            return self._status

    @property
    def last_error(self) -> Exception | None:
        return self._last_error

    @property
    def detector_name(self) -> str:
        return self._detector_name

    @property
    def classes(self) -> dict[int, str]:
        return dict(self._classes)

    def _set_status(self, status: DetectionStatus) -> None:
        with self._status_lock:
            self._status = status

    def start(self) -> None:
        if not self.settings.enabled:
            self._set_status(DetectionStatus.DISABLED)
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="yolo26-worker", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        detector: YOLO26Detector | None = None
        try:
            self._set_status(DetectionStatus.LOADING)
            detector = YOLO26Detector(self.settings)
            self._detector_name = detector.name
            self._classes = detector.names
            self._set_status(DetectionStatus.READY)

            last_sequence = -1
            next_inference_at = 0.0
            failures = 0
            detection_id = 0

            while not self._stop_event.is_set():
                packet = self._input_frames.wait_for_next(last_sequence, timeout=1.0)
                if packet is None:
                    continue
                last_sequence = packet.sequence
                controls = self._runtime.snapshot()
                if not controls.detection_enabled:
                    self._set_status(DetectionStatus.DISABLED)
                    time.sleep(0.05)
                    continue

                if controls.detection_roi_only and len(controls.roi_points) < 3:
                    self._set_status(DetectionStatus.WAITING_FOR_ROI)
                    self._output.publish(
                        DetectionPacket((), packet.sequence, packet.captured_at_ns, time.perf_counter_ns(), 0.0, packet.frame.shape[1], packet.frame.shape[0])
                    )
                    continue

                self._set_status(DetectionStatus.READY)
                started_at = time.monotonic()
                if started_at < next_inference_at:
                    continue
                next_inference_at = started_at + 1.0 / max(controls.detection_target_fps, 0.2)
                started_ns = time.perf_counter_ns()

                try:
                    roi = crop_to_polygon(packet.frame, controls.roi_points, self.settings.crop_padding_pixels)
                    raw = detector.predict(roi.image, controls)
                    mapped: list[tuple[int, str, float, tuple[int, int, int, int]]] = []
                    for class_id, class_name, confidence, box in raw:
                        x1, y1, x2, y2 = box
                        global_box = (
                            x1 + roi.offset_x,
                            y1 + roi.offset_y,
                            x2 + roi.offset_x,
                            y2 + roi.offset_y,
                        )
                        if box_center_inside_polygon(global_box, roi.polygon_pixels):
                            mapped.append((class_id, class_name, confidence, global_box))

                    if controls.detection_select_mode == "best" and mapped:
                        mapped = [max(mapped, key=lambda item: item[2])]

                    depth_packet = self._depth_frames.latest()
                    objects: list[ObjectDetection] = []
                    for class_id, class_name, confidence, box in mapped:
                        detection_id += 1
                        measurement = None
                        if depth_packet is not None:
                            measurement = measure_detection(
                                depth_packet.depth_meters,
                                box,
                                frame_width=packet.frame.shape[1],
                                frame_height=packet.frame.shape[0],
                                settings=self._geometry,
                            )
                        objects.append(
                            ObjectDetection(
                                detection_id=detection_id,
                                class_id=class_id,
                                class_name=class_name,
                                confidence=confidence,
                                xyxy=box,
                                measurement=measurement,
                            )
                        )

                    completed_ns = time.perf_counter_ns()
                    inference_ms = (completed_ns - started_ns) / 1_000_000.0
                    self._output.publish(
                        DetectionPacket(
                            detections=tuple(objects),
                            source_sequence=packet.sequence,
                            captured_at_ns=packet.captured_at_ns,
                            published_at_ns=completed_ns,
                            inference_ms=inference_ms,
                            frame_width=packet.frame.shape[1],
                            frame_height=packet.frame.shape[0],
                        )
                    )
                    self.metrics.update(inference_ms, completed_ns)
                    failures = 0
                except Exception as exc:
                    failures += 1
                    self._last_error = exc
                    LOGGER.exception("YOLO26 inference failed (%s/%s)", failures, self.settings.inference_failure_limit)
                    if failures >= self.settings.inference_failure_limit:
                        self._set_status(DetectionStatus.FAILED)
                        break
        except Exception as exc:
            self._last_error = exc
            self._set_status(DetectionStatus.FAILED)
            LOGGER.exception("YOLO26 initialization failed")
        finally:
            if detector is not None:
                detector.close()
            if self.status not in {DetectionStatus.DISABLED, DetectionStatus.FAILED}:
                self._set_status(DetectionStatus.STOPPED)
            self._output.close()

    def request_stop(self) -> None:
        self._stop_event.set()

    def join(self, timeout: float = 5.0) -> None:
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=timeout)
