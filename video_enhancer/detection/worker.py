from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

from video_enhancer.config.settings import DetectionSettings, GeometrySettings
from video_enhancer.core.frame_buffer import LatestFrameBuffer
from video_enhancer.core.models import FramePacket
from video_enhancer.depth.buffer import LatestDepthBuffer
from video_enhancer.detection.buffer import LatestDetectionBuffer
from video_enhancer.detection.detr_detector import DetrModelService
from video_enhancer.detection.feature_extractor import ResNetFeatureExtractor
from video_enhancer.detection.geometry import measure_detection
from video_enhancer.detection.metrics import DetectionMetrics
from video_enhancer.detection.models import (
    DetectionPacket,
    DetectionStatus,
    ObjectDetection,
)
from video_enhancer.detection.object_tracker import TargetTracker
from video_enhancer.detection.reference_store import ReferenceStore
from video_enhancer.detection.roi import crop_to_polygon
from video_enhancer.detection.schemas import CandidateDetection, TargetMatch
from video_enhancer.detection.similarity_matcher import SimilarityMatcher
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
        self._status_lock = threading.RLock()
        self._status = (
            DetectionStatus.LOADING
            if settings.enabled
            else DetectionStatus.DISABLED
        )
        self._last_error: Exception | None = None
        self._detector_name = settings.model_id
        self._classes: dict[int, str] = {}
        self._model_service: DetrModelService | None = None
        self._feature_extractor: ResNetFeatureExtractor | None = None
        self._store = ReferenceStore(
            settings.reference_store_directory,
            settings.max_reference_images,
        )
        self._matcher = SimilarityMatcher()
        self._tracker = TargetTracker(settings.tracking_max_misses)
        self._active_object_id: str | None = None

    @property
    def status(self) -> DetectionStatus:
        with self._status_lock:
            return self._status

    @property
    def last_error(self) -> Exception | None:
        return self._last_error

    @property
    def detector_name(self) -> str:
        with self._status_lock:
            if self._model_service is not None:
                return self._model_service.name
            return self._detector_name

    @property
    def classes(self) -> dict[int, str]:
        with self._status_lock:
            return dict(self._classes)

    def _set_status(self, status: DetectionStatus) -> None:
        with self._status_lock:
            self._status = status

    def start(self) -> None:
        if not self.settings.enabled:
            self._set_status(DetectionStatus.DISABLED)
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="detr-target-worker",
            daemon=True,
        )
        self._thread.start()

    def _require_feature_extractor(self) -> ResNetFeatureExtractor:
        with self._status_lock:
            extractor = self._feature_extractor
        if extractor is None:
            if self.status == DetectionStatus.FAILED and self._last_error is not None:
                raise RuntimeError("DETR model failed to load") from self._last_error
            raise RuntimeError("DETR model is still loading")
        return extractor

    @staticmethod
    def _normalize_points(points: Any) -> tuple[tuple[float, float], ...]:
        if not isinstance(points, (list, tuple)) or not 3 <= len(points) <= 16:
            raise ValueError("Registration crop requires 3–16 normalized points")
        normalized: list[tuple[float, float]] = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("Every crop point must contain x and y")
            x = min(max(float(point[0]), 0.0), 1.0)
            y = min(max(float(point[1]), 0.0), 1.0)
            normalized.append((x, y))
        return tuple(normalized)

    def _register(
        self,
        *,
        frame_bgr: np.ndarray,
        name: str,
        view: str,
        points: Any,
        object_id: str | None,
        complete: bool,
    ) -> dict[str, Any]:
        polygon = self._normalize_points(points)
        crop = crop_to_polygon(frame_bgr, polygon, padding=0)
        if crop.polygon_pixels is None or crop.image.size == 0:
            raise ValueError("Could not extract the selected object crop")
        extractor = self._require_feature_extractor()
        quality = extractor.validate_crop(crop.image)
        embedding = extractor.extract(crop.image)
        registered = self._store.add_reference(
            name=name,
            view=view,
            image_bgr=crop.image,
            embedding=embedding,
            quality_score=quality,
            duplicate_similarity=self.settings.reference_duplicate_similarity,
            object_id=object_id,
            complete=complete,
        )
        if complete:
            with self._status_lock:
                self._active_object_id = registered.object_id
                self._tracker.reset()
            self._runtime.update({"detection_enabled": True})
        else:
            with self._status_lock:
                if self._active_object_id == registered.object_id:
                    self._active_object_id = None
                    self._tracker.reset()
        LOGGER.info(
            "Registered target reference: object=%s name=%s view=%s references=%s",
            registered.object_id,
            registered.name,
            view,
            len(registered.references),
        )
        return registered.to_dict()

    def register_crop(
        self,
        frame_bgr: np.ndarray,
        *,
        name: str,
        points: Any,
        view: str = "single-crop",
    ) -> dict[str, Any]:
        return self._register(
            frame_bgr=frame_bgr,
            name=name,
            view=view,
            points=points,
            object_id=None,
            complete=True,
        )

    def register_view(
        self,
        frame_bgr: np.ndarray,
        *,
        name: str,
        view: str,
        points: Any,
        object_id: str | None = None,
    ) -> dict[str, Any]:
        return self._register(
            frame_bgr=frame_bgr,
            name=name,
            view=view,
            points=points,
            object_id=object_id,
            complete=False,
        )

    def complete_registration(self, object_id: str) -> dict[str, Any]:
        registered = self._store.complete(object_id)
        with self._status_lock:
            self._active_object_id = object_id
            self._tracker.reset()
        self._runtime.update({"detection_enabled": True})
        LOGGER.info("Completed target registration: %s", object_id)
        return registered.to_dict()

    def references(self) -> dict[str, Any]:
        with self._status_lock:
            active = self._active_object_id
            model_ready = self._feature_extractor is not None
        return {
            "objects": self._store.list_objects(),
            "active_object_id": active,
            "model_ready": model_ready,
            "maximum_references": self._store.maximum_references,
        }

    def delete_references(self, object_id: str) -> None:
        self._store.delete(object_id)
        with self._status_lock:
            if self._active_object_id == object_id:
                self._active_object_id = None
                self._tracker.reset()
        LOGGER.info("Deleted registered target: %s", object_id)

    def start_detection(self, object_id: str) -> dict[str, Any]:
        registered = self._store.get_object(object_id)
        if not registered.references:
            raise ValueError("The selected object has no reference images")
        if not registered.completed:
            raise ValueError("Complete this object's registration before matching")
        with self._status_lock:
            self._active_object_id = object_id
            self._tracker.reset()
        self._runtime.update({"detection_enabled": True})
        return self.detection_state()

    def stop_detection(self) -> dict[str, Any]:
        self._runtime.update({"detection_enabled": False})
        with self._status_lock:
            self._tracker.reset()
        return self.detection_state()

    def detection_state(self) -> dict[str, Any]:
        with self._status_lock:
            active = self._active_object_id
            model_ready = self._model_service is not None
        active_object = None
        if active is not None:
            try:
                active_object = self._store.get_object(active).to_dict()
            except KeyError:
                active = None
        controls = self._runtime.snapshot()
        return {
            "status": str(self.status),
            "enabled": controls.detection_enabled,
            "model_ready": model_ready,
            "model": self.detector_name,
            "device": (
                str(self._model_service.device)
                if self._model_service is not None
                else None
            ),
            "active_object_id": active,
            "active_object": active_object,
            "last_error": str(self._last_error) if self._last_error else None,
        }

    @staticmethod
    def _candidate_crops(
        frame: np.ndarray,
        candidates: list[CandidateDetection],
    ) -> tuple[list[CandidateDetection], list[np.ndarray]]:
        height, width = frame.shape[:2]
        usable: list[CandidateDetection] = []
        crops: list[np.ndarray] = []
        for candidate in candidates:
            x1, y1, x2, y2 = candidate.xyxy
            padding_x = max(2, int((x2 - x1) * 0.04))
            padding_y = max(2, int((y2 - y1) * 0.04))
            x1 = max(0, x1 - padding_x)
            y1 = max(0, y1 - padding_y)
            x2 = min(width, x2 + padding_x)
            y2 = min(height, y2 + padding_y)
            crop = frame[y1:y2, x1:x2]
            if crop.shape[0] < 16 or crop.shape[1] < 16:
                continue
            usable.append(candidate)
            crops.append(np.ascontiguousarray(crop))
        return usable, crops

    def _object_detection(
        self,
        match: TargetMatch | None,
        packet: FramePacket,
    ) -> ObjectDetection | None:
        if match is None:
            return None
        measurement = None
        depth_packet = self._depth_frames.latest()
        if (
            depth_packet is not None
            and abs(depth_packet.source_sequence - packet.sequence)
            <= self.settings.maximum_depth_sequence_gap
        ):
            measurement = measure_detection(
                depth_packet.depth_meters,
                match.candidate.xyxy,
                frame_width=packet.frame.shape[1],
                frame_height=packet.frame.shape[0],
                settings=self._geometry,
            )
        return ObjectDetection(
            detection_id=match.track_id,
            class_id=match.candidate.class_id,
            class_name=match.target_name,
            confidence=match.candidate.confidence,
            similarity=match.similarity,
            detr_class_name=match.candidate.class_name,
            matched_reference_view=match.reference_view,
            xyxy=match.candidate.xyxy,
            measurement=measurement,
            tracking_only=match.tracking_only,
        )

    def _publish(
        self,
        packet: FramePacket,
        match: TargetMatch | None,
        *,
        inference_ms: float,
        active_object_id: str | None,
    ) -> None:
        detected = self._object_detection(match, packet)
        completed_ns = time.perf_counter_ns()
        self._output.publish(
            DetectionPacket(
                detections=() if detected is None else (detected,),
                source_sequence=packet.sequence,
                captured_at_ns=packet.captured_at_ns,
                published_at_ns=completed_ns,
                inference_ms=inference_ms,
                frame_width=packet.frame.shape[1],
                frame_height=packet.frame.shape[0],
                active_object_id=active_object_id,
                tracking_only=bool(match and match.tracking_only),
            )
        )

    def _run(self) -> None:
        model_service: DetrModelService | None = None
        try:
            self._set_status(DetectionStatus.LOADING)
            model_service = DetrModelService(self.settings)
            extractor = ResNetFeatureExtractor(model_service, self.settings)
            with self._status_lock:
                self._model_service = model_service
                self._feature_extractor = extractor
                self._detector_name = model_service.name
                self._classes = model_service.names
            self._set_status(DetectionStatus.WAITING_FOR_REFERENCE)

            last_sequence = -1
            next_inference_at = 0.0
            frames_until_inference = 0
            failures = 0

            while not self._stop_event.is_set():
                packet = self._input_frames.wait_for_next(last_sequence, timeout=1.0)
                if packet is None:
                    continue
                last_sequence = packet.sequence
                controls = self._runtime.snapshot()
                with self._status_lock:
                    active_object_id = self._active_object_id

                if not controls.detection_enabled:
                    self._set_status(DetectionStatus.DISABLED)
                    self._publish(
                        packet,
                        None,
                        inference_ms=0.0,
                        active_object_id=active_object_id,
                    )
                    continue

                if active_object_id is None:
                    self._set_status(DetectionStatus.WAITING_FOR_REFERENCE)
                    self._publish(
                        packet,
                        None,
                        inference_ms=0.0,
                        active_object_id=None,
                    )
                    continue

                try:
                    references = self._store.reference_set(active_object_id)
                except KeyError:
                    with self._status_lock:
                        self._active_object_id = None
                        self._tracker.reset()
                    continue
                if references.embeddings.size == 0:
                    self._set_status(DetectionStatus.WAITING_FOR_REFERENCE)
                    self._publish(
                        packet,
                        None,
                        inference_ms=0.0,
                        active_object_id=active_object_id,
                    )
                    continue

                self._set_status(DetectionStatus.READY)
                now = time.monotonic()
                interval = max(1, controls.detection_inference_frame_interval)
                if frames_until_inference > 0 or now < next_inference_at:
                    frames_until_inference = max(0, frames_until_inference - 1)
                    self._publish(
                        packet,
                        self._tracker.between_inferences(),
                        inference_ms=0.0,
                        active_object_id=active_object_id,
                    )
                    continue

                frames_until_inference = interval - 1
                next_inference_at = now + 1.0 / max(controls.detection_target_fps, 0.2)
                started_ns = time.perf_counter_ns()
                try:
                    candidates = model_service.detect(
                        packet.frame,
                        confidence_threshold=controls.detection_confidence,
                        nms_iou_threshold=controls.detection_iou,
                        maximum_candidates=controls.detection_max_detections,
                    )
                    candidates, crops = self._candidate_crops(packet.frame, candidates)
                    embeddings = extractor.extract_many(crops)
                    match = self._matcher.match(
                        candidates,
                        embeddings,
                        references,
                        threshold=controls.detection_similarity_threshold,
                    )
                    tracked = (
                        self._tracker.update(
                            match,
                            stability=controls.detection_tracking_stability,
                        )
                        if match is not None
                        else self._tracker.miss()
                    )
                    completed_ns = time.perf_counter_ns()
                    inference_ms = (completed_ns - started_ns) / 1_000_000.0
                    self._publish(
                        packet,
                        tracked,
                        inference_ms=inference_ms,
                        active_object_id=active_object_id,
                    )
                    self.metrics.update(inference_ms, completed_ns)
                    failures = 0
                except Exception as exc:
                    failures += 1
                    self._last_error = exc
                    LOGGER.exception(
                        "DETR target matching failed sequence=%s (%s/%s)",
                        packet.sequence,
                        failures,
                        self.settings.inference_failure_limit,
                    )
                    if failures >= self.settings.inference_failure_limit:
                        self._set_status(DetectionStatus.FAILED)
                        break
        except Exception as exc:
            self._last_error = exc
            self._set_status(DetectionStatus.FAILED)
            LOGGER.exception("DETR initialization failed")
        finally:
            with self._status_lock:
                self._model_service = None
                self._feature_extractor = None
            if model_service is not None:
                model_service.close()
            if self.status not in {
                DetectionStatus.DISABLED,
                DetectionStatus.FAILED,
            }:
                self._set_status(DetectionStatus.STOPPED)
            self._output.close()

    def request_stop(self) -> None:
        self._stop_event.set()

    def join(self, timeout: float = 5.0) -> None:
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=timeout)
