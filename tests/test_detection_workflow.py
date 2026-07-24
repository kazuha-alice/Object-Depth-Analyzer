from pathlib import Path
import shutil

import numpy as np
import pytest

from video_enhancer.config.settings import (
    AppSettings,
    DetectionSettings,
    GeometrySettings,
)
from video_enhancer.core.frame_buffer import LatestFrameBuffer
from video_enhancer.core.pipeline import EnhancementPipeline
from video_enhancer.depth.buffer import LatestDepthBuffer
from video_enhancer.detection.buffer import LatestDetectionBuffer
from video_enhancer.detection.models import DetectionStatus
from video_enhancer.detection.schemas import CandidateDetection
from video_enhancer.detection.worker import DetectionWorker
from video_enhancer.runtime.state import RuntimeControlStore


class FakeFeatureExtractor:
    def __init__(self) -> None:
        self.count = 0

    def validate_crop(self, crop: np.ndarray) -> float:
        if crop.ndim != 3 or crop.size == 0:
            raise ValueError("invalid crop")
        return 0.9

    def extract(self, _crop: np.ndarray) -> np.ndarray:
        embedding = np.zeros(4, dtype=np.float32)
        embedding[self.count % 4] = 1.0
        self.count += 1
        return embedding


@pytest.fixture
def detection_worker(request):
    root = Path("tests/reference_store_sandbox") / request.node.name
    shutil.rmtree(root, ignore_errors=True)
    settings = DetectionSettings(
        enabled=False,
        reference_store_directory=str(root),
        reference_duplicate_similarity=0.999,
    )
    runtime = RuntimeControlStore(AppSettings(detection=settings))
    worker = DetectionWorker(
        settings,
        GeometrySettings(),
        LatestFrameBuffer(),
        LatestDepthBuffer(),
        LatestDetectionBuffer(),
        runtime,
    )
    worker._feature_extractor = FakeFeatureExtractor()
    try:
        yield worker, runtime
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _frame() -> np.ndarray:
    rows, columns = np.indices((120, 160))
    image = np.empty((120, 160, 3), dtype=np.uint8)
    image[:, :, 0] = columns
    image[:, :, 1] = rows
    image[:, :, 2] = (rows + columns) % 255
    return image


def _points() -> list[list[float]]:
    return [[0.20, 0.20], [0.80, 0.20], [0.80, 0.80], [0.20, 0.80]]


def test_single_crop_registration_and_start_stop_controls(detection_worker) -> None:
    worker, runtime = detection_worker

    registered = worker.register_crop(
        _frame(),
        name="Exact target",
        points=_points(),
    )

    assert registered["completed"] is True
    assert len(registered["references"]) == 1
    assert worker.references()["active_object_id"] == registered["object_id"]
    assert runtime.snapshot().detection_enabled is True

    assert worker.stop_detection()["enabled"] is False
    assert worker.start_detection(registered["object_id"])["enabled"] is True


def test_multi_angle_registration_requires_completion(detection_worker) -> None:
    worker, _runtime = detection_worker
    front = worker.register_view(
        _frame(),
        name="Inspection part",
        view="front",
        points=_points(),
    )
    side = worker.register_view(
        _frame(),
        name="",
        view="side",
        points=_points(),
        object_id=front["object_id"],
    )

    assert side["completed"] is False
    assert [item["view"] for item in side["references"]] == ["front", "side"]
    with pytest.raises(ValueError, match="Complete"):
        worker.start_detection(front["object_id"])

    completed = worker.complete_registration(front["object_id"])
    assert completed["completed"] is True
    assert worker.references()["active_object_id"] == front["object_id"]


def test_adding_a_view_pauses_an_active_target_until_recompleted(
    detection_worker,
) -> None:
    worker, _runtime = detection_worker
    registered = worker.register_crop(
        _frame(),
        name="Existing target",
        points=_points(),
    )
    assert worker.references()["active_object_id"] == registered["object_id"]

    updated = worker.register_view(
        _frame(),
        name="",
        view="left",
        points=_points(),
        object_id=registered["object_id"],
    )

    assert updated["completed"] is False
    assert worker.references()["active_object_id"] is None
    with pytest.raises(ValueError, match="Complete"):
        worker.start_detection(registered["object_id"])


def test_candidate_region_extraction_clips_and_rejects_small_regions() -> None:
    frame = _frame()
    candidates = [
        CandidateDetection(1, "part", 0.9, (0, 0, 30, 40)),
        CandidateDetection(2, "speck", 0.8, (10, 10, 12, 12)),
    ]

    usable, crops = DetectionWorker._candidate_crops(frame, candidates)

    assert len(usable) == len(crops) == 1
    assert crops[0].shape[0] >= 40
    assert crops[0].shape[1] >= 30


def test_missing_registration_frame_and_model_failure_are_explicit(
    detection_worker,
) -> None:
    pipeline = EnhancementPipeline.__new__(EnhancementPipeline)
    pipeline.enhanced_frames = LatestFrameBuffer()
    with pytest.raises(RuntimeError, match="No live camera frame"):
        pipeline._registration_frame()

    worker, _runtime = detection_worker
    worker._feature_extractor = None
    worker._last_error = RuntimeError("checkpoint unavailable")
    worker._set_status(DetectionStatus.FAILED)
    with pytest.raises(RuntimeError, match="failed to load"):
        worker._require_feature_extractor()
