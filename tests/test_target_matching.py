import numpy as np

from video_enhancer.detection.object_tracker import TargetTracker
from video_enhancer.detection.schemas import (
    CandidateDetection,
    ReferenceSet,
    ReferenceView,
    RegisteredObject,
    TargetMatch,
)
from video_enhancer.detection.similarity_matcher import SimilarityMatcher


def _references() -> ReferenceSet:
    views = (
        ReferenceView("r1", "front", "a.jpg", "a.npy", "now", 1.0),
        ReferenceView("r2", "side", "b.jpg", "b.npy", "now", 1.0),
    )
    target = RegisteredObject("o1", "Target part", "now", True, views)
    return ReferenceSet(
        target,
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )


def _candidate(box=(10, 20, 50, 70)) -> CandidateDetection:
    return CandidateDetection(42, "cup", 0.88, box)


def test_similarity_matcher_selects_best_candidate_and_reference_view() -> None:
    candidates = [_candidate(), _candidate((100, 100, 150, 160))]
    embeddings = np.array([[0.6, 0.8], [0.99, 0.01]], dtype=np.float32)

    match = SimilarityMatcher().match(
        candidates,
        embeddings,
        _references(),
        threshold=0.9,
    )

    assert match is not None
    assert match.candidate.xyxy == (100, 100, 150, 160)
    assert match.reference_view == "front"
    assert match.target_name == "Target part"


def test_similarity_matcher_rejects_below_threshold() -> None:
    match = SimilarityMatcher().match(
        [_candidate()],
        np.array([[0.6, 0.8]], dtype=np.float32),
        _references(),
        threshold=0.9,
    )
    assert match is None


def test_tracker_keeps_id_smooths_box_and_expires() -> None:
    tracker = TargetTracker(max_misses=1)
    first = TargetMatch("o1", "Part", _candidate(), 0.95, "r1", "front")
    second = TargetMatch(
        "o1",
        "Part",
        _candidate((20, 30, 60, 80)),
        0.96,
        "r1",
        "front",
    )

    tracked_first = tracker.update(first, stability=0.5)
    tracked_second = tracker.update(second, stability=0.5)

    assert tracked_second.track_id == tracked_first.track_id
    assert tracked_second.candidate.xyxy == (15, 25, 55, 75)
    assert tracker.miss().tracking_only is True
    assert tracker.miss() is None
