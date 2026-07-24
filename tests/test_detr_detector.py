import torch
from types import MethodType

from video_enhancer.detection.detr_detector import (
    DetrModelService,
    resolve_device,
    suppress_duplicate_candidates,
)
from video_enhancer.detection.schemas import CandidateDetection


def _candidate(confidence: float, xyxy: tuple[int, int, int, int]):
    return CandidateDetection(
        class_id=1,
        class_name="candidate",
        confidence=confidence,
        xyxy=xyxy,
    )


def test_resolve_device_uses_cpu_when_cuda_is_unavailable() -> None:
    assert resolve_device("auto", cuda_available=False) == torch.device("cpu")
    assert resolve_device("cuda:0", cuda_available=False) == torch.device("cpu")


def test_duplicate_suppression_is_class_agnostic_and_confidence_ordered() -> None:
    candidates = [
        _candidate(0.72, (2, 2, 42, 42)),
        _candidate(0.95, (0, 0, 40, 40)),
        _candidate(0.80, (100, 100, 140, 140)),
    ]

    kept = suppress_duplicate_candidates(candidates, iou_threshold=0.5, maximum=10)

    assert [candidate.confidence for candidate in kept] == [0.95, 0.80]


def test_duplicate_suppression_honors_maximum() -> None:
    candidates = [
        _candidate(0.90, (0, 0, 20, 20)),
        _candidate(0.80, (30, 30, 50, 50)),
    ]

    assert len(suppress_duplicate_candidates(candidates, 0.5, maximum=1)) == 1


def test_cuda_runtime_error_retries_operation_after_cpu_fallback() -> None:
    service = DetrModelService.__new__(DetrModelService)
    service._device = torch.device("cuda:0")
    calls = 0

    def fallback(instance, _error):
        instance._device = torch.device("cpu")

    service._fallback_to_cpu = MethodType(fallback, service)

    def operation():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("simulated CUDA failure")
        return "retried"

    assert service._with_cpu_fallback(operation) == "retried"
    assert service.device == torch.device("cpu")
    assert calls == 2
