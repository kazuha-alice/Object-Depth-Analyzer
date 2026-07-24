from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable, TypeVar

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from transformers import AutoImageProcessor, DetrForSegmentation

from video_enhancer.config.settings import DetectionSettings
from video_enhancer.detection.schemas import CandidateDetection

LOGGER = logging.getLogger(__name__)
T = TypeVar("T")


def resolve_device(requested: str, *, cuda_available: bool | None = None) -> torch.device:
    available = torch.cuda.is_available() if cuda_available is None else cuda_available
    value = requested.strip().lower()
    if value in {"", "auto"}:
        return torch.device("cuda:0" if available else "cpu")
    if value.startswith("cuda") or value.isdigit():
        if not available:
            LOGGER.warning("CUDA device %r requested but unavailable; using CPU", requested)
            return torch.device("cpu")
        return torch.device(f"cuda:{value}" if value.isdigit() else value)
    return torch.device(value)


def _box_iou(
    left: tuple[int, int, int, int],
    right: tuple[int, int, int, int],
) -> float:
    lx1, ly1, lx2, ly2 = left
    rx1, ry1, rx2, ry2 = right
    ix1, iy1 = max(lx1, rx1), max(ly1, ry1)
    ix2, iy2 = min(lx2, rx2), min(ly2, ry2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    left_area = max(0, lx2 - lx1) * max(0, ly2 - ly1)
    right_area = max(0, rx2 - rx1) * max(0, ry2 - ry1)
    union = left_area + right_area - intersection
    return 0.0 if union <= 0 else intersection / union


def suppress_duplicate_candidates(
    candidates: list[CandidateDetection],
    iou_threshold: float,
    maximum: int,
) -> list[CandidateDetection]:
    kept: list[CandidateDetection] = []
    for candidate in sorted(candidates, key=lambda item: item.confidence, reverse=True):
        if any(_box_iou(candidate.xyxy, existing.xyxy) > iou_threshold for existing in kept):
            continue
        kept.append(candidate)
        if len(kept) >= maximum:
            break
    return kept


class DetrModelService:
    """Loads DETR once and serializes inference/embedding access to the model."""

    def __init__(self, settings: DetectionSettings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._device = resolve_device(settings.device)
        self._compute_dtype = (
            torch.float16
            if self._device.type == "cuda" and settings.use_fp16
            else torch.float32
        )
        source = self._resolve_source()

        LOGGER.info("Loading DETR processor from %s", source)
        self._processor = AutoImageProcessor.from_pretrained(source)
        LOGGER.info("Loading DETR panoptic model from %s", source)
        self._model = DetrForSegmentation.from_pretrained(
            source,
            low_cpu_mem_usage=True,
        ).eval()
        try:
            self._move_model(self._device)
        except RuntimeError:
            if self._device.type != "cuda":
                raise
            LOGGER.exception(
                "Could not initialize DETR on CUDA; falling back to CPU"
            )
            self._move_model(torch.device("cpu"))
        self.names = {
            int(key): str(value)
            for key, value in self._model.config.id2label.items()
        }
        LOGGER.info(
            "DETR ready: model=%s device=%s precision=%s",
            settings.model_id,
            self._device,
            str(self._compute_dtype).replace("torch.", ""),
        )

    def _resolve_source(self) -> str:
        local = Path(self._settings.model_directory)
        required = (
            local / "config.json",
            local / "preprocessor_config.json",
        )
        if all(path.is_file() for path in required) and any(
            (local / filename).is_file()
            for filename in ("model.safetensors", "pytorch_model.bin")
        ):
            return str(local)
        return self._settings.model_id

    @property
    def name(self) -> str:
        return f"{self._settings.model_id}:{self._device.type}:resnet-embedding"

    @property
    def device(self) -> torch.device:
        return self._device

    def _move_model(self, device: torch.device) -> None:
        self._device = device
        self._compute_dtype = (
            torch.float16
            if device.type == "cuda" and self._settings.use_fp16
            else torch.float32
        )
        self._model.to(device=device, dtype=self._compute_dtype)
        self._model.eval()
        self._model.requires_grad_(False)

    def _fallback_to_cpu(self, exc: RuntimeError) -> None:
        if self._device.type != "cuda":
            raise exc
        LOGGER.exception("DETR CUDA operation failed; retrying on CPU")
        try:
            self._model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            self._move_model(torch.device("cpu"))

    def _with_cpu_fallback(self, operation: Callable[[], T]) -> T:
        try:
            return operation()
        except RuntimeError as exc:
            if self._device.type != "cuda":
                raise
            self._fallback_to_cpu(exc)
            return operation()

    def _inputs(self, rgb_images: list[np.ndarray], input_size: int) -> dict[str, torch.Tensor]:
        encoded = self._processor(
            images=rgb_images,
            return_tensors="pt",
            size={
                "shortest_edge": input_size,
                "longest_edge": max(input_size, int(round(input_size * 1.67))),
            },
        )
        return {
            key: value.to(
                device=self._device,
                dtype=self._compute_dtype if key == "pixel_values" else value.dtype,
                non_blocking=self._device.type == "cuda",
            )
            for key, value in encoded.items()
            if isinstance(value, torch.Tensor)
        }

    def detect(
        self,
        frame_bgr: np.ndarray,
        *,
        confidence_threshold: float,
        nms_iou_threshold: float,
        maximum_candidates: int,
    ) -> list[CandidateDetection]:
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        def operation() -> list[CandidateDetection]:
            inputs = self._inputs([rgb], self._settings.input_size)
            with torch.inference_mode():
                outputs = self._model(**inputs)
                result = self._processor.post_process_object_detection(
                    outputs,
                    threshold=confidence_threshold,
                    target_sizes=[(height, width)],
                )[0]

            candidates: list[CandidateDetection] = []
            for score, label, box in zip(
                result["scores"],
                result["labels"],
                result["boxes"],
                strict=True,
            ):
                x1, y1, x2, y2 = (int(round(float(value))) for value in box)
                x1 = min(max(x1, 0), width - 1)
                y1 = min(max(y1, 0), height - 1)
                x2 = min(max(x2, x1 + 1), width)
                y2 = min(max(y2, y1 + 1), height)
                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue
                class_id = int(label)
                candidates.append(
                    CandidateDetection(
                        class_id=class_id,
                        class_name=self.names.get(class_id, str(class_id)),
                        confidence=float(score),
                        xyxy=(x1, y1, x2, y2),
                    )
                )
            return suppress_duplicate_candidates(
                candidates,
                iou_threshold=nms_iou_threshold,
                maximum=maximum_candidates,
            )

        with self._lock:
            return self._with_cpu_fallback(operation)

    def embed(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        if not images_bgr:
            return np.empty((0, 0), dtype=np.float32)
        rgb_images = [
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            for image in images_bgr
        ]

        def operation() -> np.ndarray:
            inputs = self._inputs(rgb_images, self._settings.embedding_input_size)
            pixel_values = inputs["pixel_values"]
            pixel_mask = inputs.get("pixel_mask")
            if pixel_mask is None:
                pixel_mask = torch.ones(
                    pixel_values.shape[:1] + pixel_values.shape[-2:],
                    device=self._device,
                    dtype=torch.long,
                )
            with torch.inference_mode():
                features = self._model.detr.model.backbone(pixel_values, pixel_mask)
                feature_map, valid_mask = features[-1]
                weights = valid_mask.unsqueeze(1).to(feature_map.dtype)
                pooled = (feature_map * weights).sum(dim=(2, 3))
                pooled /= weights.sum(dim=(2, 3)).clamp_min(1.0)
                pooled = functional.normalize(pooled.float(), dim=1)
            return pooled.cpu().numpy().astype(np.float32, copy=False)

        with self._lock:
            return self._with_cpu_fallback(operation)

    def close(self) -> None:
        with self._lock:
            if hasattr(self, "_model"):
                self._model.to("cpu")
                del self._model
            if hasattr(self, "_processor"):
                del self._processor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
