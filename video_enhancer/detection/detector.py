import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import logging
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

from video_enhancer.config.settings import DetectionSettings
from video_enhancer.runtime.state import RuntimeSnapshot

LOGGER = logging.getLogger(__name__)


class YOLO26Detector:
    def __init__(self, settings: DetectionSettings) -> None:
        from ultralytics import YOLO # pyright: ignore[reportMissingImports]

        self._settings = settings
        model_directory = Path(settings.model_directory)
        model_directory.mkdir(parents=True, exist_ok=True)
        local_model = model_directory / settings.model_filename

        if not local_model.exists():
            try:
                LOGGER.info(
                    "Downloading YOLO26 from Hugging Face: %s/%s",
                    settings.hf_repo_id,
                    settings.model_filename,
                )
                downloaded = hf_hub_download(
                    repo_id=settings.hf_repo_id,
                    filename=settings.model_filename,
                    local_dir=str(model_directory),
                )
                local_model = Path(downloaded)
            except Exception:
                LOGGER.exception(
                    "Hugging Face download failed; falling back to the official "
                    "Ultralytics automatic model download"
                )
                local_model = Path(settings.model_filename)

        self._model = YOLO(str(local_model))
        self.names: dict[int, str] = {
            int(key): str(value) for key, value in self._model.names.items()
        }
        LOGGER.info("YOLO26 ready: %s", local_model)

    @property
    def name(self) -> str:
        return self._settings.model_filename

    def _class_ids(self, class_filter: str) -> list[int] | None:
        names = [item.strip().lower() for item in class_filter.split(",") if item.strip()]
        if not names:
            return None
        reverse = {name.lower(): class_id for class_id, name in self.names.items()}
        ids = [reverse[name] for name in names if name in reverse]
        return ids or None

    def predict(
        self,
        image_bgr: np.ndarray,
        controls: RuntimeSnapshot,
    ) -> list[tuple[int, str, float, tuple[int, int, int, int]]]:
        results = self._model.predict(
            source=image_bgr,
            imgsz=self._settings.input_size,
            conf=controls.detection_confidence,
            iou=controls.detection_iou,
            max_det=controls.detection_max_detections,
            classes=self._class_ids(controls.detection_class_filter),
            device=self._settings.device,
            half=self._settings.use_fp16,
            verbose=False,
        )
        detections: list[tuple[int, str, float, tuple[int, int, int, int]]] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(np.int32)
        for box, confidence, class_id in zip(xyxy, confidences, classes, strict=True):
            x1, y1, x2, y2 = [int(round(value)) for value in box]
            detections.append(
                (
                    int(class_id),
                    self.names.get(int(class_id), str(class_id)),
                    float(confidence),
                    (x1, y1, x2, y2),
                )
            )
        return detections

    def close(self) -> None:
        if hasattr(self, "_model"):
            del self._model
