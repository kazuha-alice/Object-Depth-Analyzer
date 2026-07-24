import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class DetectionStatus(StrEnum):
    DISABLED = "disabled"
    LOADING = "loading"
    READY = "ready"
    WAITING_FOR_ROI = "waiting_for_roi"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class ObjectMeasurement:
    distance_m: float
    width_m: float
    height_m: float
    depth_m: float
    center_camera_xyz_m: tuple[float, float, float]
    valid_depth_ratio: float
    cuboid_points_2d: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class ObjectDetection:
    detection_id: int
    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[int, int, int, int]
    measurement: ObjectMeasurement | None


@dataclass(frozen=True, slots=True)
class DetectionPacket:
    detections: tuple[ObjectDetection, ...]
    source_sequence: int
    captured_at_ns: int
    published_at_ns: int
    inference_ms: float
    frame_width: int
    frame_height: int


def packet_to_dict(packet: DetectionPacket | None) -> dict[str, Any]:
    if packet is None:
        return {"detections": [], "source_sequence": -1, "inference_ms": 0.0}
    data = asdict(packet)
    return data
