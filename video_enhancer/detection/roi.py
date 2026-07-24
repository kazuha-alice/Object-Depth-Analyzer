import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class RoiCrop:
    image: np.ndarray
    offset_x: int
    offset_y: int
    polygon_pixels: np.ndarray | None


def normalized_polygon_to_pixels(
    points: tuple[tuple[float, float], ...],
    width: int,
    height: int,
) -> np.ndarray | None:
    if len(points) < 3:
        return None
    pixel_points = [
        (
            min(max(int(round(x * (width - 1))), 0), width - 1),
            min(max(int(round(y * (height - 1))), 0), height - 1),
        )
        for x, y in points
    ]
    return np.asarray(pixel_points, dtype=np.int32)


def crop_to_polygon(
    frame: np.ndarray,
    points: tuple[tuple[float, float], ...],
    padding: int = 12,
) -> RoiCrop:
    height, width = frame.shape[:2]
    polygon = normalized_polygon_to_pixels(points, width, height)
    if polygon is None:
        return RoiCrop(frame, 0, 0, None)

    x, y, w, h = cv2.boundingRect(polygon)
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(width, x + w + padding)
    y2 = min(height, y + h + padding)
    crop = frame[y1:y2, x1:x2].copy()

    local_polygon = polygon - np.array([x1, y1], dtype=np.int32)
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [local_polygon], 255)
    neutral = np.full_like(crop, 114)
    crop = np.where(mask[..., None] == 255, crop, neutral)
    return RoiCrop(crop, x1, y1, polygon)


def box_center_inside_polygon(
    xyxy: tuple[int, int, int, int],
    polygon_pixels: np.ndarray | None,
) -> bool:
    if polygon_pixels is None:
        return True
    x1, y1, x2, y2 = xyxy
    center = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
    return cv2.pointPolygonTest(polygon_pixels.astype(np.float32), center, False) >= 0
