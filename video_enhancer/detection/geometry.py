import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import math
from dataclasses import dataclass

import numpy as np

from video_enhancer.config.settings import GeometrySettings
from video_enhancer.depth.models import DepthMap
from video_enhancer.detection.models import ObjectMeasurement


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


def resolve_intrinsics(width: int, height: int, settings: GeometrySettings) -> CameraIntrinsics:
    if settings.fx_pixels > 0.0:
        fx = settings.fx_pixels
    else:
        fx = width / (2.0 * math.tan(math.radians(settings.horizontal_fov_degrees) / 2.0))
    fy = settings.fy_pixels if settings.fy_pixels > 0.0 else fx
    cx = settings.cx_pixels if settings.cx_pixels >= 0.0 else (width - 1) / 2.0
    cy = settings.cy_pixels if settings.cy_pixels >= 0.0 else (height - 1) / 2.0
    return CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy)


def _project(point: tuple[float, float, float], intrinsics: CameraIntrinsics) -> tuple[int, int]:
    x, y, z = point
    z = max(z, 0.05)
    return (
        int(round(intrinsics.fx * x / z + intrinsics.cx)),
        int(round(intrinsics.fy * y / z + intrinsics.cy)),
    )


def _cuboid_points(
    center_xyz: tuple[float, float, float],
    dimensions: tuple[float, float, float],
    intrinsics: CameraIntrinsics,
) -> tuple[tuple[int, int], ...]:
    cx, cy, cz = center_xyz
    width, height, depth = dimensions
    x0, x1 = cx - width / 2.0, cx + width / 2.0
    y0, y1 = cy - height / 2.0, cy + height / 2.0
    z0, z1 = max(0.05, cz - depth / 2.0), max(0.06, cz + depth / 2.0)
    vertices = (
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    )
    return tuple(_project(vertex, intrinsics) for vertex in vertices)


def measure_detection(
    depth_meters: DepthMap,
    xyxy: tuple[int, int, int, int],
    *,
    frame_width: int,
    frame_height: int,
    settings: GeometrySettings,
) -> ObjectMeasurement | None:
    depth_height, depth_width = depth_meters.shape
    x1, y1, x2, y2 = xyxy
    x1 = min(max(x1, 0), frame_width - 1)
    y1 = min(max(y1, 0), frame_height - 1)
    x2 = min(max(x2, x1 + 1), frame_width)
    y2 = min(max(y2, y1 + 1), frame_height)

    dx1 = int(round(x1 * depth_width / frame_width))
    dy1 = int(round(y1 * depth_height / frame_height))
    dx2 = int(round(x2 * depth_width / frame_width))
    dy2 = int(round(y2 * depth_height / frame_height))
    margin_x = int((dx2 - dx1) * settings.box_inner_margin_ratio)
    margin_y = int((dy2 - dy1) * settings.box_inner_margin_ratio)
    dx1, dx2 = dx1 + margin_x, dx2 - margin_x
    dy1, dy2 = dy1 + margin_y, dy2 - margin_y
    if dx2 <= dx1 or dy2 <= dy1:
        return None

    patch = depth_meters[dy1:dy2, dx1:dx2]
    valid_mask = (
        np.isfinite(patch)
        & (patch > 0.03)
        & (patch < settings.maximum_measurement_meters)
    )
    valid = patch[valid_mask]
    if valid.size < settings.minimum_valid_depth_pixels:
        return None

    low = float(np.percentile(valid, settings.depth_low_percentile))
    high = float(np.percentile(valid, settings.depth_high_percentile))
    trimmed = valid[(valid >= low) & (valid <= high)]
    if trimmed.size >= settings.minimum_valid_depth_pixels // 2:
        valid = trimmed
    distance = float(np.median(valid))
    depth_extent = max(settings.minimum_depth_extent_meters, high - low)

    intrinsics = resolve_intrinsics(frame_width, frame_height, settings)
    pixel_width = max(1, x2 - x1)
    pixel_height = max(1, y2 - y1)
    width_m = pixel_width * distance / intrinsics.fx
    height_m = pixel_height * distance / intrinsics.fy
    center_u = (x1 + x2) / 2.0
    center_v = (y1 + y2) / 2.0
    center_x = (center_u - intrinsics.cx) * distance / intrinsics.fx
    center_y = (center_v - intrinsics.cy) * distance / intrinsics.fy
    center = (center_x, center_y, distance)
    cuboid = _cuboid_points(center, (width_m, height_m, depth_extent), intrinsics)
    return ObjectMeasurement(
        distance_m=distance,
        width_m=width_m,
        height_m=height_m,
        depth_m=depth_extent,
        center_camera_xyz_m=center,
        valid_depth_ratio=float(valid.size / patch.size),
        cuboid_points_2d=cuboid,
    )
