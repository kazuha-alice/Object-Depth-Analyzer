import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import cv2
import numpy as np

from video_enhancer.core.models import BgrFrame
from video_enhancer.depth.models import DepthMap


_PALETTE_CODES = {
    "turbo": cv2.COLORMAP_TURBO,
    "inferno": cv2.COLORMAP_INFERNO,
    "jet": cv2.COLORMAP_JET,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "magma": cv2.COLORMAP_MAGMA,
}


def _repair_visualization_depth(depth_meters: DepthMap) -> np.ndarray:
    repaired = depth_meters.astype(np.float32, copy=True)
    invalid = ~np.isfinite(repaired) | (repaired <= 0.01)
    valid = repaired[~invalid]
    if valid.size == 0:
        return np.zeros_like(repaired, dtype=np.float32)

    temporary = repaired.copy()
    temporary[invalid] = float(np.median(valid))
    local_median = cv2.medianBlur(temporary, 5)
    repaired[invalid] = local_median[invalid]

    local_median = cv2.medianBlur(repaired, 5)
    difference = np.abs(repaired - local_median)
    ratio = repaired / np.maximum(local_median, 0.01)
    spikes = (difference > 2.0) & ((ratio > 2.5) | (ratio < 0.25))
    repaired[spikes] = local_median[spikes]
    return repaired


def depth_to_colormap(
    depth_meters: DepthMap,
    *,
    min_meters: float,
    max_meters: float,
    palette: str = "turbo",
) -> BgrFrame:
    """
    Temperature-style metric-depth map.

    Near objects are red/orange, middle ranges are yellow/green, and far
    objects are cyan/blue. The mapping uses the configured fixed metric range,
    so the legend remains physically meaningful from frame to frame.
    """
    if depth_meters.ndim != 2:
        raise ValueError(f"Expected 2-D depth map, received {depth_meters.shape!r}")
    if max_meters <= min_meters:
        raise ValueError("max_meters must be greater than min_meters")

    repaired = _repair_visualization_depth(depth_meters)
    normalized = (repaired - min_meters) / (max_meters - min_meters)
    normalized = np.clip(normalized, 0.0, 1.0)

    # OpenCV TURBO/JET place red at high scalar values. Invert depth so near
    # maps to red and far maps to blue.
    scalar = ((1.0 - normalized) * 255.0).astype(np.uint8)
    scalar = cv2.GaussianBlur(scalar, (3, 3), sigmaX=0.55, sigmaY=0.55)
    code = _PALETTE_CODES.get(palette.lower(), cv2.COLORMAP_TURBO)
    return cv2.applyColorMap(scalar, code) # pyright: ignore[reportReturnType]


def add_depth_legend(
    image: BgrFrame,
    *,
    min_meters: float,
    max_meters: float,
    palette: str = "turbo",
    ticks: int = 6,
) -> BgrFrame:
    """Add a vertical temperature bar with metric tick labels."""
    output = image.copy()
    height, width = output.shape[:2]
    margin = min(max(4, int(width * 0.012)), max(4, width // 5))
    bar_width = min(max(8, int(width * 0.018)), max(8, width // 4))
    top = max(2, int(height * 0.08))
    bottom = min(height - 2, int(height * 0.92))
    if bottom <= top:
        top, bottom = 0, height
    bar_height = max(1, bottom - top)

    gradient = np.linspace(255, 0, bar_height, dtype=np.uint8).reshape(-1, 1)
    gradient = np.repeat(gradient, bar_width, axis=1)
    code = _PALETTE_CODES.get(palette.lower(), cv2.COLORMAP_TURBO)
    colored = cv2.applyColorMap(gradient, code)

    x1 = width - margin - bar_width
    x2 = width - margin
    output[top:bottom, x1:x2] = colored
    cv2.rectangle(output, (x1 - 1, top - 1), (x2, bottom), (245, 248, 255), 1)

    safe_ticks = max(2, ticks)
    for index in range(safe_ticks):
        ratio = index / (safe_ticks - 1)
        y = int(top + ratio * (bar_height - 1))
        distance = min_meters + ratio * (max_meters - min_meters)
        cv2.line(output, (x1 - 6, y), (x1, y), (245, 248, 255), 1, cv2.LINE_AA)
        label = f"{distance:.1f} m"
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)[0]
        tx = max(4, x1 - text_size[0] - 10)
        ty = min(height - 4, max(text_size[1] + 2, y + text_size[1] // 2))
        cv2.putText(output, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (8, 12, 22), 3, cv2.LINE_AA)
        cv2.putText(output, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 248, 255), 1, cv2.LINE_AA)

    cv2.putText(output, "NEAR", (x1 - 2, max(18, top - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 248, 255), 1, cv2.LINE_AA)
    cv2.putText(output, "FAR", (x1 + 1, min(height - 5, bottom + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 248, 255), 1, cv2.LINE_AA)
    return output


def center_depth_meters(
    depth_meters: DepthMap,
    radius: int = 12,
    trim_fraction: float = 0.20,
) -> float:
    if depth_meters.ndim != 2:
        raise ValueError("Expected a 2-D depth map")
    height, width = depth_meters.shape
    cy, cx = height // 2, width // 2
    radius = max(2, min(radius, cx, cy, width - cx - 1, height - cy - 1))
    patch = depth_meters[cy - radius:cy + radius + 1, cx - radius:cx + radius + 1]
    valid = patch[np.isfinite(patch) & (patch > 0.01)]
    if valid.size < 16:
        return float("nan")
    trim = min(max(trim_fraction, 0.0), 0.40)
    if trim:
        low, high = np.quantile(valid, [trim, 1.0 - trim])
        trimmed = valid[(valid >= low) & (valid <= high)]
        if trimmed.size >= 8:
            valid = trimmed
    return float(np.median(valid))
