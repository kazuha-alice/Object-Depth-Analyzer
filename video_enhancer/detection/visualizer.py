import cv2
import numpy as np

from video_enhancer.detection.models import DetectionPacket
from video_enhancer.detection.roi import normalized_polygon_to_pixels
from video_enhancer.runtime.state import RuntimeSnapshot


_CUBOID_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def _label_box(frame: np.ndarray, text: str, origin: tuple[int, int]) -> None:
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    y1 = max(0, y - height - baseline - 8)
    cv2.rectangle(frame, (x, y1), (min(frame.shape[1] - 1, x + width + 10), y), (8, 14, 25), -1)
    cv2.putText(frame, text, (x + 5, y - baseline - 3), font, scale, (235, 245, 255), thickness, cv2.LINE_AA)


def render_detections(
    frame_bgr: np.ndarray,
    packet: DetectionPacket | None,
    controls: RuntimeSnapshot,
) -> np.ndarray:
    output = frame_bgr.copy()
    height, width = output.shape[:2]
    polygon = normalized_polygon_to_pixels(controls.roi_points, width, height)
    if polygon is not None:
        overlay = output.copy()
        cv2.fillPoly(overlay, [polygon], (35, 205, 180))
        output = cv2.addWeighted(overlay, 0.10, output, 0.90, 0.0)
        cv2.polylines(output, [polygon], True, (80, 255, 218), 2, cv2.LINE_AA)
        for point in polygon:
            cv2.circle(output, tuple(int(value) for value in point), 4, (235, 255, 250), -1, cv2.LINE_AA)

    if packet is None:
        return output

    for detection in packet.detections:
        x1, y1, x2, y2 = detection.xyxy
        color = (64, 235, 196)
        if controls.detection_show_2d_box:
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        measurement = detection.measurement
        if controls.detection_show_3d_box and measurement is not None and len(measurement.cuboid_points_2d) == 8:
            points = measurement.cuboid_points_2d
            for start, end in _CUBOID_EDGES:
                cv2.line(output, points[start], points[end], (62, 174, 255), 2, cv2.LINE_AA)
            for point in points:
                cv2.circle(output, point, 3, (255, 225, 112), -1, cv2.LINE_AA)

        if controls.detection_show_labels:
            tracking = " track" if detection.tracking_only else ""
            text = (
                f"{detection.class_name}"
                f" [{detection.detr_class_name}]"
                f" det {detection.confidence:.2f}"
                f" sim {detection.similarity:.2f}"
                f" view {detection.matched_reference_view}{tracking}"
            )
            if measurement is not None:
                text += (
                    f" | {measurement.distance_m:.2f}m"
                    f" | {measurement.width_m:.2f}x{measurement.height_m:.2f}x{measurement.depth_m:.2f}m"
                )
            _label_box(output, text, (max(0, x1), max(18, y1)))
    return output
