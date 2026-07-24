import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value is None else int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value is None else float(value)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_any(names: tuple[str, ...], default: str) -> str:
    for name in names:
        value = os.getenv(name)
        if value is not None:
            return value
    return default


def _env_any_int(names: tuple[str, ...], default: int) -> int:
    return int(_env_any(names, str(default)))


def _env_any_float(names: tuple[str, ...], default: float) -> float:
    return float(_env_any(names, str(default)))


def _env_any_bool(names: tuple[str, ...], default: bool) -> bool:
    value = _env_any(names, "true" if default else "false")
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True, slots=True)
class CameraSettings:
    index: int = 0
    backend: str = "dshow"
    width: int = 1280
    height: int = 720
    fps: int = 30
    fourcc: str = "MJPG"
    read_failure_limit: int = 30
    auto_exposure: bool = False
    exposure: float = -6.0


@dataclass(frozen=True, slots=True)
class EnhancementSettings:
    backend: str = "torch"
    output_width: int = 1280
    output_height: int = 720
    denoise_strength: float = 0.08
    sharpen_amount: float = 0.38
    contrast: float = 1.10
    gamma: float = 0.98
    white_balance: bool = True
    saturation: float = 1.20
    vibrance: float = 0.32
    resize_mode: str = "bilinear"
    use_fp16: bool = True
    allow_cpu_fallback: bool = True


@dataclass(frozen=True, slots=True)
class DepthSettings:
    enabled: bool = True
    model_id: str = "Intel/zoedepth-nyu"
    target_fps: float = 15.0
    use_fp16: bool = False
    use_flip: bool = False
    input_height: int = 320
    input_width: int = 448
    temporal_alpha: float = 0.55
    calibration_scale: float = 1.0
    calibration_bias_meters: float = 0.0
    visual_min_meters: float = 0.30
    visual_max_meters: float = 10.0
    palette: str = "turbo"
    inference_failure_limit: int = 3


@dataclass(frozen=True, slots=True)
class DetectionSettings:
    enabled: bool = True
    model_id: str = "facebook/detr-resnet-50-panoptic"
    model_directory: str = "models/facebook/detr-resnet-50-panoptic"
    target_fps: float = 10.0
    confidence: float = 0.70
    similarity_threshold: float = 0.80
    iou: float = 0.50
    tracking_stability: float = 0.65
    inference_frame_interval: int = 3
    input_size: int = 640
    embedding_input_size: int = 384
    max_detections: int = 20
    device: str = "auto"
    use_fp16: bool = False
    show_2d_box: bool = True
    show_3d_box: bool = True
    show_labels: bool = True
    reference_store_directory: str = "data/object_references"
    max_reference_images: int = 12
    reference_min_crop_pixels: int = 48
    reference_min_sharpness: float = 8.0
    reference_duplicate_similarity: float = 0.995
    tracking_max_misses: int = 5
    maximum_depth_sequence_gap: int = 12
    inference_failure_limit: int = 3


@dataclass(frozen=True, slots=True)
class GeometrySettings:
    horizontal_fov_degrees: float = 78.0
    fx_pixels: float = 0.0
    fy_pixels: float = 0.0
    cx_pixels: float = -1.0
    cy_pixels: float = -1.0
    box_inner_margin_ratio: float = 0.10
    depth_low_percentile: float = 15.0
    depth_high_percentile: float = 85.0
    minimum_valid_depth_pixels: int = 48
    maximum_measurement_meters: float = 30.0
    minimum_depth_extent_meters: float = 0.04


@dataclass(frozen=True, slots=True)
class PreviewSettings:
    window_name: str = "AXION RGB + ZoeDepth + DETR Target Matching"
    mode: str = "side_by_side"
    show_overlay: bool = True
    wait_key_ms: int = 1
    max_width: int = 1920


@dataclass(frozen=True, slots=True)
class WebSettings:
    host: str = "127.0.0.1"
    port: int = 8080
    open_browser: bool = True
    jpeg_quality: int = 82
    stream_fps: float = 30.0
    telemetry_fps: float = 8.0
    depth_overlay_alpha: float = 0.30


@dataclass(frozen=True, slots=True)
class RuntimeSettings:
    log_level: str = "INFO"
    frame_wait_timeout_seconds: float = 1.0


@dataclass(frozen=True, slots=True)
class AppSettings:
    camera: CameraSettings = field(default_factory=CameraSettings)
    enhancement: EnhancementSettings = field(default_factory=EnhancementSettings)
    depth: DepthSettings = field(default_factory=DepthSettings)
    detection: DetectionSettings = field(default_factory=DetectionSettings)
    geometry: GeometrySettings = field(default_factory=GeometrySettings)
    preview: PreviewSettings = field(default_factory=PreviewSettings)
    web: WebSettings = field(default_factory=WebSettings)
    runtime: RuntimeSettings = field(default_factory=RuntimeSettings)

    @classmethod
    def from_environment(cls) -> "AppSettings":
        return cls(
            camera=CameraSettings(
                index=_env_int("VIDEO_CAMERA_INDEX", 0),
                backend=os.getenv("VIDEO_CAMERA_BACKEND", "dshow"),
                width=_env_int("VIDEO_CAMERA_WIDTH", 1280),
                height=_env_int("VIDEO_CAMERA_HEIGHT", 720),
                fps=_env_int("VIDEO_CAMERA_FPS", 30),
                fourcc=os.getenv("VIDEO_CAMERA_FOURCC", "MJPG"),
                auto_exposure=_env_bool("VIDEO_CAMERA_AUTO_EXPOSURE", False),
                exposure=_env_float("VIDEO_CAMERA_EXPOSURE", -6.0),
            ),
            enhancement=EnhancementSettings(
                backend=os.getenv("VIDEO_ENHANCER_BACKEND", "torch"),
                output_width=_env_int("VIDEO_OUTPUT_WIDTH", 1280),
                output_height=_env_int("VIDEO_OUTPUT_HEIGHT", 720),
                denoise_strength=_env_float("VIDEO_DENOISE_STRENGTH", 0.08),
                sharpen_amount=_env_float("VIDEO_SHARPEN_AMOUNT", 0.38),
                contrast=_env_float("VIDEO_CONTRAST", 1.10),
                gamma=_env_float("VIDEO_GAMMA", 0.98),
                white_balance=_env_bool("VIDEO_WHITE_BALANCE", True),
                saturation=_env_float("VIDEO_SATURATION", 1.20),
                vibrance=_env_float("VIDEO_VIBRANCE", 0.32),
                resize_mode=os.getenv("VIDEO_RESIZE_MODE", "bilinear"),
                use_fp16=_env_bool("VIDEO_USE_FP16", True),
            ),
            depth=DepthSettings(
                enabled=_env_bool("VIDEO_DEPTH_ENABLED", True),
                model_id=os.getenv("VIDEO_DEPTH_MODEL_ID", "Intel/zoedepth-nyu"),
                target_fps=_env_float("VIDEO_DEPTH_TARGET_FPS", 15.0),
                use_fp16=_env_bool("VIDEO_DEPTH_USE_FP16", False),
                use_flip=_env_bool("VIDEO_DEPTH_USE_FLIP", False),
                input_height=_env_int("VIDEO_DEPTH_INPUT_HEIGHT", 320),
                input_width=_env_int("VIDEO_DEPTH_INPUT_WIDTH", 448),
                temporal_alpha=_env_float("VIDEO_DEPTH_TEMPORAL_ALPHA", 0.55),
                calibration_scale=_env_float("VIDEO_DEPTH_CALIBRATION_SCALE", 1.0),
                calibration_bias_meters=_env_float("VIDEO_DEPTH_CALIBRATION_BIAS_METERS", 0.0),
                visual_min_meters=_env_float("VIDEO_DEPTH_VISUAL_MIN_METERS", 0.30),
                visual_max_meters=_env_float("VIDEO_DEPTH_VISUAL_MAX_METERS", 10.0),
                palette=os.getenv("VIDEO_DEPTH_PALETTE", "turbo").lower(),
            ),
            detection=DetectionSettings(
                enabled=_env_bool("VIDEO_DETECTION_ENABLED", True),
                model_id=_env_any(
                    ("DETR_MODEL_ID", "VIDEO_DETR_MODEL_ID"),
                    "facebook/detr-resnet-50-panoptic",
                ),
                model_directory=_env_any(
                    ("VIDEO_DETR_MODEL_DIRECTORY",),
                    "models/facebook/detr-resnet-50-panoptic",
                ),
                target_fps=_env_float("VIDEO_DETECTION_TARGET_FPS", 10.0),
                confidence=_env_any_float(
                    (
                        "DETECTION_CONFIDENCE_THRESHOLD",
                        "VIDEO_DETECTION_CONFIDENCE_THRESHOLD",
                        "VIDEO_DETECTION_CONFIDENCE",
                    ),
                    0.70,
                ),
                similarity_threshold=_env_any_float(
                    (
                        "REFERENCE_SIMILARITY_THRESHOLD",
                        "VIDEO_REFERENCE_SIMILARITY_THRESHOLD",
                    ),
                    0.80,
                ),
                iou=_env_any_float(
                    ("VIDEO_DETECTION_NMS_IOU", "VIDEO_DETECTION_IOU"),
                    0.50,
                ),
                tracking_stability=_env_float("VIDEO_DETECTION_TRACKING_STABILITY", 0.65),
                inference_frame_interval=_env_any_int(
                    ("INFERENCE_FRAME_INTERVAL", "VIDEO_INFERENCE_FRAME_INTERVAL"),
                    3,
                ),
                input_size=_env_int("VIDEO_DETR_INPUT_SIZE", 640),
                embedding_input_size=_env_int("VIDEO_REFERENCE_EMBEDDING_INPUT_SIZE", 384),
                max_detections=_env_int("VIDEO_DETECTION_MAX_CANDIDATES", 20),
                device=_env_any(("DEVICE", "VIDEO_DETECTION_DEVICE"), "auto"),
                use_fp16=_env_any_bool(("VIDEO_DETR_USE_FP16",), False),
                show_2d_box=_env_bool("VIDEO_DETECTION_SHOW_2D_BOX", True),
                show_3d_box=_env_bool("VIDEO_DETECTION_SHOW_3D_BOX", True),
                show_labels=_env_bool("VIDEO_DETECTION_SHOW_LABELS", True),
                reference_store_directory=os.getenv(
                    "VIDEO_REFERENCE_STORE_DIRECTORY",
                    "data/object_references",
                ),
                max_reference_images=_env_any_int(
                    ("MAX_REFERENCE_IMAGES", "VIDEO_MAX_REFERENCE_IMAGES"),
                    12,
                ),
                reference_min_crop_pixels=_env_int("VIDEO_REFERENCE_MIN_CROP_PIXELS", 48),
                reference_min_sharpness=_env_float("VIDEO_REFERENCE_MIN_SHARPNESS", 8.0),
                reference_duplicate_similarity=_env_float(
                    "VIDEO_REFERENCE_DUPLICATE_SIMILARITY",
                    0.995,
                ),
                tracking_max_misses=_env_int("VIDEO_DETECTION_TRACKING_MAX_MISSES", 5),
                maximum_depth_sequence_gap=_env_int(
                    "VIDEO_DETECTION_MAX_DEPTH_SEQUENCE_GAP",
                    12,
                ),
            ),
            geometry=GeometrySettings(
                horizontal_fov_degrees=_env_float("VIDEO_CAMERA_HORIZONTAL_FOV", 78.0),
                fx_pixels=_env_float("VIDEO_CAMERA_FX", 0.0),
                fy_pixels=_env_float("VIDEO_CAMERA_FY", 0.0),
                cx_pixels=_env_float("VIDEO_CAMERA_CX", -1.0),
                cy_pixels=_env_float("VIDEO_CAMERA_CY", -1.0),
            ),
            preview=PreviewSettings(
                mode=os.getenv("VIDEO_PREVIEW_MODE", "side_by_side"),
                show_overlay=_env_bool("VIDEO_PREVIEW_OVERLAY", True),
                max_width=_env_int("VIDEO_PREVIEW_MAX_WIDTH", 1920),
            ),
            web=WebSettings(
                host=os.getenv("VIDEO_WEB_HOST", "127.0.0.1"),
                port=_env_int("VIDEO_WEB_PORT", 8080),
                open_browser=_env_bool("VIDEO_WEB_OPEN_BROWSER", True),
                jpeg_quality=_env_int("VIDEO_WEB_JPEG_QUALITY", 82),
                stream_fps=_env_float("VIDEO_WEB_STREAM_FPS", 30.0),
                telemetry_fps=_env_float("VIDEO_WEB_TELEMETRY_FPS", 8.0),
                depth_overlay_alpha=_env_float("VIDEO_WEB_DEPTH_OVERLAY_ALPHA", 0.30),
            ),
            runtime=RuntimeSettings(
                log_level=os.getenv("VIDEO_LOG_LEVEL", "INFO"),
            ),
        )
