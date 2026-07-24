import numpy as np
import pytest

from video_enhancer.config.settings import DetectionSettings
from video_enhancer.detection.feature_extractor import ResNetFeatureExtractor


class FakeModelService:
    def embed(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        return np.ones((len(images_bgr), 4), dtype=np.float32) / 2.0


def test_feature_extractor_validates_and_batches_reference_crops() -> None:
    settings = DetectionSettings(
        reference_min_crop_pixels=32,
        reference_min_sharpness=1.0,
    )
    extractor = ResNetFeatureExtractor(FakeModelService(), settings)
    sharp = np.zeros((48, 48, 3), dtype=np.uint8)
    sharp[:, ::2] = 255

    assert extractor.validate_crop(sharp) > 0.0
    assert extractor.extract_many([sharp, sharp]).shape == (2, 4)


def test_feature_extractor_rejects_small_and_flat_crops() -> None:
    settings = DetectionSettings(
        reference_min_crop_pixels=32,
        reference_min_sharpness=1.0,
    )
    extractor = ResNetFeatureExtractor(FakeModelService(), settings)

    with pytest.raises(ValueError, match="at least"):
        extractor.validate_crop(np.zeros((20, 20, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="blurred"):
        extractor.validate_crop(np.full((48, 48, 3), 120, dtype=np.uint8))
