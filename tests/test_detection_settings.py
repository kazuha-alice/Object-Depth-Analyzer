from video_enhancer.config.settings import AppSettings


def test_requested_detection_environment_aliases_take_effect(monkeypatch) -> None:
    monkeypatch.setenv("DETR_MODEL_ID", "example/custom-detr")
    monkeypatch.setenv("DETECTION_CONFIDENCE_THRESHOLD", "0.73")
    monkeypatch.setenv("REFERENCE_SIMILARITY_THRESHOLD", "0.84")
    monkeypatch.setenv("INFERENCE_FRAME_INTERVAL", "4")
    monkeypatch.setenv("MAX_REFERENCE_IMAGES", "9")
    monkeypatch.setenv("DEVICE", "cpu")

    detection = AppSettings.from_environment().detection

    assert detection.model_id == "example/custom-detr"
    assert detection.confidence == 0.73
    assert detection.similarity_threshold == 0.84
    assert detection.inference_frame_interval == 4
    assert detection.max_reference_images == 9
    assert detection.device == "cpu"
