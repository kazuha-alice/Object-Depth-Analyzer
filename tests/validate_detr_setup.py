r"""Opt-in end-to-end model smoke check.

Run:
    .\python.bat tests\validate_detr_setup.py
"""

from dataclasses import replace
from pathlib import Path
import argparse
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from video_enhancer.config.settings import DetectionSettings
from video_enhancer.detection.detr_detector import DetrModelService


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device",
        default="auto",
        help="DETR device (auto, cpu, cuda, or cuda index)",
    )
    args = parser.parse_args()
    settings = replace(
        DetectionSettings(),
        input_size=320,
        embedding_input_size=224,
        device=args.device,
    )
    service = DetrModelService(settings)
    try:
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        image[40:200, 80:240] = (30, 160, 230)
        embeddings = service.embed([image])
        candidates = service.detect(
            image,
            confidence_threshold=0.99,
            nms_iou_threshold=0.5,
            maximum_candidates=5,
        )
        assert embeddings.shape[0] == 1
        assert np.isfinite(embeddings).all()
        assert abs(float(np.linalg.norm(embeddings[0])) - 1.0) < 1e-4
        print(
            f"DETR smoke check passed on {service.device}; "
            f"embedding={embeddings.shape}, candidates={len(candidates)}"
        )
    finally:
        service.close()


if __name__ == "__main__":
    main()
