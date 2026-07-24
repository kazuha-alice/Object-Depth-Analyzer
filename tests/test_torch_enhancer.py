import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import numpy as np
import pytest
import torch

from video_enhancer.config.settings import AppSettings, EnhancementSettings
from video_enhancer.enhancement.torch_enhancer import TorchEnhancer
from video_enhancer.runtime.state import RuntimeControlStore


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU is required for TorchEnhancer.",
)
@pytest.mark.parametrize("use_fp16", [True, False])
def test_torch_enhancer_dtype_and_output(
    use_fp16: bool,
) -> None:
    settings = EnhancementSettings(
        backend="torch",
        output_width=320,
        output_height=180,
        denoise_strength=0.20,
        sharpen_amount=0.55,
        contrast=1.06,
        gamma=0.96,
        white_balance=True,
        use_fp16=use_fp16,
    )
    runtime = RuntimeControlStore(AppSettings(enhancement=settings))
    enhancer = TorchEnhancer(settings, runtime)

    try:
        input_frame = np.full(
            (72, 128, 3),
            127,
            dtype=np.uint8,
        )
        output = enhancer.process(input_frame)
    finally:
        enhancer.close()

    assert output.shape == (180, 320, 3)
    assert output.dtype == np.uint8
    assert output.flags["C_CONTIGUOUS"]
