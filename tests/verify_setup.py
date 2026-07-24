from __future__ import annotations

import sys

import av
import cv2
import numpy as np
import torch


def main() -> None:
    print(f"Python:       {sys.version}")
    print(f"NumPy:        {np.__version__}")
    print(f"OpenCV:       {cv2.__version__}")
    print(f"PyAV:         {av.__version__}")
    print(f"PyTorch:      {torch.__version__}")
    print(f"Torch CUDA:   {torch.version.cuda}")
    print(f"CUDA usable:  {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU:          {torch.cuda.get_device_name(0)}")
        print(
            f"VRAM:         "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GiB"
        )

    capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not capture.isOpened():
        raise RuntimeError("Could not open Logitech camera index 0.")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    capture.set(cv2.CAP_PROP_FPS, 30)

    ok, frame = capture.read()
    capture.release()

    if not ok or frame is None:
        raise RuntimeError("Camera opened, but no frame was received.")

    print(f"Camera frame: {frame.shape[1]}x{frame.shape[0]}")
    print("Environment verification passed.")


if __name__ == "__main__":
    main()