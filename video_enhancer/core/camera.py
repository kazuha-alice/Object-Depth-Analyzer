import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import logging
import threading
import time

import cv2

from video_enhancer.config.settings import CameraSettings
from video_enhancer.core.frame_buffer import LatestFrameBuffer
from video_enhancer.core.models import FramePacket

LOGGER = logging.getLogger(__name__)


class CameraCapture:
    def __init__(
        self,
        settings: CameraSettings,
        output: LatestFrameBuffer,
    ) -> None:
        self._settings = settings
        self._output = output
        self._capture: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._sequence = 0

    @staticmethod
    def _backend_id(name: str) -> int:
        backends = {
            "dshow": cv2.CAP_DSHOW,
            "msmf": cv2.CAP_MSMF,
            "any": cv2.CAP_ANY,
        }
        try:
            return backends[name.lower()]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported camera backend {name!r}. Use dshow, msmf, or any."
            ) from exc

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return

        capture = cv2.VideoCapture(
            self._settings.index,
            self._backend_id(self._settings.backend),
        )

        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                f"Could not open camera index {self._settings.index} "
                f"using backend {self._settings.backend}."
            )

        if len(self._settings.fourcc) == 4:
            capture.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*self._settings.fourcc), # pyright: ignore[reportAttributeAccessIssue]
            )

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._settings.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._settings.height)
        capture.set(cv2.CAP_PROP_FPS, self._settings.fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if self._settings.auto_exposure:
            capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        else:
            capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            capture.set(cv2.CAP_PROP_EXPOSURE, self._settings.exposure)

        self._capture = capture
        self._stop_event.clear()

        LOGGER.info(
            "Camera opened: actual=%sx%s@%.2f backend=%s fourcc=%s exposure=%.2f",
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            capture.get(cv2.CAP_PROP_FPS),
            self._settings.backend,
            self._settings.fourcc,
            capture.get(cv2.CAP_PROP_EXPOSURE),
        )

        self._thread = threading.Thread(
            target=self._capture_loop,
            name="camera-capture",
            daemon=True,
        )
        self._thread.start()

    def _capture_loop(self) -> None:
        failures = 0

        while not self._stop_event.is_set():
            capture = self._capture
            if capture is None:
                return

            ok, frame = capture.read()
            captured_at_ns = time.perf_counter_ns()

            if not ok or frame is None:
                failures += 1
                if failures >= self._settings.read_failure_limit:
                    LOGGER.error(
                        "Camera read failed %s consecutive times",
                        failures,
                    )
                    return
                time.sleep(0.005)
                continue

            failures = 0
            self._sequence += 1
            self._output.publish(
                FramePacket(
                    frame=frame, # pyright: ignore[reportArgumentType]
                    sequence=self._sequence,
                    captured_at_ns=captured_at_ns,
                    published_at_ns=captured_at_ns,
                )
            )

    def stop(self) -> None:
        self._stop_event.set()

        capture = self._capture
        self._capture = None
        if capture is not None:
            capture.release()

        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=2.0)

        self._output.close()
        LOGGER.info("Camera stopped")
