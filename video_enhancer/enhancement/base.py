import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

from abc import ABC, abstractmethod

from video_enhancer.core.models import BgrFrame


class FrameEnhancer(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def process(self, frame: BgrFrame) -> BgrFrame:
        raise NotImplementedError

    def close(self) -> None:
        return None
