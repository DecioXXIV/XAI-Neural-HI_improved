import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple
from PIL import Image

class SegmentsHandler(ABC):
    def __call__(self, image: Image.Image | Tuple[int, int]) -> np.ndarray:
        return self.generate_segments(image)

    @abstractmethod
    def generate_segments(self, image: Image.Image | Tuple[int, int]) -> np.ndarray: pass
