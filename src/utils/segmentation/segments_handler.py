import os
import numpy as np
from abc import ABC, abstractmethod

class SegmentsHandler(ABC):
    @abstractmethod
    def generate_segments(self, instance_path: str):
        """Save a segment map at the original page dimensions in segments.npz."""

    @staticmethod
    def _save_segments(segments: np.ndarray, directory: str):
        os.makedirs(directory, exist_ok=True)
        segments_path = os.path.join(directory, "segments.npz")
        np.savez_compressed(segments_path, segments=segments)
