import numpy as np
from math import lcm
from typing import Tuple
from PIL import Image

from src import SQ_PATCHES_BASE_DIMS
from src.utils.explain.segments_handler import SegmentsHandler

class SquarePatchesSegmentsHandler(SegmentsHandler):
    def __init__(self, patch_dim: int):
        self.reference_dim = self.get_reference_dim(patch_dim)
        self.patch_dim = patch_dim

    @staticmethod
    def get_reference_dim(patch_dim: int) -> int:
        base_dims = tuple(SQ_PATCHES_BASE_DIMS)
        if not any(base_dim % patch_dim == 0 for base_dim in base_dims): raise ValueError(f"'patch_dim' ({patch_dim}) must divide at least one valid base dimension: {tuple(base_dims)}.")

        # A shared reference keeps divisible patch sizes aligned across all valid bases.
        return lcm(*base_dims)

    def generate_segments(self, image_size: Image.Image | Tuple[int, int]) -> np.ndarray:
        """Label the visible patches of a centred grid; image_size is (width, height)."""
        if isinstance(image_size, Image.Image): width, height = image_size.size
        else:
            width, height = image_size
            if any(type(dim) is not int or dim <= 0 for dim in image_size):
                raise ValueError("'image_size' must contain positive integer width and height.")

        column_ids = self._get_axis_patch_ids(width)
        row_ids = self._get_axis_patch_ids(height)
        num_cols = int(column_ids[-1]) + 1
        max_segment_id = int(row_ids[-1]) * num_cols + int(column_ids[-1])
        dtype = np.int32 if max_segment_id <= np.iinfo(np.int32).max else np.int64

        column_ids = column_ids.astype(dtype, copy=False)
        row_ids = row_ids.astype(dtype, copy=False)
        return row_ids[:, None] * num_cols + column_ids[None, :]

    def _get_axis_patch_ids(self, dim: int) -> np.ndarray:
        virtual_dim = ((dim + self.reference_dim - 1) // self.reference_dim) * self.reference_dim
        # Floor on left/top assigns the remaining pixel of odd excess to right/bottom.
        offset = (virtual_dim - dim) // 2
        patch_ids = (np.arange(dim, dtype=np.int64) + offset) // self.patch_dim
        # Exclude fully clipped patches while keeping the visible IDs consecutive.
        return patch_ids - patch_ids[0]
