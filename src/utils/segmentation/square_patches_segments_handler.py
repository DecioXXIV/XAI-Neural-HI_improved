import os
import numpy as np
from math import lcm
from PIL import Image

from src import SQ_PATCHES_BASE_DIMS
from src.utils.constants import DATA_ROOT, SEGMENTATIONS_ROOT
from src.utils.segmentation.segments_handler import SegmentsHandler

class SquarePatchesSegmentsHandler(SegmentsHandler):
    def __init__(self, segments_dim: int):
        self.patch_dim = segments_dim
        self.reference_dim = self.get_reference_dim(self.patch_dim)

    @staticmethod
    def get_reference_dim(patch_dim: int) -> int:
        base_dims = tuple(SQ_PATCHES_BASE_DIMS)
        if not any(base_dim % patch_dim == 0 for base_dim in base_dims): 
            raise ValueError(f"'patch_dim' ({patch_dim}) must divide at least one valid base dimension: {tuple(base_dims)}.")

        # A shared reference keeps divisible patch sizes aligned across all valid bases.
        return lcm(*base_dims)

    def _get_axis_patch_ids(self, dim: int) -> np.ndarray:
        virtual_dim = ((dim + self.reference_dim - 1) // self.reference_dim) * self.reference_dim
        # Floor on left/top assigns the remaining pixel of odd excess to right/bottom.
        offset = (virtual_dim - dim) // 2
        patch_ids = (np.arange(dim, dtype=np.int64) + offset) // self.patch_dim
        # Exclude fully clipped patches while keeping the visible IDs consecutive.
        return patch_ids - patch_ids[0]

    def generate_segments(self, instance_path: str):
        with Image.open(instance_path) as image: width, height = image.size

        column_ids, row_ids = self._get_axis_patch_ids(width), self._get_axis_patch_ids(height)
        num_cols = int(column_ids[-1]) + 1
        max_segment_id = int(row_ids[-1]) * num_cols + int(column_ids[-1])
        dtype = np.int32 if max_segment_id <= np.iinfo(np.int32).max else np.int64

        column_ids = column_ids.astype(dtype, copy=False)
        row_ids = row_ids.astype(dtype, copy=False)
        segments = row_ids[:, None] * num_cols + column_ids[None, :]

        relative_path = os.path.relpath(instance_path, DATA_ROOT)
        dataset, cls, split, filename = relative_path.split(os.sep)
        instance_name = os.path.splitext(filename)[0]
        output_dir = os.path.join(SEGMENTATIONS_ROOT, dataset, cls, instance_name, f"sqpatches_{self.patch_dim}")
        self._save_segments(segments, output_dir)
