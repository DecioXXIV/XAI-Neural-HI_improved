import os
import numpy as np
import pandas as pd
from typing import Tuple
from PIL import Image
from torchvision.transforms import v2

from data.crop_retriever import CropRetriever
from src.utils.explain.ink_based_segments_handler import InkBasedSegmentsHandler
from src.utils.explain.square_patches_segments_handler import SquarePatchesSegmentsHandler

class XaiImagePreprocessor:
    def __init__(self, crop_size: int, seg_type: str, patch_dim: int | None, aggressiveness: int, grouping_method: str, alpha: float):
        self.crop_size = crop_size
        self.seg_type = seg_type
        self.crop_retriever = CropRetriever(crop_size)
        
        if seg_type == "sq_patches": self.segments_handler = SquarePatchesSegmentsHandler(patch_dim)
        elif seg_type == "ink_based": self.segments_handler = InkBasedSegmentsHandler(aggressiveness, grouping_method, alpha=alpha)

    def preprocess(self, img: Image.Image, page_name: str, page_xai_dir: str, expected_n_crops: int | None = None) -> None:
        """Save fine-tuning crops, the edge-padded page and the configured segments."""
        if expected_n_crops is not None and (type(expected_n_crops) is not int or expected_n_crops <= 0):
            raise ValueError("'expected_n_crops' must be a positive integer.")

        with img.convert("RGB") as rgb_img:
            # Recompute the grid so an old CSV cannot change the fine-tuning crops.
            crop_coordinates_df = self.crop_retriever.get_crops_df(rgb_img)
            if expected_n_crops is not None and len(crop_coordinates_df) != expected_n_crops:
                raise ValueError(f"Page '{page_name}' produces {len(crop_coordinates_df)} crops, but the fine-tuning manifest reports {expected_n_crops}.")

            os.makedirs(page_xai_dir, exist_ok=True)
            crop_coordinates_df.to_csv(os.path.join(page_xai_dir, "crop_coordinates.csv"), index=False, header=True)
            self._save_crops(rgb_img, crop_coordinates_df, page_xai_dir)

            with self._produce_padded_page(rgb_img, crop_coordinates_df) as padded_img:
                padded_img.save(os.path.join(page_xai_dir, f"{page_name}_forexp.png"))
                self._save_segments(padded_img, page_xai_dir)

    def _save_segments(self, image: Image.Image, page_xai_dir: str) -> None:
        segments_path = os.path.join(page_xai_dir, "segments.npy")
        if not self._has_valid_segment_cache(segments_path, image.size):
            segments = self.segments_handler(image)
            np.save(segments_path, segments, allow_pickle=False)

    def _has_valid_segment_cache(self, segments_path: str, image_size: Tuple[int, int]) -> bool:
        if not os.path.exists(segments_path): return False
        try:
            segments = np.load(segments_path, allow_pickle=False)
            return (isinstance(segments, np.ndarray) and segments.shape == image_size[::-1]
                    and segments.dtype in (np.dtype(np.int32), np.dtype(np.int64))
                    and not np.any(segments < 0))
        except (OSError, ValueError):
            # Incomplete or corrupt local artifacts can be regenerated from the page.
            return False

    def _save_crops(self, img: Image.Image, crop_coordinates_df: pd.DataFrame, page_xai_dir: str) -> None:
        crops = self.crop_retriever.get_crops_from_df(img, crop_coordinates_df)
        try:
            for crop, crop_name in zip(crops, crop_coordinates_df["crop_id"]):
                crop_xai_dir = os.path.join(page_xai_dir, "crops", crop_name)
                os.makedirs(crop_xai_dir, exist_ok=True)
                crop.save(os.path.join(crop_xai_dir, f"{crop_name}.png"))
        finally:
            for crop in crops: crop.close()

    def _produce_padded_page(self, img: Image.Image, crop_coordinates_df: pd.DataFrame) -> Image.Image:
        padding_right = int(crop_coordinates_df["padding_right"].max())
        padding_bottom = int(crop_coordinates_df["padding_bottom"].max())
        return v2.Pad((0, 0, padding_right, padding_bottom), padding_mode="edge")(img)
