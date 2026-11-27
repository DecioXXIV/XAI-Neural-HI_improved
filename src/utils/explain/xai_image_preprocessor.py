import os
import pandas as pd
from PIL import Image

from data.crop_retriever import CropRetriever

class XaiImagePreprocessor:
    def __init__(self, crop_size: int):
        self.crop_retriever = CropRetriever(crop_size)
    
    def preprocess(self, img: Image.Image, page_name: str, page_xai_dir: str):
        """Save fine-tuning crops and segments; keep the padded page in memory."""
        with img.convert("RGB") as rgb_img:
            crop_coordinates_df = self.crop_retriever.get_crops_df(rgb_img)
            os.makedirs(page_xai_dir, exist_ok=True)
            crop_coordinates_df.to_csv(os.path.join(page_xai_dir, "crop_coordinates.csv"), index=False, header=True)
            self._save_crops(rgb_img, crop_coordinates_df, page_xai_dir)
    
    def _save_crops(self, img: Image.Image, crop_coordinates_df: pd.DataFrame, page_xai_dir: str) -> None:
        crops = self.crop_retriever.get_crops_from_df(img, crop_coordinates_df)
        try:
            for crop, crop_name in zip(crops, crop_coordinates_df["crop_id"]):
                crop_xai_dir = os.path.join(page_xai_dir, "crops", crop_name)
                os.makedirs(crop_xai_dir, exist_ok=True)
                crop.save(os.path.join(crop_xai_dir, f"{crop_name}.png"))
        finally:
            for crop in crops: crop.close()
