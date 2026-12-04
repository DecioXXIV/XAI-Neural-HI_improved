import os, json, hashlib
import numpy as np
import pandas as pd
from typing import List
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, ROUND_CEILING
from PIL import Image
from tqdm import tqdm

from data.crop_retriever import CropRetriever
from src.utils.constants import DATA_ROOT, EXPERIMENTS_ROOT, SEGMENTATIONS_ROOT
from src.utils.logger import Logger

logger = Logger(__name__)

class Masker(ABC):
    segmentation_entry: str

    def __init__(self, experiment_id: str, dataset: str, xai_algorithm: str, xai_entry: str, faith_entry: str, mask_rates: List[float], patches_color: str, random_seed: int):
        self.experiment_id = experiment_id
        self.dataset = dataset
        self.xai_algorithm = xai_algorithm
        self.xai_entry = xai_entry
        self.faith_entry = faith_entry
        self.mask_rates = mask_rates
        self.patches_color = patches_color
        self.random_seed = random_seed
        
        self.masking_root = os.path.join(EXPERIMENTS_ROOT, self.experiment_id, "masked_images", self.xai_algorithm, self.xai_entry)
        os.makedirs(self.masking_root, exist_ok=True)

        self.use_black_fill = "wob" in dataset
    
    @abstractmethod
    def mask_instance(self, instance_path: str): pass

    def _load_instance_inputs(self, instance_path: str) -> tuple[str, np.ndarray, np.ndarray, dict[str, float]]:
        relative_path = os.path.relpath(instance_path, DATA_ROOT)
        dataset, cls, _, filename = relative_path.split(os.sep)
        instance_name = os.path.splitext(filename)[0]
        segments_path = os.path.join(
            SEGMENTATIONS_ROOT, dataset, cls, instance_name, self.segmentation_entry, "segments.npz"
        )
        with np.load(segments_path, allow_pickle=False) as archive:
            segments = archive["segments"]

        xai_instance_dir = os.path.join(
            EXPERIMENTS_ROOT, self.experiment_id, "xai", self.xai_algorithm, self.xai_entry, instance_name
        )
        with open(os.path.join(xai_instance_dir, "aggregated_scores.json"), encoding="utf-8") as file:
            scores = json.load(file)
        crop_coordinates = pd.read_csv(os.path.join(xai_instance_dir, "crop_coordinates.csv"))

        with Image.open(instance_path) as image, CropRetriever.prepare_page_image(image, crop_coordinates) as page_image:
            original = np.array(page_image)
        if segments.shape != original.shape[:2]:
            raise ValueError(f"Segment map dimensions do not match the prepared page for '{instance_name}'.")

        return instance_name, original, segments, scores

    @staticmethod
    def _get_mask_count(rate: float, n_candidates: int) -> int:
        return int((Decimal(str(rate)) * n_candidates).to_integral_value(rounding=ROUND_CEILING))

    def _build_instance_rng(self, instance_name: str) -> np.random.Generator:
        seed_bytes = f"{self.random_seed}:{instance_name}".encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], "big")
        return np.random.default_rng(seed)

    def _save_masked_image(self, instance_name: str, rate: float, pixels: np.ndarray) -> None:
        output_dir = os.path.join(self.masking_root, self.faith_entry, f"mask_rate{rate}")
        os.makedirs(output_dir, exist_ok=True)
        with Image.fromarray(pixels) as image:
            image.save(os.path.join(output_dir, f"{instance_name}.png"))

    def _save_masking_metadata(self, instance_name: str, metadata: dict) -> None:
        metadata_dir = os.path.join(self.masking_root, "metadata", self.faith_entry)
        os.makedirs(metadata_dir, exist_ok=True)
        with open(os.path.join(metadata_dir, f"{instance_name}.json"), "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4)
    
    def __call__(self, instance_paths: List[str]):
        logger.info(f"*** BEGINNING OF MASKING PROCESS -> Experiment: {self.experiment_id} | XAI Algorithm: {self.xai_algorithm} | XAI Entry: {self.xai_entry} ***")
        logger.info(f"Rule = {self.mask_rule} | Ceil = {self.mask_rates[-1]} | Step = {self.mask_rates[0]} | Patches color = {self.patches_color}")
    
        with ThreadPoolExecutor() as executor:
            futures = {executor.submit(self.mask_instance, path) for path in instance_paths}
            for future in tqdm(as_completed(futures), total=len(futures), desc="Masking instances", position=0, leave=True, dynamic_ncols=True):
                future.result()
            
        logger.info(f"*** END OF MASKING PROCESS ***")
