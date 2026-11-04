import os, json, hashlib
import numpy as np
import pandas as pd
from abc import abstractmethod
from typing import Dict, Any, List
from PIL import Image
from decimal import Decimal, ROUND_CEILING

from data.crop_retriever import CropRetriever
from src.utils.constants import EXPERIMENTS_ROOT
from src.maskers.masker import Masker
from src.utils.faithfulness.patch_indexer import PatchIndexer

MASKING_RESULTS_COLUMNS = ["patch_id", "score", "left_pixel", "top_pixel", "right_pixel", "bottom_pixel", "area"]

class SqPatchesMasker(Masker):
    incremental = False

    def __init__(self, experiment_id: str, xai_algorithm: str, xai_entry: str, faith_entry: str,
                 mask_rates: List[float], patches_color: str, random_seed: int, mean_rgb: List[float]):
        mean = np.asarray(mean_rgb, dtype=np.float32)
        if mean.shape != (3,) or not np.all(np.isfinite(mean)) or np.any((mean < 0) | (mean > 1)):
            raise ValueError("mean_rgb must contain three finite RGB values in [0, 1].")
        super().__init__(experiment_id, xai_algorithm, xai_entry, faith_entry, mask_rates, patches_color, random_seed)
        self.masking_color = tuple(int(channel) for channel in (mean * 255).astype(np.uint8))

    @abstractmethod
    def _select_patches(self, masking_results: pd.DataFrame, candidates: pd.DataFrame, count: int, rng: np.random.Generator | None) -> pd.DataFrame: pass

    def _prepare_candidates(self, candidates: pd.DataFrame) -> pd.DataFrame: return candidates

    def _build_instance_rng(self, instance_name: str) -> np.random.Generator | None: return None
    
    def _build_masking_results(self, instance_name: str, segments: np.ndarray, scores: Dict[str, float]) -> pd.DataFrame:
        masking_results_path = os.path.join(self.masking_root, "masking_results", f"{instance_name}_masking_results.csv")
        
        if os.path.exists(masking_results_path): return pd.read_csv(masking_results_path)
        else:
            rows, bboxes = [], PatchIndexer()(segments)
        
            for patch_id, score in scores.items():
                bb = bboxes[patch_id]
                rows.append([patch_id, score, bb["left"], bb["top"], bb["right"], bb["bottom"], bb["area"]])
        
            df = pd.DataFrame(rows, columns=MASKING_RESULTS_COLUMNS)
            os.makedirs(os.path.join(self.masking_root, "masking_results"), exist_ok=True)
            df.to_csv(os.path.join(self.masking_root, "masking_results", f"{instance_name}_masking_results.csv"), index=False)
            return df
    
    def _perform_masking(self, original: np.ndarray, masking_results: pd.DataFrame, instance_name: str) -> Dict[str, Any]:
        if self.patches_color == "green": candidates = masking_results[masking_results["score"] >= 0]
        else: candidates = masking_results[masking_results["score"] < 0]
        candidates = self._prepare_candidates(candidates)
        
        rng = self._build_instance_rng(instance_name)
        page_area = original.shape[0] * original.shape[1]
        metadata = {}
        masked_image = original.copy() if self.incremental else original
        masked_area = previous_count = 0
        
        for rate in self.mask_rates:
            count = int((Decimal(str(rate)) * len(candidates)).to_integral_value(rounding=ROUND_CEILING))
            selected = self._select_patches(masking_results, candidates, count, rng)

            if self.incremental: patches_to_apply = selected.iloc[previous_count:]
            else:
                masked_image = original.copy()
                masked_area = 0
                patches_to_apply = selected
            
            for patch in patches_to_apply.itertuples(index=False):
                masked_image[
                    int(patch.top_pixel):int(patch.bottom_pixel) + 1,
                    int(patch.left_pixel):int(patch.right_pixel) + 1,
                ] = self.masking_color
                
                masked_area += int(patch.area)
            previous_count = count
            masked_patches = [str(patch_id) for patch_id in selected["patch_id"]]
            
            output_dir = os.path.join(self.masking_root, self.faith_entry, f"mask_rate{rate}")
            os.makedirs(output_dir, exist_ok=True)
            Image.fromarray(masked_image).save(os.path.join(output_dir, f"{instance_name}.png"))
            
            metadata[str(rate)] = {
                "masked_area_ratio": masked_area / page_area,
                "n_masked_patches": len(masked_patches),
                "masked_patches": masked_patches
            }
            
        return metadata
            
    def mask_instance(self, instance_path: str):
        instance_name = os.path.splitext(os.path.basename(instance_path))[0]
        xai_instance_dir = os.path.join(EXPERIMENTS_ROOT, self.experiment_id, "xai", self.xai_algorithm, self.xai_entry, instance_name)
        scores_path = os.path.join(xai_instance_dir, "aggregated_scores.json")
        crop_coordinates = pd.read_csv(os.path.join(xai_instance_dir, "crop_coordinates.csv"))
        
        with Image.open(instance_path) as image, CropRetriever.prepare_page_image(image, crop_coordinates) as padded_image:
            original = np.array(padded_image)
        with np.load(os.path.join(xai_instance_dir, "segments.npz"), allow_pickle=False) as archive:
            segments = archive["segments"]
        if segments.shape != original.shape[:2]:
            raise ValueError(f"Segment map dimensions do not match the prepared page for '{instance_name}'.")
        
        with open(scores_path, 'r', encoding="utf-8") as f: scores = json.load(f)
        
        # PHASE 1: Superpixel Mapping
        masking_results = self._build_masking_results(instance_name, segments, scores)
        
        # PHASE 2: Masking Process
        mask_metadata = self._perform_masking(original, masking_results, instance_name)
        
        metadata_dir = os.path.join(self.masking_root, "metadata", self.faith_entry)
        os.makedirs(metadata_dir, exist_ok=True)
        metadata_path = os.path.join(metadata_dir, f"{instance_name}.json")
        with open(metadata_path, 'w', encoding="utf-8") as f: json.dump(mask_metadata, f, indent=4)

class SqPatchesSaliencyMasker(SqPatchesMasker):
    mask_rule = "saliency"
    incremental = True

    def _prepare_candidates(self, candidates: pd.DataFrame) -> pd.DataFrame:
        return candidates.sort_values("score", ascending=self.patches_color == "red", kind="stable")

    def _select_patches(self, masking_results: pd.DataFrame, candidates: pd.DataFrame, count: int, rng: np.random.Generator | None) -> pd.DataFrame:
        return candidates.iloc[:count]

class SqPatchesRandomMasker(SqPatchesMasker):
    mask_rule = "random"

    def _build_instance_rng(self, instance_name: str) -> np.random.Generator:
        seed_bytes = f"{self.random_seed}:{instance_name}".encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], "big")
        return np.random.default_rng(seed)

    def _select_patches(self, masking_results: pd.DataFrame, candidates: pd.DataFrame, count: int, rng: np.random.Generator | None) -> pd.DataFrame:
        if count == 0: return masking_results.iloc[:0]
        indices = rng.permutation(len(masking_results))[:count]
        return masking_results.iloc[indices]
