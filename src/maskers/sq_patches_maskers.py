import os
import numpy as np
import pandas as pd
from abc import abstractmethod
from typing import Dict, Any, List
from src.maskers.masker import Masker
from src.utils.faithfulness.patch_indexer import PatchIndexer

MASKING_RESULTS_COLUMNS = ["patch_id", "score", "left_pixel", "top_pixel", "right_pixel", "bottom_pixel", "area"]

class SqPatchesMasker(Masker):
    segmentation_type = "sqpatches"
    incremental = False

    def __init__(self, experiment_id: str, dataset: str, xai_algorithm: str, xai_entry: str, faith_entry: str,
                 mask_rates: List[float], patches_color: str, random_seed: int, mean_rgb: List[float], segments_dim: str):
        mean = np.asarray(mean_rgb, dtype=np.float32)
        if mean.shape != (3,) or not np.all(np.isfinite(mean)) or np.any((mean < 0) | (mean > 1)):
            raise ValueError("mean_rgb must contain three finite RGB values in [0, 1].")
        super().__init__(experiment_id, dataset, xai_algorithm, xai_entry, faith_entry, mask_rates, patches_color, random_seed)
        self.segmentation_entry = f"{self.segmentation_type}_{segments_dim}"

        if self.use_black_fill: self.masking_color = (0, 0, 0)
        else: self.masking_color = tuple(int(channel) for channel in (mean * 255).astype(np.uint8))

    @abstractmethod
    def _select_patches(self, masking_results: pd.DataFrame, candidates: pd.DataFrame, count: int, rng: np.random.Generator) -> pd.DataFrame: pass

    def _prepare_candidates(self, candidates: pd.DataFrame) -> pd.DataFrame: return candidates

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
            count = self._get_mask_count(rate, len(candidates))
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
            
            self._save_masked_image(instance_name, rate, masked_image)
            
            metadata[str(rate)] = {
                "masked_area_ratio": masked_area / page_area,
                "n_masked_patches": len(masked_patches),
                "masked_patches": masked_patches
            }
            
        return metadata
            
    def mask_instance(self, instance_path: str):
        instance_name, original, segments, scores = self._load_instance_inputs(instance_path)
        masking_results = self._build_masking_results(instance_name, segments, scores)
        mask_metadata = self._perform_masking(original, masking_results, instance_name)
        self._save_masking_metadata(instance_name, mask_metadata)

class SqPatchesSaliencyMasker(SqPatchesMasker):
    mask_rule = "saliency"
    incremental = True

    def _prepare_candidates(self, candidates: pd.DataFrame) -> pd.DataFrame:
        return candidates.sort_values("score", ascending=self.patches_color == "red", kind="stable")

    def _select_patches(self, masking_results: pd.DataFrame, candidates: pd.DataFrame, count: int, rng: np.random.Generator) -> pd.DataFrame:
        return candidates.iloc[:count]

class SqPatchesRandomMasker(SqPatchesMasker):
    mask_rule = "random"

    def _select_patches(self, masking_results: pd.DataFrame, candidates: pd.DataFrame, count: int, rng: np.random.Generator) -> pd.DataFrame:
        if count == 0: return masking_results.iloc[:0]
        indices = rng.permutation(len(masking_results))[:count]
        return masking_results.iloc[indices]
