import numpy as np
from typing import List, Dict, Tuple
from abc import abstractmethod

from src.maskers.masker import Masker
from src.utils.explain.semantic_masking_utils import (
    build_semantic_masking_cache,
    mask_semantic_segments_from_cache,
)

class SemanticMasker(Masker):
    segmentation_type = "semantic"

    def __init__(self, experiment_id: str, dataset: str, xai_algorithm: str, xai_entry: str, faith_entry: str,
        mask_rates: List[float], patches_color: str, random_seed: int, segments_dim: str):
        super().__init__(experiment_id, dataset, xai_algorithm, xai_entry, faith_entry, mask_rates, patches_color, random_seed)
        self.segmentation_entry = f"{self.segmentation_type}_{segments_dim}"

    def _prepare_candidates(self, candidates: List[int], scores: Dict[int, float]) -> List[int]: return candidates

    @abstractmethod
    def _select_segments(self, segment_ids: List[int], candidates: List[int], count: int, rng: np.random.Generator) -> List[int]: ...

    def mask_instance(self, instance_path: str) -> None:
        instance_name, original, segments, raw_scores = self._load_instance_inputs(instance_path)
        scores = {int(segment_id): score for segment_id, score in raw_scores.items()}
        scores.pop(0, None)

        masking_cache = build_semantic_masking_cache(original, segments, scores)

        if self.use_black_fill:
            black_fill = np.zeros(3, dtype=original.dtype)
            for segment in masking_cache.values():
                segment["replacement_color"] = black_fill
        
        missing_ids = scores.keys() - masking_cache.keys()
        if missing_ids:
            raise ValueError(f"Scores refer to missing segments in '{instance_name}': {sorted(missing_ids)}.")

        if self.patches_color == "green": candidates = [segment_id for segment_id, score in scores.items() if score >= 0]
        else: candidates = [segment_id for segment_id, score in scores.items() if score < 0]
        candidates = self._prepare_candidates(candidates, scores)
        
        segment_ids = list(scores)
        rng = self._build_instance_rng(instance_name)
        metadata = {}

        for rate in self.mask_rates:
            count = self._get_mask_count(rate, len(candidates))
            selected = self._select_segments(segment_ids, candidates, count, rng)

            # Reapply the selected set in ID order when the dilated masks overlap.
            masked_image = mask_semantic_segments_from_cache(original.copy(), selected, masking_cache)
            self._save_masked_image(instance_name, rate, masked_image)
            metadata[str(rate)] = {
                "masked_area_ratio": self._masked_area_ratio(segments.shape, selected, masking_cache),
                "n_masked_patches": len(selected),
                "masked_patches": [str(segment_id) for segment_id in selected],
            }

        self._save_masking_metadata(instance_name, metadata)

    @staticmethod
    def _masked_area_ratio(shape: Tuple[int, int], selected: List[int], masking_cache: Dict[int, Dict]) -> float:
        covered = np.zeros(shape, dtype=bool)
        for segment_id in selected:
            entry = masking_cache[segment_id]
            left, top, right, bottom = entry["roi"]
            covered[top:bottom + 1, left:right + 1] |= entry["replacement_mask"]
        return np.count_nonzero(covered) / covered.size

class SemanticSaliencyMasker(SemanticMasker):
    mask_rule = "saliency"

    def _prepare_candidates(self, candidates: List[int], scores: Dict[int, float]) -> List[int]:
        return sorted(candidates, key=scores.__getitem__, reverse=self.patches_color == "green")

    def _select_segments(self, segment_ids: List[int], candidates: List[int], count: int, rng: np.random.Generator) -> List[int]:
        return candidates[:count]

class SemanticRandomMasker(SemanticMasker):
    mask_rule = "random"

    def _select_segments(self, segment_ids: List[int], candidates: List[int], count: int, rng: np.random.Generator) -> List[int]:
        if count == 0: return []
        indices = rng.permutation(len(segment_ids))[:count]
        return [segment_ids[index] for index in indices]
