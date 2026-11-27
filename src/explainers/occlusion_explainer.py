import numpy as np
from typing import Dict, Tuple

from src.explainers.base_explainers import BaseExplainer

class OcclusionExplainer(BaseExplainer):
    def _compute_crop_scores(self, crop: np.ndarray, crop_segments: np.ndarray, sp_ids: np.ndarray, label: int, crop_xai_dir: str, rng: np.random.Generator) -> Tuple[Dict[int, float], None]:
        indices = [index for index, segment_id in enumerate(sp_ids)
                   if self.segmentation_type != "semantic" or segment_id != 0]

        def masked_features():
            yield np.empty(0, dtype=np.int64)
            for index in indices: yield np.asarray([index], dtype=np.int64)

        # Single-feature occlusions need no dense (N+1) x N matrix.
        predictions = self._predict_samples(crop, crop_segments, sp_ids, masked_features(), label, crop_xai_dir)
        scores = {int(sp_ids[index]): float(predictions[0] - prediction)
                  for index, prediction in zip(indices, predictions[1:])}
        return scores, None
