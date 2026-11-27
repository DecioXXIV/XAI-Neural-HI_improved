import numpy as np
from math import comb

from src.explainers.base_explainers import BaseLimeExplainer

class GLimeBinomialExplainer(BaseLimeExplainer):
    def _generate_binary_vectors(self, sp_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n_features = len(sp_ids)
        probabilities = np.asarray([
            comb(n_features, length) * (2 ** (-n_features)) * np.exp((length - n_features) / (self.kernel_width ** 2))
            for length in range(n_features)
        ])
        probabilities /= probabilities.sum()
        
        # lenghts = [active spx] (one for each perturbed sample)
        lengths = rng.choice(n_features, size=self.num_samples, p=probabilities)
        
        vectors = np.zeros((self.num_samples, n_features), dtype=bool)
        for index, length in enumerate(lengths):
            vectors[index, rng.choice(n_features, size=length, replace=False)] = True
        
        # The first perturbed sample is always equal to the original instance
        vectors[0, :] = True
        
        # For "semantic" segmentation: sp_id = 0 is assigned to the background
        if self.segmentation_type == "semantic": vectors[:, sp_ids == 0] = True
        
        return vectors

    def _compute_sample_weights(self, binary_vectors: np.ndarray): return None
