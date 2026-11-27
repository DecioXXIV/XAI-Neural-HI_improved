import numpy as np

from src.explainers.base_explainers import BaseLimeExplainer

class LimeExplainer(BaseLimeExplainer):
    def _generate_binary_vectors(self, sp_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        vectors = rng.integers(0, 2, size=(self.num_samples, len(sp_ids)), dtype=np.uint8).astype(bool)
        
        # The first perturbed sample is always equal to the original instance
        vectors[0, :] = True
        
        # For "semantic" segmentation: sp_id = 0 is assigned to the background
        if self.segmentation_type == "semantic": vectors[:, sp_ids == 0] = True
        
        return vectors

    def _compute_sample_weights(self, binary_vectors: np.ndarray) -> np.ndarray:
        # For binary vectors, squared Euclidean distance is the number of disabled features.
        squared_distances = np.count_nonzero(~binary_vectors, axis=1)
        return np.sqrt(np.exp(-squared_distances / (self.kernel_width ** 2)))
