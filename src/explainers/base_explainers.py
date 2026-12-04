import os, json, hashlib, torch
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, Iterator, List, Tuple
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from tqdm import tqdm

from src.models.base_classifiers import BaseClassifier
from src.utils.explain.semantic_masking_utils import (
    build_semantic_masking_cache,
    mask_semantic_segments_from_cache,
)
from src.utils.explain.perturbation_writer import PerturbationWriter
from src.utils.logger import Logger

logger = Logger(__name__)

class BaseExplainer(ABC):
    uses_r2_weights = False

    def __init__(self, dataset: str, model: BaseClassifier, segmentation_type: str, batch_size: int, 
                 mean_: List[float], std_: List[float], device: str | torch.device,
                 random_seed: int | None = None, save_samples: bool = False, save_samples_info: bool = False):
        self.dataset = dataset
        self.model = model.to(device)
        self.model.eval()
        self.segmentation_type = segmentation_type
        self.batch_size = batch_size
        self.mean_, self.std_ = list(mean_), list(std_)
        self.inference_transforms = self.model.build_inference_transforms(self.mean_, self.std_, self.model.get_input_size())
        self.device = device
        self.save_samples = save_samples
        self.save_samples_info = save_samples_info
        self.random_seed = random_seed

    def __call__(self, label: int, segments: np.ndarray, crop_coordinates_df: pd.DataFrame, page_xai_dir: str):
        """Explain saved crops, then aggregate observations belonging to each segment."""
        r2s_path = os.path.join(page_xai_dir, "crop_r2s.json")

        observations, weights, crop_r2s = {}, {}, {}
        rows = crop_coordinates_df.itertuples(index=False)
        for row in tqdm(rows, total=len(crop_coordinates_df), desc="Explaining Crops", unit="crop", dynamic_ncols=True):
            scores, r2 = self._compute_crop_explanation(row, label, segments, page_xai_dir)
            if self.uses_r2_weights: crop_r2s[row.crop_id] = r2
            weight = self._get_observation_weight(r2)
            for segment_id, score in scores.items():
                observations.setdefault(segment_id, []).append(score)
                weights.setdefault(segment_id, []).append(weight)

        observations = dict(sorted(observations.items()))
        aggregated_scores = self._aggregate_observations(observations, weights)
        if self.uses_r2_weights: self._save_json(r2s_path, crop_r2s)
        self._save_json(os.path.join(page_xai_dir, "all_raw_scores.json"), observations)
        self._save_json(os.path.join(page_xai_dir, "aggregated_raw_scores.json"), aggregated_scores)
        self._save_json(os.path.join(page_xai_dir, "aggregated_scores.json"), self._normalize_scores(aggregated_scores))

    def _compute_crop_explanation(self, row, label: int, segments: np.ndarray, page_xai_dir: str) -> Tuple[Dict[int, float], float | None]:
        """Reuse a saved crop explanation or compute and save it."""
        crop_xai_dir = os.path.join(page_xai_dir, "crops", row.crop_id)
        explanation_path = os.path.join(crop_xai_dir, "explanation.json")
        
        if os.path.exists(explanation_path):
            logger.debug(f"Reusing explanation for '{row.crop_id}'.")
            with open(explanation_path, "r", encoding="utf-8") as f: crop_explanation = json.load(f)
            scores = {int(key): float(value) for key, value in crop_explanation.get("scores").items()}
            r2 = crop_explanation.get("r2")
            
            return scores, r2

        crop_path = os.path.join(crop_xai_dir, f"{row.crop_id}.png")
        with Image.open(crop_path) as image, image.convert("RGB") as rgb_image: 
            crop = np.array(rgb_image)
        
        top, left = int(row.top_pixel), int(row.left_pixel)
        bottom = int(row.bottom_pixel) + int(row.padding_bottom) + 1
        right = int(row.right_pixel) + int(row.padding_right) + 1
        crop_segments = segments[top:bottom, left:right]
        sp_ids = np.unique(crop_segments)
        rng = self._get_crop_rng(os.path.basename(os.path.normpath(page_xai_dir)), row.crop_id)
        scores, r2 = self._compute_crop_scores(crop, crop_segments, sp_ids, label, crop_xai_dir, rng)
        if self.segmentation_type == "semantic" and 0 in sp_ids: scores[0] = 0.0

        # Keep scores and R² together in the crop record.
        crop_explanation = {"scores": scores, "r2": r2, "random_seed": self.random_seed}
        self._save_json(explanation_path, crop_explanation)
        return scores, r2

    def _get_crop_rng(self, page_name: str, crop_id: str) -> np.random.Generator:
        key = json.dumps((self.random_seed, page_name, crop_id)).encode("utf-8")
        seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
        return np.random.default_rng(seed)

    def _predict_samples(self, crop: np.ndarray, crop_segments: np.ndarray, feature_ids: np.ndarray,
                         masked_feature_indices: Iterable[np.ndarray], label: int, crop_xai_dir: str) -> np.ndarray:
        """Predict perturbations, preparing one batch ahead when using CUDA."""
        predictions = []
        with PerturbationWriter(crop_xai_dir, self.save_samples, self.save_samples_info) as writer:
            batches = self._prepare_sample_batches(crop, crop_segments, feature_ids, masked_feature_indices, writer)
            if torch.device(self.device).type == "cuda" and self.batch_size:
                # Finish the worker before closing the writer, including on inference errors.
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(next, batches, None)
                    while True:
                        batch = future.result()
                        if batch is None: break
                        future = executor.submit(next, batches, None)
                        predictions.extend(self._predict_batch(batch, label))
            else:
                for batch in batches:
                    predictions.extend(self._predict_batch(batch, label))
        return np.asarray(predictions)

    def _prepare_sample_batches(self, crop: np.ndarray, crop_segments: np.ndarray, feature_ids: np.ndarray,
                                masked_feature_indices: Iterable[np.ndarray], writer: PerturbationWriter) -> Iterator[torch.Tensor]:
        """Generate perturbations and yield batches prepared on the CPU; 0 uses one batch."""
        black_fill = np.zeros(3, dtype=crop.dtype) if "wob" in self.dataset else None
        
        if self.segmentation_type == "semantic":
            masking_cache = build_semantic_masking_cache(crop, crop_segments, feature_ids)
            if black_fill is not None:
                for segment in masking_cache.values():
                    segment["replacement_color"] = black_fill

        else:
            feature_map = np.searchsorted(feature_ids, crop_segments)
            if black_fill is not None: replacement_color = black_fill
            else: replacement_color = np.asarray([255 * value for value in self.mean_], dtype=crop.dtype)

        samples = []
        for index, masked_indices in enumerate(masked_feature_indices):
            masked_ids = feature_ids[masked_indices]
            sample = crop.copy()
            if self.segmentation_type == "semantic":
                mask_semantic_segments_from_cache(sample, masked_ids, masking_cache)
            else:
                disabled = np.zeros(len(feature_ids), dtype=bool)
                disabled[masked_indices] = True
                sample[disabled[feature_map]] = replacement_color
            writer(index, sample, masked_indices, masked_ids)
            samples.append(sample)
            if self.batch_size and len(samples) == self.batch_size:
                yield self.model.prepare_inference_batch(samples, self.inference_transforms)
                samples.clear()
        if samples:
            yield self.model.prepare_inference_batch(samples, self.inference_transforms)

    def _predict_batch(self, batch: torch.Tensor, label: int) -> np.ndarray:
        logits = self.model.predict_prepared_batch(batch, self.device, apply_softmax=False)
        return logits[:, label]

    @abstractmethod
    def _compute_crop_scores(self, crop: np.ndarray, crop_segments: np.ndarray, sp_ids: np.ndarray, label: int, crop_xai_dir: str, rng: np.random.Generator) -> Tuple[Dict[int, float], float | None]: ...

    def _get_observation_weight(self, r2: float | None) -> float: return 1.0

    @staticmethod
    def _aggregate_observations(observations: Dict[int, List[float]], weights: Dict[int, List[float]]) -> Dict[int, float]:
        aggregated = {}
        for segment_id, scores in observations.items():
            segment_weights = weights[segment_id]
            if sum(segment_weights) > 0:
                aggregated[segment_id] = float(np.average(scores, weights=segment_weights))
            else: aggregated[segment_id] = float(np.mean(scores))
        return aggregated

    @staticmethod
    def _normalize_scores(raw_scores: Dict[int, float], percentile: int = 99, epsilon: float = 1e-12) -> Dict[int, float]:
        if not raw_scores: return {}
        keys, values = list(raw_scores), np.asarray(list(raw_scores.values()), dtype=np.float64)
        if not np.all(np.isfinite(values)): raise ValueError("Attribution scores must be finite.")
        absolute_values = np.abs(values)
        scale = float(np.quantile(absolute_values, percentile / 100.0))
        if scale <= epsilon:
            significant_values = absolute_values[absolute_values > epsilon]
            if significant_values.size == 0: return {int(key): 0.0 for key in keys}
            scale = float(np.quantile(significant_values, percentile / 100.0))
        return {int(key): float(value / scale) for key, value in zip(keys, values)}

    def _save_json(self, path: str, data: dict):
        directory = os.path.dirname(path)
        os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

class BaseLimeExplainer(BaseExplainer):
    uses_r2_weights = True

    def __init__(self, dataset: str, model: BaseClassifier, segmentation_type: str, batch_size: int, 
                 mean_: List[float], std_: List[float], device: str | torch.device,
                 num_samples: int, kernel_width: float | None, random_seed: int,
                 save_samples: bool = False, save_samples_info: bool = False):
        super().__init__(dataset, model, segmentation_type, batch_size, mean_, std_, device, random_seed,
                         save_samples=save_samples, save_samples_info=save_samples_info)
        self.num_samples, self.kernel_width = num_samples, kernel_width

    def _compute_crop_scores(self, crop: np.ndarray, crop_segments: np.ndarray, sp_ids: np.ndarray, label: int, crop_xai_dir: str, rng: np.random.Generator) -> Tuple[Dict[int, float], float | None]:
        binary_vectors = self._generate_binary_vectors(sp_ids, rng)
        masked_indices = (np.flatnonzero(~row) for row in binary_vectors)
        predictions = self._predict_samples(crop, crop_segments, sp_ids, masked_indices, label, crop_xai_dir)
        targets = predictions - predictions[0]
        design = binary_vectors.astype(np.float64) - 1
        sample_weights = self._compute_sample_weights(binary_vectors)
        regressor = Ridge(alpha=1.0, fit_intercept=False)
        regressor.fit(design, targets, sample_weight=sample_weights)
        r2 = None
        if len(targets) > 1:
            value = float(r2_score(targets, regressor.predict(design), sample_weight=sample_weights))
            if np.isfinite(value): r2 = value
        scores = {int(segment_id): float(coefficient) for segment_id, coefficient in zip(sp_ids, regressor.coef_)}
        return scores, r2

    def _get_observation_weight(self, r2: float | None) -> float:
        return max(0.0, r2) if r2 is not None and np.isfinite(r2) else 0.0

    @abstractmethod
    def _generate_binary_vectors(self, feature_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray: ...

    @abstractmethod
    def _compute_sample_weights(self, binary_vectors: np.ndarray) -> np.ndarray | None: ...
