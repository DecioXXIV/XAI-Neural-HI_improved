import os, json
import numpy as np
import pandas as pd
from itertools import combinations
from typing import Any, Dict, List
from tqdm import tqdm

from src.utils.constants import EXPERIMENTS_ROOT
from src.utils.logger import Logger
from src.utils.metadata.metadata_handler import MetadataHandler
from src.utils.metadata.operations import XAI_INSTANCES_METADATA_FILENAME

logger = Logger(__name__)

class StabilityEvaluator:
    def __init__(self, experiment_id: str, xai_algorithm: str, xai_root_entry: str, xai_entries: List[str]):
        self.experiment_id = experiment_id
        self.xai_algorithm = xai_algorithm
        self.xai_root_entry = xai_root_entry
        self.xai_entries = xai_entries
        
        self._get_xai_entry_pairs()
        
        self.output_dir = os.path.join(EXPERIMENTS_ROOT, self.experiment_id, "stability", self.xai_algorithm, self.xai_root_entry)
        os.makedirs(self.output_dir, exist_ok=True)
    
    def _get_xai_entry_pairs(self):
        self.entry_to_idx = {entry: idx for idx, entry in enumerate(self.xai_entries)}
        self.xai_entry_idx_pairs = list(combinations(range(len(self.xai_entries)), 2))
        self.xai_entry_pairs = [(self.xai_entries[i], self.xai_entries[j]) for i, j in self.xai_entry_idx_pairs]
        self.columns = [f"{i}_vs_{j}" for i, j in self.xai_entry_idx_pairs]
    
    def _get_common_instances(self) -> List[str]:
        instances_by_entry = {}
        
        for entry in self.xai_entries:
            metadata_path = os.path.join(EXPERIMENTS_ROOT, self.experiment_id, "xai", self.xai_algorithm, entry, XAI_INSTANCES_METADATA_FILENAME)
            metadata = MetadataHandler(metadata_path).load_metadata()
            instances_by_entry[entry] = set(metadata.get("INSTANCES"))
        
        common = set.intersection(*instances_by_entry.values())
        if not common:
            message = "No common XAI instances among the selected entries."
            logger.error(message)
            raise ValueError(message)
        
        return sorted(common)
    
    def _load_instance_scores(self, instance: str) -> List[np.ndarray]:
        score_maps, reference_ids = [], None
        
        for entry in self.xai_entries:
            scores_path = os.path.join(EXPERIMENTS_ROOT, self.experiment_id, "xai", self.xai_algorithm, entry, instance, "aggregated_raw_scores.json")
            with open(scores_path, 'r', encoding="utf-8") as f: scores = json.load(f)
            
            segment_ids = set(scores.keys())
            if reference_ids is None: reference_ids = segment_ids
            elif segment_ids != reference_ids:
                message = f"Different score segment IDs for '{instance}'."
                logger.error(message)
                raise ValueError(message)
            
            score_maps.append(scores)
        
        ordered_ids = sorted(reference_ids)
        return [np.array([scores[segment_id] for segment_id in ordered_ids]) for scores in score_maps]
    
    @staticmethod
    def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
        if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]): return None
        
        correlation = float(np.corrcoef(x, y)[0, 1])
        if not np.isfinite(correlation): return None
        
        return max(-1.0, min(1.0, correlation))
    
    def _summarize(self, pearson_df: pd.DataFrame) -> Dict[str, Any]:
        FISHER_CLIP = 1.0 - 1e-12
        page_scores = []
        
        for correlations in pearson_df[self.columns].to_numpy(dtype=float):
            valid = correlations[np.isfinite(correlations)]
            if len(valid) == 0: continue
            
            fisher_values = np.arctanh(np.clip(valid, -FISHER_CLIP, FISHER_CLIP))
            page_scores.append(float(np.tanh(np.mean(fisher_values))))
        
        n_valid = len(page_scores)
        mean = float(np.mean(page_scores)) if n_valid else None
        std = float(np.std(page_scores, ddof=1)) if n_valid > 1 else None
        
        summary = {
            "xai_entries": list(self.xai_entries),
            "n_instances": len(pearson_df),
            "n_valid_instances": n_valid,
            "mean": mean,
            "std": std,
            "95%": None,
            "99%": None
        }
        
        if std is not None:
            std_error = std / np.sqrt(n_valid)
            summary["95%"] = f"{mean} ± {1.96 * std_error}"
            summary["99%"] = f"{mean} ± {2.576 * std_error}"
        
        return summary
    
    def __call__(self):
        instances = self._get_common_instances()
        rows = []
        
        for instance in tqdm(instances):
            score_vectors = self._load_instance_scores(instance)
            correlations = [self._pearson(score_vectors[i], score_vectors[j]) for i, j in self.xai_entry_idx_pairs]
            rows.append((instance, *correlations))
            
        pearson_df = pd.DataFrame(rows, columns=["instance", *self.columns])
        summary = self._summarize(pearson_df)
        
        pearson_df.to_csv(os.path.join(self.output_dir, "pearson_correlations.csv"), index=False, header=True)
        with open(os.path.join(self.output_dir, "stability_confidence_intervals.json"), 'w', encoding="utf-8") as f: json.dump(summary, f, indent=4, allow_nan=False)
