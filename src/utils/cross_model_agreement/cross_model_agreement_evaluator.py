import json
import os
import tempfile
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.constants import EXPERIMENTS_ROOT
from src.utils.metadata.metadata_handler import MetadataHandler
from src.utils.metadata.operations import XAI_INSTANCES_METADATA_FILENAME


class CrossModelAgreementEvaluator:
    THRESHOLDS = (0.05, 0.10, 0.25)
    RULES = ("top", "bottom")

    def __init__(self, experiment_id1: str, experiment_id2: str, xai_algorithm: str, xai_entry1: str, xai_entry2: str, n_bootstrap: int, random_seed: int):
        self.experiment_ids = (experiment_id1, experiment_id2)
        self.xai_algorithm = xai_algorithm
        self.xai_entries = (xai_entry1, xai_entry2)
        self.n_bootstrap = n_bootstrap
        self.random_seed = random_seed
        
        self.columns = [f"{rule}_{int(threshold * 100)}%" for rule in self.RULES for threshold in self.THRESHOLDS] + ["overall"]

        self.xai_dirs = [os.path.join(EXPERIMENTS_ROOT, experiment_id, "xai", xai_algorithm, entry) for experiment_id, entry in zip(self.experiment_ids, self.xai_entries)]
        self.output_dir = os.path.join(EXPERIMENTS_ROOT, experiment_id1, "cross_model_agreement", xai_algorithm, f"{xai_entry1}_vs_{experiment_id2}__{xai_entry2}")
        self.mirror_output_dir = os.path.join(EXPERIMENTS_ROOT, experiment_id2, "cross_model_agreement", xai_algorithm, f"{xai_entry2}_vs_{experiment_id1}__{xai_entry1}")
        self.output_dirs = (self.output_dir, self.mirror_output_dir)
        for dir in self.output_dirs: os.makedirs(dir, exist_ok=True)

    def _get_common_instances(self) -> List[str]:
        instance_sets = []
        
        for xai_dir in self.xai_dirs:
            metadata_path = os.path.join(xai_dir, XAI_INSTANCES_METADATA_FILENAME)
            metadata = MetadataHandler(metadata_path).load_metadata()
            instance_sets.append(set(metadata.get("INSTANCES")))

        common = sorted(instance_sets[0] & instance_sets[1])
        if not common:
            raise ValueError("No common explained instances found for the selected cross-model comparison.")
        return common

    def _load_instance_scores(self, instance: str) -> Tuple[np.ndarray, np.ndarray]:
        score_maps = []
        
        for xai_dir in self.xai_dirs:
            score_path = os.path.join(xai_dir, instance, "aggregated_raw_scores.json")
            with open(score_path, 'r', encoding="utf-8") as f: scores = json.load(f)
            score_maps.append(scores)
        
        shared_ids = sorted(score_maps[0].keys() & score_maps[1].keys())
        if not shared_ids: raise ValueError(f"No common score segment IDs for instance '{instance}'.")

        scores1 = np.fromiter((score_maps[0][segment_id] for segment_id in shared_ids), dtype=float)
        scores2 = np.fromiter((score_maps[1][segment_id] for segment_id in shared_ids), dtype=float)
        finite = np.isfinite(scores1) & np.isfinite(scores2)
        return scores1[finite], scores2[finite]

    @staticmethod
    def _spearman(scores1: np.ndarray, scores2: np.ndarray) -> float | None:
        if len(scores1) < 2: return None
        ranks1 = pd.Series(scores1).rank(method="average").to_numpy(dtype=float)
        ranks2 = pd.Series(scores2).rank(method="average").to_numpy(dtype=float)
        if np.all(ranks1 == ranks1[0]) or np.all(ranks2 == ranks2[0]): return None

        with np.errstate(divide="ignore", invalid="ignore"):
            correlation = float(np.corrcoef(ranks1, ranks2)[0, 1])
        if not np.isfinite(correlation): return None
        return max(-1.0, min(1.0, correlation))

    def _get_spearman_comparisons(self, scores1: np.ndarray, scores2: np.ndarray) -> Dict[str, float | None]:
        comparisons = {column: None for column in self.columns}
        if len(scores1) < 2: return comparisons

        # The shared IDs are already sorted. Use them to break score ties consistently.
        ids = np.arange(len(scores1))
        orders = {
            "top": (np.lexsort((ids, -scores1)), np.lexsort((ids, -scores2))),
            "bottom": (np.lexsort((ids, scores1)), np.lexsort((ids, scores2))),
        }
        for rule in self.RULES:
            order1, order2 = orders[rule]
            for threshold in self.THRESHOLDS:
                n_selected = max(1, int(threshold * len(scores1)))
                selected = np.union1d(order1[:n_selected], order2[:n_selected])
                comparisons[f"{rule}_{int(threshold * 100)}%"] = self._spearman(scores1[selected], scores2[selected])

        comparisons["overall"] = self._spearman(scores1, scores2)
        return comparisons

    def _summarize(self, correlations: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        rng = np.random.default_rng(self.random_seed)
        summary = {}
        for column in self.columns:
            values = correlations[column].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            n_valid = len(values)
            mean = float(np.mean(values)) if n_valid else None
            std = None
            if n_valid >= 2:
                # Keep the bootstrap sample means, but bound the index matrix size.
                bootstrap_means = np.empty(self.n_bootstrap, dtype=float)
                for start in range(0, self.n_bootstrap, 512):
                    end = min(start + 512, self.n_bootstrap)
                    indices = rng.integers(0, n_valid, size=(end - start, n_valid))
                    bootstrap_means[start:end] = np.mean(values[indices], axis=1)
                std = float(np.std(bootstrap_means, ddof=1))

            summary[column] = {
                "n_valid_instances": n_valid,
                "mean": mean,
                "std": std,
                "95%": f"{mean} ± {1.96 * std}" if std is not None else None,
                "99%": f"{mean} ± {2.576 * std}" if std is not None else None,
            }
        return summary

    def __call__(self):
        instances = self._get_common_instances()
        rows = []
        
        for instance in tqdm(instances, desc="Instances", dynamic_ncols=True):
            scores1, scores2 = self._load_instance_scores(instance)
            rows.append({"instance": instance, **self._get_spearman_comparisons(scores1, scores2)})

        correlations = pd.DataFrame(rows, columns=["instance", *self.columns])
        summary = self._summarize(correlations)
        
        for output_dir in self.output_dirs:
            correlations.to_csv(os.path.join(output_dir, "spearman_correlations.csv"), index=False, header=True)
            with open(os.path.join(output_dir, "cross_model_agreement_confidence_intervals.json"), 'w', encoding="utf-8") as f: json.dump(summary, f, indent=4, allow_nan=False)