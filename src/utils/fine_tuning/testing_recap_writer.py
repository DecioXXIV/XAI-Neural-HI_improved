import csv
import json
import os
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import classification_report, confusion_matrix

from src.utils.logger import Logger
from src.utils.models.model_tester import TestingResults


logger = Logger(__name__)


class TestingRecapWriter:
    """Save crop- and page-level metrics and predictions for a completed test."""

    def __init__(self, experiment_ft_dir: str):
        self.experiment_ft_dir = experiment_ft_dir
        self.output_dir = os.path.join(experiment_ft_dir, "output")

    def _save_json(self, path: str, value: dict[str, Any]):
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=4, allow_nan=False)

    def _save_csv(self, filename: str, headers: list[str], rows: list[list[Any]]):
        with open(os.path.join(self.output_dir, filename), "w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(rows)

    def _save_confusion_matrix(self, level: str, labels: list[int], preds: list[int],
                               class_names: list[str]):
        matrix = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float),
                               where=row_totals != 0)
        figure = Figure(figsize=(max(6, len(class_names)), max(5, len(class_names))))
        FigureCanvasAgg(figure)
        try:
            axis = figure.subplots()
            image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
            figure.colorbar(image, ax=axis, label="Fraction of true class")
            indices = np.arange(len(class_names))
            axis.set_xticks(indices, class_names, rotation=45, ha="right")
            axis.set_yticks(indices, class_names)
            axis.set(xlabel="Predicted class", ylabel="True class",
                     title=f"{level.replace('_', ' ').title()} confusion matrix")
            for row, column in np.ndindex(matrix.shape):
                value = normalized[row, column]
                axis.text(column, row, f"{value:.2f}\n({matrix[row, column]})",
                          ha="center", va="center", color="white" if value > 0.5 else "black")
            figure.tight_layout()
            path = os.path.join(self.output_dir, f"confusion_matrix_{level}.png")
            figure.savefig(path, dpi=150)
        finally:
            figure.clear()

    def __call__(self, results: TestingResults) -> dict[str, Any]:
        os.makedirs(self.output_dir, exist_ok=True)
        class_names = [name for name, _ in sorted(results.class_to_idx.items(), key=lambda item: item[1])]
        class_ids = list(range(len(class_names)))
        metrics = {}
        for level, labels, preds in (("crop_level", results.crop_labels, results.crop_preds),
                                     ("page_level", results.page_labels, results.page_preds)):
            metrics[level] = classification_report(
                labels, preds, labels=class_ids, target_names=class_names,
                output_dict=True, zero_division=0
            )
            self._save_confusion_matrix(level, labels, preds, class_names)
            logger.info(f"{level}: accuracy={metrics[level]['accuracy']:.4f}, "
                        f"macro F1={metrics[level]['macro avg']['f1-score']:.4f}, "
                        f"weighted F1={metrics[level]['weighted avg']['f1-score']:.4f}")

        self._save_json(os.path.join(self.output_dir, "classification_metrics.json"), metrics)
        self._save_json(os.path.join(self.experiment_ft_dir, "class_to_idx.json"), results.class_to_idx)

        longest_page = max(map(len, results.crop_preds_per_page.values()))
        page_rows = [[page_id, *[class_names[pred] for pred in preds]]
                     for page_id, preds in results.crop_preds_per_page.items()]
        self._save_csv("crop_preds_per_page.csv", ["instance", *[f"crop_{i}" for i in range(1, longest_page + 1)]], page_rows)

        crop_numbers = {}
        logits_rows, probs_rows = [], []
        for page_id, crop_id, scores, probabilities in zip(
                results.page_ids, results.crop_ids, results.crop_logits, results.crop_probs):
            crop_numbers[page_id] = crop_numbers.get(page_id, 0) + 1
            base = [page_id, crop_numbers[page_id], crop_id]
            logits_rows.append([*base, *scores])
            probs_rows.append([*base, *probabilities])
        self._save_csv("crop_logits.csv", ["page", "crop_n", "crop_id", *[f"{name}_logit" for name in class_names]], logits_rows)
        self._save_csv("crop_probs.csv", ["page", "crop_n", "crop_id", *[f"{name}_prob" for name in class_names]], probs_rows)
        logger.info(f"Testing recap saved in '{self.output_dir}'.")
        return metrics
