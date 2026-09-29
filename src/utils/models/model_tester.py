from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import SequentialSampler
from tqdm import tqdm

from data.dataloaders import TestDataLoader


@dataclass
class TestingResults:
    class_to_idx: dict[str, int]
    crop_ids: list[str]
    page_ids: list[str]
    crop_labels: list[int]
    crop_preds: list[int]
    crop_logits: list[list[float]]
    crop_probs: list[list[float]]
    crop_preds_per_page: dict[str, list[int]]
    page_labels: list[int]
    page_preds: list[int]


class ModelTester:
    """Run ordered crop inference, then aggregate predictions by page ID."""

    def __init__(self, model: nn.Module, test_dl: TestDataLoader, exp_metadata: dict[str, Any], ft_metadata: dict[str, Any], device: str | torch.device):
        self.model = model
        self.test_dl = test_dl
        self.exp_metadata = exp_metadata
        self.ft_metadata = ft_metadata
        self.device = torch.device(device)

    def _prepare_data(self):
        dataset, loader = self.test_dl.load_data()
        if not dataset:
            raise ValueError("The test dataset must contain at least one crop.")
        expected_mapping = {name: index for index, name in enumerate(sorted(self.exp_metadata["CLASSES"]))}
        if dataset.class_to_idx != expected_mapping:
            raise ValueError("Test class mapping differs from experiment metadata.")
        if loader.batch_size != self.ft_metadata["HYPERPARAMETERS"]["batch_size"]:
            raise ValueError("The test batch size differs from fine-tuning metadata.")
        if loader.drop_last or not isinstance(loader.sampler, SequentialSampler):
            raise ValueError("Testing requires every crop in dataset order, without shuffling.")
        if len(dataset.sample_ids) != len(dataset) or len(dataset.page_ids) != len(dataset):
            raise ValueError("Test crop and page IDs must match the dataset length.")
        return dataset, loader

    def _predict(self, loader, num_classes: int):
        labels, preds, logits, probs = [], [], [], []
        with torch.inference_mode():
            for data, target in tqdm(loader, desc="Testing (crop level)", dynamic_ncols=True):
                if data.ndim != 4:
                    raise ValueError("Test data must contain one image tensor per crop.")
                output = self.model(data.to(self.device, non_blocking=self.device.type == "cuda"))
                if output.ndim != 2 or output.shape != (target.size(0), num_classes):
                    raise ValueError("Model output must contain one logit per class and crop.")
                if not torch.isfinite(output).all():
                    raise FloatingPointError("Non-finite model logits during testing.")
                scores = output.float().cpu()
                labels.extend(target.tolist())
                preds.extend(scores.argmax(dim=1).tolist())
                logits.extend(scores.tolist())
                probs.extend(torch.softmax(scores, dim=1).tolist())
        return labels, preds, logits, probs

    @staticmethod
    def _infer_page_level_predictions(page_ids: list[str], crop_labels: list[int],
                                      crop_preds: list[int], num_classes: int):
        crop_preds_per_page: dict[str, list[int]] = {}
        page_labels_by_id: dict[str, int] = {}
        for page_id, label, prediction in zip(page_ids, crop_labels, crop_preds):
            if page_id in page_labels_by_id and page_labels_by_id[page_id] != label:
                raise ValueError(f"Crops of page '{page_id}' have inconsistent labels.")
            page_labels_by_id[page_id] = label
            crop_preds_per_page.setdefault(page_id, []).append(prediction)

        page_labels = list(page_labels_by_id.values())
        # np.argmax resolves a vote tie in favor of the lowest class index.
        page_preds = [int(np.bincount(predictions, minlength=num_classes).argmax())
                      for predictions in crop_preds_per_page.values()]
        return crop_preds_per_page, page_labels, page_preds

    def __call__(self) -> TestingResults:
        dataset, loader = self._prepare_data()
        self.model.to(self.device)
        self.model.eval()
        class_to_idx = dict(dataset.class_to_idx)
        labels, preds, logits, probs = self._predict(loader, len(class_to_idx))
        if len(labels) != len(dataset):
            raise ValueError("The test loader did not produce exactly one prediction per crop.")
        if labels != list(dataset.targets):
            raise ValueError("Test labels differ from dataset order.")
        page_ids = list(dataset.page_ids)
        per_page, page_labels, page_preds = self._infer_page_level_predictions(
            page_ids, labels, preds, len(class_to_idx)
        )
        return TestingResults(class_to_idx, list(dataset.sample_ids), page_ids, labels,
                              preds, logits, probs, per_page, page_labels, page_preds)
