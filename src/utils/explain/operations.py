import os, json, multiprocessing
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.explainers.base_explainers import BaseExplainer
from src.explainers.occlusion_explainer import OcclusionExplainer
from src.explainers.lime_explainer import LimeExplainer
from src.explainers.glime_binomial_explainer import GLimeBinomialExplainer
from src.models.base_classifiers import BaseClassifier
from src.utils.fine_tuning.operations import compute_train_rgb_mean_std
from src.utils.logger import Logger
from src.utils.metadata.operations import record_explained_instance
from src.utils.constants import DATA_ROOT, SEGMENTATIONS_ROOT, EXPERIMENTS_ROOT
from src.utils.explain.xai_image_preprocessor import XaiImagePreprocessor
from src.utils.explain.xai_visual_explanation_builder import XaiVisualExplanationBuilder

logger = Logger(__name__)

def get_experiment_xai_dir(experiment_id: str, xai_algorithm: str, xai_entry: str) -> str:
    experiment_xai_dir = os.path.join(EXPERIMENTS_ROOT, experiment_id, "xai", xai_algorithm, xai_entry)
    os.makedirs(experiment_xai_dir, exist_ok=True)
    return experiment_xai_dir

def retrieve_instances_and_labels_for_explanation_process(experiment_ft_dir: str, experiment_metadata: Dict[str, Any], subsample: str, labels: str) -> Tuple[List[str], List[int]]:
    """Return source instance paths and their target class indices in matching order."""
    splits_by_subsample = {
        "train": ("train",),
        "validation": ("validation",),
        "test": ("test",),
        "validation+test": ("validation", "test"),
        "all": ("train", "validation", "test"),
    }

    manifest_path = os.path.join(experiment_ft_dir, "n_crops_per_instance.json")
    with open(manifest_path, "r", encoding="utf-8") as f: crops_per_instance = json.load(f)

    class_to_idx_path = os.path.join(experiment_ft_dir, "class_to_idx.json")
    with open(class_to_idx_path, "r", encoding="utf-8") as f: class_to_idx = json.load(f)

    target_ids = None
    if labels != "gt":
        if not labels or labels in (".", "..") or os.path.basename(labels) != labels or labels.endswith(".json"):
            raise ValueError("'labels' must be a JSON filename stem in the fine-tuning directory.")

        labels_path = os.path.join(experiment_ft_dir, f"{labels}.json")
        with open(labels_path, "r", encoding="utf-8") as f: target_ids = json.load(f)

    dataset = experiment_metadata.get("DATASET")
    dataset_root = os.path.abspath(os.path.join(DATA_ROOT, dataset))
    valid_class_ids = set(range(len(experiment_metadata["CLASSES"])))
    instance_paths, instance_labels = [], []

    for split in splits_by_subsample[subsample]:
        split_counts = crops_per_instance.get(split)

        for instance_path in sorted(split_counts):
            relative_path = os.path.relpath(os.path.abspath(instance_path), dataset_root)
            path_parts = relative_path.split(os.sep)

            if labels == "gt": class_id = class_to_idx.get(path_parts[0])
            else:
                if instance_path not in target_ids:
                    raise ValueError(f"Labels file '{labels_path}' is missing selected instance '{instance_path}'.")
                class_id = target_ids[instance_path]

            if type(class_id) is not int or class_id not in valid_class_ids:
                raise ValueError(f"Invalid class ID '{class_id}' for instance '{instance_path}'.")

            # Append each instance and its label together to preserve alignment.
            instance_paths.append(instance_path)
            instance_labels.append(class_id)

    return instance_paths, instance_labels

def execute_instances_preprocessing(experiment_xai_dir: str, instance_paths: List[str], ft_metadata: Dict[str, Any], xai_instances_metadata: Dict[str, Any]):
    """Preprocess selected pages that have not completed the explanation process."""
    explained_pages = xai_instances_metadata["INSTANCES"]
    page_paths = {}
    for instance_path in instance_paths:
        page_name = os.path.splitext(os.path.basename(instance_path))[0]
        if page_name not in explained_pages:
            page_paths[page_name] = instance_path
    
    if not page_paths: return

    crop_size = ft_metadata["HYPERPARAMETERS"].get("crop_size")
    preprocessor = XaiImagePreprocessor(crop_size)

    def process_instance(instance_path: str, page_name: str) -> None:
        page_xai_dir = os.path.join(experiment_xai_dir, page_name)
        with Image.open(instance_path) as image:
            preprocessor.preprocess(image, page_name, page_xai_dir)

    # max_workers=None -> min(32, os.cpu_count() + 4) as per Python 3.8+
    with ThreadPoolExecutor() as executor:
        futures = {
            executor.submit(process_instance, instance_path, page_name): instance_path
            for page_name, instance_path in page_paths.items()
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Preprocessing Pages", unit="page", position=0, leave=True, dynamic_ncols=True):
            future.result()

def setup_explainer(experiment_ft_dir: str, xai_algorithm: str, xai_entry: str, model: BaseClassifier,
                    experiment_metadata: Dict[str, Any], xai_metadata: Dict[str, Any], device: str,
                    save_samples: bool=False, save_samples_info: bool=False) -> BaseExplainer:
    """Build an explainer from the XAI parameters and the training RGB statistics."""
    logger.info(f"Setting up the {xai_algorithm} Explainer...")
    dataset = experiment_metadata.get("DATASET")
    segmentation_type = xai_metadata[xai_algorithm][xai_entry]["HYPERPARAMETERS"].get("segmentation_type")
    batch_size = xai_metadata[xai_algorithm][xai_entry]["HYPERPARAMETERS"].get("batch_size")
    mean_, std_ = compute_train_rgb_mean_std(experiment_ft_dir, experiment_metadata)
    
    configuration = {
        "dataset": dataset, "model": model, "segmentation_type": segmentation_type,
        "batch_size": batch_size, "mean_": mean_, "std_": std_, "device": device,
        "save_samples": save_samples, "save_samples_info": save_samples_info,
    }
    
    if xai_algorithm in ("Lime", "GLimeBinomial"):
        num_samples = xai_metadata[xai_algorithm][xai_entry]["HYPERPARAMETERS"].get("num_samples")
        kernel_width = xai_metadata[xai_algorithm][xai_entry]["HYPERPARAMETERS"].get("kernel_width")
        random_seed = xai_metadata[xai_algorithm][xai_entry]["HYPERPARAMETERS"].get("random_seed")
        configuration.update({"num_samples": num_samples, "kernel_width": kernel_width, "random_seed": random_seed})
        
    if xai_algorithm == "Occlusion": explainer_class = OcclusionExplainer
    elif xai_algorithm == "Lime": explainer_class = LimeExplainer
    elif xai_algorithm == "GLimeBinomial": explainer_class = GLimeBinomialExplainer
    return explainer_class(**configuration)

def explain_instances(explainer: BaseExplainer, instance_paths: List[str], instance_labels: List[int],
                      experiment_xai_dir: str, xai_instances_metadata: Dict[str, Any], segmentation_entry: str):
    """Explain the aligned selection after preprocessing and persist each completed page."""
    explained_pages = xai_instances_metadata["INSTANCES"]
    for instance_path, label in zip(instance_paths, instance_labels):
        relative_path = os.path.relpath(instance_path, DATA_ROOT)
        dataset, cls, split, filename = relative_path.split(os.sep)
        page_name = os.path.splitext(filename)[0]
        
        if page_name in explained_pages:
            logger.warning(f"Skipping '{page_name}': already explained!")
            continue

        logger.info(f"Generating explanation for '{page_name}' (Label: {label})...")
        page_xai_dir = os.path.join(experiment_xai_dir, page_name)
        segments_path = os.path.join(SEGMENTATIONS_ROOT, dataset, cls, page_name, segmentation_entry, "segments.npz")
        with np.load(segments_path, allow_pickle=False) as archive: segments = archive["segments"]
        crop_coordinates_df = pd.read_csv(os.path.join(page_xai_dir, "crop_coordinates.csv"), dtype={"crop_id": str})
        
        explainer(label, segments, crop_coordinates_df, page_xai_dir)
        record_explained_instance(experiment_xai_dir, xai_instances_metadata, page_name)

def build_exp_visualizations(instance_paths: List[str], experiment_xai_dir: str,
                             xai_instances_metadata: Dict[str, Any], segmentation_entry: str) -> None:
    """Build missing visualizations from original pages in separate spawned processes."""
    
    if not instance_paths: return
    
    builder = XaiVisualExplanationBuilder(segmentation_entry)
    tasks = []
    explained_pages = xai_instances_metadata["INSTANCES"]
    
    for instance_path in instance_paths:
        relative_path = os.path.relpath(instance_path, DATA_ROOT)
        dataset, cls, split, filename = relative_path.split(os.sep)
        page_name = os.path.splitext(filename)[0]
        
        if page_name not in explained_pages: continue
        
        page_xai_dir = os.path.join(experiment_xai_dir, page_name)
        segments_path = os.path.join(SEGMENTATIONS_ROOT, dataset, cls, page_name, segmentation_entry, "segments.npz")
        
        if builder.is_current(page_name, page_xai_dir, instance_path, segments_path):
            logger.debug(f"Reusing visualization for '{page_name}'.")
        else: tasks.append((page_name, page_xai_dir, instance_path, segments_path))
    if not tasks: return

    max_workers = min(len(tasks), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        futures = {
            executor.submit(builder, page_name, page_xai_dir, instance_path, segments_path): page_name
            for page_name, page_xai_dir, instance_path, segments_path in tasks
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Building Visualizations", unit="page", dynamic_ncols=True):
            future.result()
