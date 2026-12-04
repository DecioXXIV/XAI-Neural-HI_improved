import os, json, shutil
import torch.nn as nn
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any
from decimal import Decimal
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

from data.crop_retriever import CropRetriever
from src.utils.constants import EXPERIMENTS_ROOT
from src.utils.logger import Logger
from src.maskers.masker import Masker
from src.utils.explain.operations import get_experiment_xai_dir
from src.maskers.sq_patches_maskers import SqPatchesSaliencyMasker, SqPatchesRandomMasker
from src.maskers.semantic_maskers import SemanticSaliencyMasker, SemanticRandomMasker
from data.dataloaders import TestDataLoader
from src.utils.models.model_tester import ModelTester

logger = Logger(__name__)

def get_experiment_faith_dir(experiment_id: str, xai_algorithm: str, xai_entry: str, faith_entry: str) -> str:
    experiment_ft_dir = os.path.join(EXPERIMENTS_ROOT, experiment_id, "faithfulness", xai_algorithm, xai_entry, faith_entry)
    os.makedirs(experiment_ft_dir, exist_ok=True)
    return experiment_ft_dir

def compute_mask_rates(mask_ceil: float, mask_step: float) -> List[float]:
    mask_ceil, mask_step = Decimal(str(mask_ceil)), Decimal(str(mask_step))
    full_steps = int(mask_ceil // mask_step)
    rates = [float(mask_step * idx) for idx in range(1, full_steps + 1)]
    
    append_ceiling = mask_step * full_steps != mask_ceil
    if append_ceiling: rates.append(float(mask_ceil))
    
    return rates

def retrieve_test_instances_for_faithfulness_process(experiment_ft_dir: str, experiment_metadata: Dict[str, Any], xai_instances_metadata: Dict[str, Any]) -> List[str]:
    explained = xai_instances_metadata.get("INSTANCES")
    if not explained: 
        message = "No completed XAI instances were found."
        logger.error(message)
        raise ValueError(message)
    else: explained_instances = set(explained)
    
    retrieved_instance_paths = []
    
    manifest_path = os.path.join(experiment_ft_dir, "n_crops_per_instance.json")
    with open(manifest_path, 'r', encoding="utf-8") as f: crops_per_instance = json.load(f)
    
    test_instance_paths = list(crops_per_instance.get("test").keys())
    
    for instance_path in test_instance_paths:
        instance_name = os.path.splitext(os.path.basename(instance_path))[0]
        if instance_name in explained_instances:
            retrieved_instance_paths.append(instance_path)
    
    if not retrieved_instance_paths:
        message = "No valid instances found for the Faithfulness process"
        logger.error(message)
        raise ValueError(message)

    seen_names = set()
    for instance_path in retrieved_instance_paths:
        instance_name = os.path.splitext(os.path.basename(instance_path))[0]
        if instance_name in seen_names:
            raise ValueError(f"Duplicate instance name '{instance_name}' would overwrite masked pages and crops.")
        seen_names.add(instance_name)

    return retrieved_instance_paths

def get_masker(experiment_id: str, dataset: str, xai_algorithm: str, xai_entry: str, faith_entry: str, mask_rule: str,
               mask_rates: List[float], patches_color: str, random_seed: int, mean_rgb: List[float],
               xai_metadata: Dict[str, Any]) -> Masker:
    xai_hyperparameters = xai_metadata[xai_algorithm][xai_entry]["HYPERPARAMETERS"]
    segmentation_type, segments_dim = xai_hyperparameters.get("segmentation_type"), xai_hyperparameters.get("segments_dim")

    maskers = {
        "sqpatches": {
            "saliency": SqPatchesSaliencyMasker,
            "random": SqPatchesRandomMasker,
        },
        "semantic": {
            "saliency": SemanticSaliencyMasker,
            "random": SemanticRandomMasker,
        },
    }

    masker_class = maskers[segmentation_type][mask_rule]
    masker_options = {"segments_dim": segments_dim}
    if segmentation_type == "sqpatches": masker_options["mean_rgb"] = mean_rgb
    
    return masker_class(experiment_id, dataset, xai_algorithm, xai_entry, faith_entry, mask_rates, patches_color, random_seed, **masker_options)

def create_test_sets(experiment_id: str, xai_algorithm: str, xai_entry: str, faith_entry: str, instance_paths: List[str], mask_rates: List[float], crop_size: int, experiment_metadata: Dict[str, Any]):
    """Build the baseline from source pages and the other rates from already padded masked pages."""
    if not instance_paths: raise ValueError("No test instances were selected for faithfulness.")

    all_mask_rates = [0.0] + mask_rates
    experiment_faith_dir = get_experiment_faith_dir(experiment_id, xai_algorithm, xai_entry, faith_entry)
    experiment_xai_dir = get_experiment_xai_dir(experiment_id, xai_algorithm, xai_entry)
    masked_pages_root = os.path.join(EXPERIMENTS_ROOT, experiment_id, "masked_images", xai_algorithm, xai_entry, faith_entry)
    
    test_sets_dir = os.path.join(experiment_faith_dir, "test_sets")
    classes = experiment_metadata["CLASSES"]
    for mr in all_mask_rates:
        for cls in classes:
            os.makedirs(os.path.join(test_sets_dir, str(mr), cls), exist_ok=True)
  
    crop_retriever = CropRetriever(crop_size)
    
    def process_instance(instance_path: str) -> None:
        instance_name = os.path.splitext(os.path.basename(instance_path))[0]
        cls = os.path.basename(os.path.dirname(os.path.dirname(instance_path)))
        coordinates_path = os.path.join(experiment_xai_dir, instance_name, "crop_coordinates.csv")
        crop_coordinates = pd.read_csv(coordinates_path)
        expected_page_size = None

        for mr in all_mask_rates:
            if mr == 0.0:
                image_path = instance_path
            else:
                image_path = os.path.join(masked_pages_root, f"mask_rate{mr}", f"{instance_name}.png")

            with Image.open(image_path) as image:
                if mr == 0.0:
                    page_image = CropRetriever.prepare_page_image(image, crop_coordinates)
                else:
                    # Masked pages already include the padding used for the segment map.
                    page_image = image.convert("RGB")
                with page_image as rgb_image:
                    if mr == 0.0:
                        expected_page_size = rgb_image.size
                    elif rgb_image.size != expected_page_size:
                        raise ValueError(f"Masked page dimensions differ from the baseline for '{instance_name}' at rate {mr}.")
                    crops = crop_retriever.get_crops(rgb_image)
                    try:
                        output_dir = os.path.join(test_sets_dir, str(mr), cls)
                        id_pad_width = len(str(len(crops)))
                        for n, crop in enumerate(crops, start=1):
                            crop.save(os.path.join(output_dir, f"{instance_name}_crop{n:0{id_pad_width}d}.png"))
                    finally:
                        for crop in crops: crop.close()

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(process_instance, instance_path) for instance_path in instance_paths]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Creating test sets", dynamic_ncols=True):
            future.result()

def evaluate_faithfulness(experiment_faith_dir: str, model: nn.Module, mask_rates: List[float], mean_: List[float], std_: List[float],
                          experiment_metadata: Dict[str, Any], ft_metadata: Dict[str, Any], device: str):
    classes = sorted(experiment_metadata["CLASSES"])
    class_ids = list(range(len(classes)))
    batch_size = ft_metadata["HYPERPARAMETERS"].get("batch_size")
    
    crop_metrics, page_metrics = {}, {}
    logits_rows, probs_rows = [], []
    
    for rate in [0.0] + mask_rates:
        test_set_dir = os.path.join(experiment_faith_dir, "test_sets", str(rate))
        test_dl = TestDataLoader(test_set_dir, classes, batch_size, model.get_input_size(), mean_, std_, device, num_workers=4)
        results = ModelTester(model, test_dl, experiment_metadata, ft_metadata, device)()

        crop_metrics[str(rate)] = {
            "accuracy": float(accuracy_score(results.crop_labels, results.crop_preds)),
            "macro_f1": float(f1_score(results.crop_labels, results.crop_preds, labels=class_ids, average="macro", zero_division=0)),
        }
        page_metrics[str(rate)] = {
            "accuracy": float(accuracy_score(results.page_labels, results.page_preds)),
            "macro_f1": float(f1_score(results.page_labels, results.page_preds, labels=class_ids, average="macro", zero_division=0)),
        }

        for crop_id, page_id, label, logits, probs in zip(results.crop_ids, results.page_ids, results.crop_labels, results.crop_logits, results.crop_probs):
            common = {
                "mask_rate": rate,
                "instance_name": os.path.basename(page_id),
                "crop_filename": os.path.basename(crop_id),
                "true_class": classes[label],
                "crop_id": crop_id,
            }
            logits_rows.append({**common, **dict(zip((f"logit_{cls}" for cls in classes), logits))})
            probs_rows.append({**common, **dict(zip((f"prob_{cls}" for cls in classes), probs))})

    pd.DataFrame(logits_rows).to_csv(os.path.join(experiment_faith_dir, "faithfulness_logits_report.csv"), index=False)
    pd.DataFrame(probs_rows).to_csv(os.path.join(experiment_faith_dir, "faithfulness_probs_report.csv"), index=False)
    
    faith_crop_level_path = os.path.join(experiment_faith_dir, "faithfulness_crop_level.json")
    with open(faith_crop_level_path, 'w', encoding="utf-8") as f: json.dump(crop_metrics, f, indent=4)
    faith_page_level_path = os.path.join(experiment_faith_dir, "faithfulness_page_level.json")
    with open(faith_page_level_path, 'w', encoding="utf-8") as f: json.dump(page_metrics, f, indent=4)

def remove_test_sets(experiment_faith_dir: str):
    test_sets_dir = os.path.join(experiment_faith_dir, "test_sets")
    if os.path.isdir(test_sets_dir):
        shutil.rmtree(test_sets_dir)

def remove_masked_images(masking_root: str, faith_entry: str):
    masked_images_dir = os.path.join(masking_root, faith_entry)
    if os.path.isdir(masked_images_dir):
        shutil.rmtree(masked_images_dir)
