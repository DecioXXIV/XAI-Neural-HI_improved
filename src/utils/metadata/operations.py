import os, tempfile
from datetime import datetime
import numpy as np
from typing import List, Dict, Any, Tuple

from src import SQ_PATCHES_BASE_DIMS
from src.utils.constants import METADATA_ROOT
from src.utils.explain.square_patches_segments_handler import SquarePatchesSegmentsHandler
from src.utils.explain.ink_based_segments_handler import InkBasedSegmentsHandler
from src.utils.logger import Logger
from src.utils.metadata.metadata_handler import MetadataHandler

GENERAL_METADATA_FILENAME = "general-metadata.json"
FINE_TUNING_METADATA_FILENAME = "ft-metadata.json"
XAI_METADATA_FILENAME = "xai-metadata.json"
XAI_INSTANCES_METADATA_FILENAME = "xai-instances-metadata.json"
FAITHFULNESS_METADATA_FILENAME = "faithfulness-metadata.json"

logger = Logger(__name__)

### ################ ###
### GENERAL METADATA ###
### ################ ###
def create_experiment_metadata(experiment_id: str, model_name: str, dataset: str, classes: List[str]):
    exp_metadata_dir = os.path.join(METADATA_ROOT, experiment_id)
    exp_metadata_path = os.path.join(exp_metadata_dir, GENERAL_METADATA_FILENAME)
    
    if os.path.exists(exp_metadata_path):
        message = f"Experiment ID '{experiment_id}' already exists. Please choose a unique experiment ID.\n"
        logger.error(message)
        raise FileExistsError(message)
    
    os.makedirs(exp_metadata_dir, exist_ok=True)
    exp_metadata = {
        "EXPERIMENT_ID": experiment_id, 
        "MODEL_NAME": model_name, 
        "DATASET": dataset, 
        "CLASSES": classes
    }
    
    MetadataHandler(exp_metadata_path).save_metadata(exp_metadata)
    logger.info(f"Metadata successfully created for Experiment: '{experiment_id}'\n")

def get_experiment_metadata(experiment_id: str) -> Dict[str, Any]:
    exp_metadata_path = os.path.join(METADATA_ROOT, experiment_id, GENERAL_METADATA_FILENAME)
    return MetadataHandler(exp_metadata_path).load_metadata()

### #################### ###
### FINE-TUNING METADATA ###
### #################### ###
def check_fine_tuning_metadata_exists(experiment_id: str) -> bool:
    ft_metadata_path = os.path.join(METADATA_ROOT, experiment_id, FINE_TUNING_METADATA_FILENAME)
    return os.path.exists(ft_metadata_path)

def get_fine_tuning_metadata(experiment_id: str) -> Dict[str, Any]:
    ft_metadata_path = os.path.join(METADATA_ROOT, experiment_id, FINE_TUNING_METADATA_FILENAME)
    return MetadataHandler(ft_metadata_path).load_metadata()

def inizialize_fine_tuning_metadata(experiment_id: str, metric: str, ch_layers: str, crop_size: int, batch_size: int, optimizer: str,
                                    lr: float, lr_scheduler: str, lr_final_decay_ratio: float, weight_decay: float, label_smoothing: float,
                                    early_stopping: bool, es_patience: int, train_replicas: int, random_seed: int | None, epochs: int,
                                    train_transforms: str, ft_mode: str) -> Dict[str, Any]:
    ft_metadata = {}
    
    if random_seed is None:
        random_seed = int(np.random.randint(0, 2**32, dtype=np.uint32))
        logger.warning(f"'random_seed' is 'None'. Randomized to {random_seed}")
    
    ft_metadata["HYPERPARAMETERS"] = {"metric": metric, "ch_layers": ch_layers, "crop_size": crop_size, "batch_size": batch_size, "optimizer": optimizer,
                                      "lr": lr, "lr_scheduler": lr_scheduler, "lr_final_decay_ratio": lr_final_decay_ratio, "weight_decay": weight_decay,
                                      "label_smoothing": label_smoothing, "early_stopping": early_stopping, "es_patience": es_patience, "train_replicas": train_replicas,
                                      "random_seed": random_seed, "total_epochs": epochs, "train_transforms": train_transforms, "ft_mode": ft_mode}
    ft_metadata["FINE_TUNING_DETAILS"] = {}
    ft_metadata["TIMESTAMPS"] = {}
    
    ft_metadata_path = os.path.join(METADATA_ROOT, experiment_id, FINE_TUNING_METADATA_FILENAME)
    MetadataHandler(ft_metadata_path).save_metadata(ft_metadata)
    return ft_metadata

### ############ ###
### XAI METADATA ###
### ############ ###
def get_xai_metadata(experiment_id: str) -> Dict[str, Any]:
    xai_metadata_path = os.path.join(METADATA_ROOT, experiment_id, XAI_METADATA_FILENAME)
    return MetadataHandler(xai_metadata_path).load_metadata()

def initialize_xai_entry(experiment_id: str, xai_metadata: Dict[str, Any], xai_algorithm: str, xai_details: str,
                         subsample: str, labels: str, seg_type: str, patch_dim: int, aggressiveness: int,
                         grouping_method: str, num_samples: int, kernel_width: float, alpha: float,
                         batch_size: int, random_seed: int | None) -> Tuple[Dict[str, Any], str]:
    
    if xai_algorithm not in xai_metadata: xai_metadata[xai_algorithm] = {}
    
    xai_entry = ""
    if seg_type == "sq_patches": xai_entry = f"sq_patches{patch_dim}x{patch_dim}"
    elif seg_type == "ink_based": xai_entry = f"ink_based-{grouping_method}-cuts{aggressiveness}-alpha{alpha}"
        
    if xai_algorithm in ("Lime", "GLimeBinomial"): xai_entry += f"-kw{kernel_width}-ns{num_samples}-rs{random_seed}"
    xai_entry += f"-{subsample}-{labels}-{xai_details}"
    
    if xai_entry not in xai_metadata[xai_algorithm]:
        hp_dict = {"seg_type": seg_type, "batch_size": batch_size, "subsample": subsample, "labels": labels, "xai_details": xai_details}
        if seg_type == "sq_patches": hp_dict["patch_dim"] = patch_dim
        elif seg_type == "ink_based":
            hp_dict.update({"aggressiveness": aggressiveness, "grouping_method": grouping_method, "alpha": alpha})
            
        if xai_algorithm in ("Lime", "GLimeBinomial"):
            hp_dict.update({"kernel_width": kernel_width, "num_samples": num_samples, "random_seed": random_seed})
        
        xai_metadata[xai_algorithm][xai_entry] = {"HYPERPARAMETERS": hp_dict}
        
    xai_metadata_path = os.path.join(METADATA_ROOT, experiment_id, XAI_METADATA_FILENAME)
    MetadataHandler(xai_metadata_path).save_metadata(xai_metadata)
    return xai_metadata, xai_entry

def get_xai_instances_metadata(experiment_xai_dir: str) -> Dict[str, Any]:
    xai_instances_metadata_path = os.path.join(experiment_xai_dir, XAI_INSTANCES_METADATA_FILENAME)
    if os.path.exists(xai_instances_metadata_path):
        return MetadataHandler(xai_instances_metadata_path).load_metadata()
    else: return {"INSTANCES": {}}

def record_explained_instance(experiment_xai_dir: str, xai_instances_metadata: Dict[str, Any], instance_name: str):
    """Commit a completed page atomically before updating the in-memory progress."""
    xai_instances_metadata_path = os.path.join(experiment_xai_dir, XAI_INSTANCES_METADATA_FILENAME)
    xai_instances_metadata["INSTANCES"][instance_name] = datetime.now().isoformat()
    MetadataHandler(xai_instances_metadata_path).save_metadata(xai_instances_metadata)

def add_end_timestamp_to_xai_metadata(experiment_id: str, xai_metadata: Dict[str, Any], xai_algorithm: str, xai_entry: str):
    """Atomically record completion of the selected XAI entry."""
    xai_metadata_path = os.path.join(METADATA_ROOT, experiment_id, XAI_METADATA_FILENAME)
    xai_metadata[xai_algorithm][xai_entry]["END_TIMESTAMP"] = datetime.now().isoformat()
    MetadataHandler(xai_metadata_path).save_metadata(xai_metadata)

### ##################### ###
### FAITHFULNESS METADATA ###
### ##################### ###
def get_faithfulness_metadata(experiment_id: str) -> Dict[str, Any]:
    faithfulness_metadata_path = os.path.join(METADATA_ROOT, experiment_id, FAITHFULNESS_METADATA_FILENAME)
    return MetadataHandler(faithfulness_metadata_path).load_metadata()

def initialize_faithfulness_entry(experiment_id: str, xai_algorithm: str, xai_entry: str,
                                  mask_ceil: float, mask_step: float, mask_rule: str, patches_color: str, random_seed: int,
                                  xai_metadata: Dict[str, Any], faithfulness_metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    
    if xai_algorithm not in xai_metadata:
        message = f"'{xai_algorithm}' has not been employed for generating Explanations for experiment '{experiment_id}'"
        logger.error(message)
        raise ValueError(message)
    
    if xai_entry not in xai_metadata[xai_algorithm]:
        message = f"'{xai_entry}' setup has not been employed with '{xai_algorithm}' for generating Explanations for experiment '{experiment_id}'"
        logger.error(message)
        raise ValueError(message)
    
    faithfulness_entry = f"{mask_rule}-ceil{mask_ceil}-step{mask_step}-{patches_color}"
    if mask_rule == "random": faithfulness_entry += f"-seed{random_seed}"
    
    if xai_algorithm not in faithfulness_metadata: faithfulness_metadata[xai_algorithm] = {}
    if xai_entry not in faithfulness_metadata[xai_algorithm]: faithfulness_metadata[xai_algorithm][xai_entry] = {}
    
    return faithfulness_metadata, faithfulness_entry


def add_end_timestamp_to_faithfulness_metadata(experiment_id: str, faithfulness_metadata: Dict[str, Any],
                                               xai_algorithm: str, xai_entry: str, faith_entry: str):
    faithfulness_metadata[xai_algorithm][xai_entry][faith_entry] = datetime.now().isoformat()
    faithfulness_metadata_path = os.path.join(METADATA_ROOT, experiment_id, FAITHFULNESS_METADATA_FILENAME)
    MetadataHandler(faithfulness_metadata_path).save_metadata(faithfulness_metadata)
