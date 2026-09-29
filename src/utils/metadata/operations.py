import os
import numpy as np
from typing import List, Dict, Any

from src.utils.constants import METADATA_ROOT
from src.utils.logger import Logger
from src.utils.metadata.metadata_handler import MetadataHandler

GENERAL_METADATA_FILENAME = "general-metadata.json"
FINE_TUNING_METADATA_FILENAME = "ft-metadata.json"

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
    