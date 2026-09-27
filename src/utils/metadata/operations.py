import os
from typing import List

from src.utils.constants import METADATA_ROOT
from src.utils.logger import Logger
from src.utils.metadata.metadata_handler import MetadataHandler

GENERAL_METADATA_FILENAME = "general-metadata.json"

logger = Logger(__name__)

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