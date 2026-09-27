import os

from cli.arg_parsers import get_setup_experiment_args
from src.utils.constants import EXPERIMENTS_ROOT
from src.utils.metadata.operations import create_experiment_metadata

if __name__ == "__main__":
    EXPERIMENT_ID, MODEL_NAME, DATASET, CLASSES = get_setup_experiment_args()
    
    try: create_experiment_metadata(EXPERIMENT_ID, MODEL_NAME, DATASET, CLASSES)
    except (FileExistsError, OSError): raise SystemExit(1)
    
    EXPERIMENT_DIR = os.path.join(EXPERIMENTS_ROOT, EXPERIMENT_ID)
    os.makedirs(EXPERIMENT_DIR, exist_ok=True)