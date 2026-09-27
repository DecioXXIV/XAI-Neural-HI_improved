from data import SCRIBES_TO_DATASET
from src.utils.logger import Logger

logger = Logger(__name__)

### ################ ###
### SETUP EXPERIMENT ###
### ################ ###
def validate_setup_args(args):
    experiment_id, model_name, dataset, classes = args.experiment_id, args.model_name, args.dataset, args.classes
    
    classes = sorted({cls.strip() for cls in classes.split(',') if cls.strip()})
    
    if len(classes) < 2:
        message = "At least two distinct classes must be specified"
        logger.error(message)
        raise ValueError(message)

    valid_classes = SCRIBES_TO_DATASET.get(dataset)
    invalid_classes = sorted(set(classes) - set(valid_classes))
    
    if invalid_classes:
        message = f"Invalid classes '{invalid_classes}' for dataset '{dataset}'. Valid classes are: '{valid_classes}'"
        logger.error(message)
        raise ValueError(message)
    
    return experiment_id, model_name, dataset, classes