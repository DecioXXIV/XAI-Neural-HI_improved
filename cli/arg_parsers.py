from argparse import ArgumentParser, ArgumentTypeError

from src import CLASSIFIERS, METRICS, OPTIMIZERS, LR_SCHEDULERS, TRAIN_TRANSFORMS, FT_MODES
from data import DATASETS
from src.utils.logger import Logger

from cli.arg_validators import validate_setup_args, validate_fine_tuning_args

logger = Logger(__name__)

def str2bool(value):
    if isinstance(value, bool): return value
    if value.lower() in ("yes", "true", 't', 'y', '1'): return True
    elif value.lower() in ("no", "false", 'f', 'n', '0'): return False
    else: raise ArgumentTypeError("Boolean value expected.")

### ################ ###
### SETUP EXPERIMENT ###
### ################ ###
def get_setup_experiment_args():
    parser = ArgumentParser()
    parser.add_argument("-experiment_id", type=str, required=True)
    parser.add_argument("-model_name", type=str, required=True, choices=CLASSIFIERS)
    parser.add_argument("-dataset", type=str, required=True, choices=DATASETS)
    parser.add_argument("-classes", type=str, required=True)
    return validate_setup_args(parser.parse_args())

### ########### ###
### FINE-TUNING ###
### ########### ###
def get_fine_tuning_args():
    parser = ArgumentParser()
    parser.add_argument("-experiment_id", type=str, required=True)
    parser.add_argument("-steering_metric", type=str, default="loss", choices=METRICS)
    parser.add_argument("-ch_layers", type=str, required=True)
    parser.add_argument("-crop_size", type=int, required=True)
    parser.add_argument("-batch_size", type=int, required=True)
    parser.add_argument("-optimizer", type=str, required=True, choices=OPTIMIZERS)
    parser.add_argument("-weight_decay", type=float, default=0.0001)
    parser.add_argument("-lr", type=float, required=True)
    parser.add_argument("-lr_scheduler", type=str, required=True, choices=LR_SCHEDULERS)
    parser.add_argument("-lr_final_decay_ratio", type=float, default=0.01)
    parser.add_argument("-label_smoothing", type=float, default=0.0)
    parser.add_argument("-early_stopping", type=str2bool, default=True)
    parser.add_argument("-es_patience", type=int, default=None)
    parser.add_argument("-train_replicas", type=int, default=1)
    parser.add_argument("-random_seed", type=int, default=None)
    parser.add_argument("-epochs", type=int, default=50)
    parser.add_argument("-train_transforms", type=str, required=True, choices=TRAIN_TRANSFORMS)
    parser.add_argument("-ft_mode", type=str, required=True, choices=FT_MODES)
    parser.add_argument("-keep_crops", type=str2bool, default=False)
    return validate_fine_tuning_args(parser.parse_args())
