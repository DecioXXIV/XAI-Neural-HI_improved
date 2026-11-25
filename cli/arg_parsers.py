from argparse import ArgumentParser, ArgumentTypeError

from src import CLASSIFIERS, METRICS, OPTIMIZERS, LR_SCHEDULERS, TRAIN_TRANSFORMS, FT_MODES, EXPLAINERS, SEGMENTATIONS, INK_SEG_GROUPING_METHODS
from data import DATASETS
from src.utils.logger import Logger

from cli.arg_validators import validate_setup_args, validate_fine_tuning_args, validate_segment_args, validate_explain_args, validate_faithfulness_args, validate_cm_agreement_args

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

### ####### ###
### EXPLAIN ###
### ####### ###
def get_segment_args():
    parser = ArgumentParser()
    parser.add_argument("-dataset", type=str, required=True, choices=DATASETS)
    parser.add_argument("-seg_type", type=str, required=True, choices=["semantic"])
    return validate_segment_args(parser.parse_args())

def get_explain_args():
    parser = ArgumentParser()
    parser.add_argument("-experiment_id", type=str, required=True)
    parser.add_argument("-xai_algorithm", type=str, required=True, choices=EXPLAINERS)
    parser.add_argument("-xai_details", type=str, default="base")
    parser.add_argument("-subsample", type=str, default="test", choices=["train", "validation", "test", "validation+test", "all"])
    parser.add_argument("-labels", type=str, default="gt")
    parser.add_argument("-save_samples", type=str2bool, default=False, help="Save perturbed sample PNG images.")
    parser.add_argument("-save_samples_info", type=str2bool, default=False, help="Save masked segment information in samples_info.json.")
    parser.add_argument("-seg_type", type=str, required=True, choices=SEGMENTATIONS)
    parser.add_argument("-patch_dim", type=int, default=None)
    parser.add_argument("-aggressiveness", type=int, default=0, help="Maximum sub-splits per initial word segment; 0 disables splitting.")
    parser.add_argument("-grouping_method", type=str, default="hull", choices=INK_SEG_GROUPING_METHODS)
    parser.add_argument("-alpha", type=float, default=0.75, help="Weight of cut quality; centrality uses 1-alpha.")
    parser.add_argument("-num_samples", type=int, default=1024)
    parser.add_argument("-kernel_width", type=float, default=None)
    parser.add_argument("-batch_size", type=int, default=32, help="Maximum perturbed instances per inference batch; 0 uses a single batch per crop.")
    parser.add_argument("-random_seed", type=int, default=None)
    return validate_explain_args(parser.parse_args())

### ############ ###
### FAITHFULNESS ###
### ############ ###
def get_faithfulness_args():
    parser = ArgumentParser()
    parser.add_argument("-experiment_id", type=str, required=True)
    parser.add_argument("-xai_algorithm", type=str, required=True, choices=EXPLAINERS)
    parser.add_argument("-xai_entry", type=str, required=True)
    parser.add_argument("-mask_ceil", type=float, required=True)
    parser.add_argument("-mask_step", type=float, required=True)
    parser.add_argument("-mask_rule", type=str, required=True, choices=["saliency", "random"])
    parser.add_argument("-patches_color", type=str, required=True, choices=["green", "red"])
    parser.add_argument("-keep_masked_pages", type=str2bool, default=False)
    parser.add_argument("-keep_test_sets", type=str2bool, default=False)
    parser.add_argument("-random_seed", type=int, default=None)
    return validate_faithfulness_args(parser.parse_args())

### ######### ###
### STABILITY ###
### ######### ###
def get_stability_args():
    parser = ArgumentParser()
    parser.add_argument("-experiment_id", type=str, required=True)
    parser.add_argument("-xai_algorithm", type=str, required=True, choices=EXPLAINERS)
    parser.add_argument("-xai_root_entry", type=str, required=True)
    
    args = parser.parse_args()
    return args.experiment_id, args.xai_algorithm, args.xai_root_entry

### ##################### ###
### CROSS-MODEL AGREEMENT ###
### ##################### ###
def get_cm_agreement_args():
    parser = ArgumentParser()
    parser.add_argument("-experiment_id1", type=str, required=True)
    parser.add_argument("-experiment_id2", type=str, required=True)
    parser.add_argument("-xai_algorithm", type=str, required=True, choices=EXPLAINERS)
    parser.add_argument("-xai_entry1", type=str, required=True)
    parser.add_argument("-xai_entry2", type=str, required=True)
    parser.add_argument("-n_bootstrap", type=int, default=20000)
    parser.add_argument("-random_seed", type=int, default=None)
    return validate_cm_agreement_args(parser.parse_args())
