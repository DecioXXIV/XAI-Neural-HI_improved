import numpy as np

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

### ########### ###
### FINE-TUNING ###
### ########### ###
def validate_fine_tuning_args(args):
    experiment_id = args.experiment_id
    metric, ch_layers, batch_size, crop_size = args.steering_metric, args.ch_layers, args.batch_size, args.crop_size
    optimizer, lr, lr_scheduler, lr_final_decay_ratio = args.optimizer, args.lr, args.lr_scheduler, args.lr_final_decay_ratio
    weight_decay, label_smoothing, early_stopping, es_patience = args.weight_decay, args.label_smoothing, args.early_stopping, args.es_patience
    train_replicas, random_seed, epochs, train_transforms, ft_mode, keep_crops =  args.train_replicas, args.random_seed, args.epochs, args.train_transforms, args.ft_mode, args.keep_crops
    
    error_trigger, error_messages = False, []
    
    if crop_size <= 0:
        error_messages.append("'crop_size' must be a positive integer")
        error_trigger = True
    if batch_size <= 0:
        error_messages.append("'batch_size' must be a positive integer")
        error_trigger = True
    if lr <= 0:
        error_messages.append("'lr' must be a positive float")
        error_trigger = True
    if not (0 < lr_final_decay_ratio < 1):
        error_messages.append("'lr_final_decay_ratio' must be a float in the range (0, 1)")
        error_trigger = True
    if not (0 <= weight_decay < 1):
        error_messages.append("'weight_decay' must be a float in the range [0, 1)")
        error_trigger = True
    if not (0 <= label_smoothing < 1):
        error_messages.append("'label_smoothing' must be a float in the range [0, 1)")
        error_trigger = True
    if early_stopping and (es_patience is None or es_patience <= 0):
        error_messages.append("'early_stopping_patience' must be a positive integer when 'early_stopping' is enabled")
        error_trigger = True
    if train_replicas <= 0:
        error_messages.append("'train_replicas must' be a positive integer")
        error_trigger = True
    if random_seed is not None and not (0 <= random_seed < 2**32):
        error_messages.append("'random_seed' must be a an integer in [0, 2**32)")
        error_trigger = True
    if epochs <= 0:
        error_messages.append("'epochs' must be a positive integer")
        error_trigger = True
    
    if error_trigger:
        for message in error_messages:
            logger.error(message)
        raise ValueError("Reset the Fine-Tuning hyperparameters.")
    
    return experiment_id, metric, ch_layers, crop_size, batch_size, optimizer, lr, lr_scheduler, lr_final_decay_ratio, weight_decay, label_smoothing, early_stopping, es_patience, train_replicas, random_seed, epochs, train_transforms, ft_mode, keep_crops

### ####### ###
### EXPLAIN ###
### ####### ###
def validate_segment_args(args):
    return args.dataset, args.seg_type

def validate_explain_args(args):
    experiment_id = args.experiment_id
    xai_algorithm, xai_details, subsample, labels, save_samples = args.xai_algorithm, args.xai_details, args.subsample, args.labels, args.save_samples
    save_samples_info = args.save_samples_info
    seg_type, patch_dim, aggressiveness, grouping_method, num_samples, kernel_width = args.seg_type, args.patch_dim, args.aggressiveness, args.grouping_method, args.num_samples, args.kernel_width
    alpha = getattr(args, "alpha", 0.75)
    batch_size, random_seed = args.batch_size, args.random_seed
    
    error_trigger, error_messages = False, []
    
    if batch_size < 0:
        error_messages.append("'batch_size' must be a non-negative integer")
        error_trigger = True
    if random_seed is not None and not 0 <= random_seed < 2**32:
        error_messages.append("'random_seed' must be an integer in [0, 2**32) or None")
        error_trigger = True

    if xai_algorithm in ("Lime", "GLimeBinomial"):
        if num_samples <= 0:
            error_messages.append("'num_samples' must be a positive integer for the selected XAI algorithm")
            error_trigger = True
        if kernel_width is not None and kernel_width <= 0:
            error_messages.append("'kernel_width' must be a positive float for the selected XAI algorithm")
            error_trigger = True
    
    if seg_type == "sq_patches":
        if patch_dim is None:
            error_messages.append("'patch_dim' must be specified when seg_type is 'sq_patches'")
            error_trigger = True
        elif patch_dim <= 0:
            error_messages.append("'patch_dim' must be a positive integer")
            error_trigger = True

    elif seg_type == "ink_based":
        if aggressiveness < 0:
            error_messages.append("'aggressiveness' must be a non-negative integer")
            error_trigger = True
        if not 0 <= alpha <= 1:
            error_messages.append("'alpha' must be a float in [0, 1]")
            error_trigger = True
    
    if error_trigger:
        for message in error_messages:
            logger.error(message)
        raise ValueError("Reset the Explain hyperparameters.")
    
    if xai_algorithm in ("Lime", "GLimeBinomial") and random_seed is None:
        random_seed = int(np.random.randint(0, 2**32, dtype=np.uint32))
        logger.warning(f"'random_seed' is 'None' for {xai_algorithm}. Randomized to {random_seed}")

    return experiment_id, xai_algorithm, xai_details, subsample, labels, save_samples, save_samples_info, seg_type, patch_dim, aggressiveness, grouping_method, num_samples, kernel_width, alpha, batch_size, random_seed

### ############ ###
### FAITHFULNESS ###
### ############ ###
def validate_faithfulness_args(args):
    experiment_id = args.experiment_id 
    xai_algorithm, xai_entry = args.xai_algorithm, args.xai_entry
    mask_ceil, mask_step, mask_rule = args.mask_ceil, args.mask_step, args.mask_rule
    patches_color = args.patches_color
    keep_masked_pages, keep_test_sets = args.keep_masked_pages, args.keep_test_sets
    random_seed = args.random_seed
    
    error_trigger, error_messages = False, []
    
    if mask_ceil <= 0.0 or mask_ceil > 1.0:
        error_trigger = True
        error_messages.append("'mask_ceil' must be a float in the range (0.0, 1.0]")
    
    if mask_step <= 0.0 or mask_step > 1.0:
        error_trigger = True
        error_messages.append("'mask_step' must be a float in the range (0.0, 1.0]")
    
    if mask_step >= mask_ceil:
        error_trigger = True
        error_messages.append("'mask_step' must be less than 'mask_ceil' to ensure at least one masking step")
    
    if error_trigger:
        for message in error_messages:
            logger.error(message)
        raise ValueError("Reset the Faithfulness hyperparameters.")
            
    if random_seed is None:
        random_seed = int(np.random.randint(0, 2**32, dtype=np.uint32))
        logger.warning(f"'random_seed' is 'None'. Randomized to {random_seed}")
    
    return experiment_id, xai_algorithm, xai_entry, mask_ceil, mask_step, mask_rule, patches_color, keep_masked_pages, keep_test_sets, random_seed

### ##################### ###
### CROSS-MODEL AGREEMENT ###
### ##################### ###
def validate_cm_agreement_args(args):
    experiment_id1, experiment_id2 = args.experiment_id1, args.experiment_id2
    xai_algorithm, xai_entry1, xai_entry2 = args.xai_algorithm, args.xai_entry1, args.xai_entry2
    n_bootstrap, random_seed = args.n_bootstrap, args.random_seed

    error_trigger, error_messages = False, []
    
    if n_bootstrap < 2: 
        error_trigger = True
        error_messages.append("'n_bootstrap' must be at least 2.")
    
    if random_seed is not None and not 0 <= random_seed < 2**32:
        error_trigger = True
        error_messages.append("'random_seed' must be an integer in [0, 2**32).")
    
    if error_trigger:
        for message in error_messages: logger.error(message)
        raise ValueError("Reset the Cross-Model Agreement hyperparameters.")
    
    if random_seed is None:
        random_seed = int(np.random.randint(0, 2**32, dtype=np.uint32))
        logger.warning(f"'random_seed' is 'None'. Randomized to {random_seed}")
    
    return experiment_id1, experiment_id2, xai_algorithm, xai_entry1, xai_entry2, n_bootstrap, random_seed
