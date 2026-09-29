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
