import os, torch

from cli.arg_parsers import get_fine_tuning_args
from src.utils.logger import Logger
from src.utils.metadata.operations import get_experiment_metadata, check_fine_tuning_metadata_exists, get_fine_tuning_metadata, inizialize_fine_tuning_metadata
from src.utils.models.model_utils import setup_device, train_model, test_model
from src.utils.fine_tuning.operations import get_experiment_ft_dir, create_dataset, compute_train_rgb_mean_std, set_random_seed, load_model, get_dataloader, remove_subdirectories

logger = Logger(__name__)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if __name__ == "__main__":
    EXPERIMENT_ID, METRIC, CH_LAYERS, CROP_SIZE, BATCH_SIZE, OPTIMIZER, LR, LR_SCHEDULER, LR_FINAL_DECAY_RATIO, WEIGHT_DECAY, LABEL_SMOOTHING, EARLY_STOPPING, ES_PATIENCE, TRAIN_REPLICAS, RANDOM_SEED, EPOCHS, TRAIN_TRANSFORMS, FT_MODE, KEEP_CROPS = get_fine_tuning_args()
    
    EXPERIMENT_METADATA = get_experiment_metadata(EXPERIMENT_ID)
    if check_fine_tuning_metadata_exists(EXPERIMENT_ID):
        FT_METADATA = get_fine_tuning_metadata(EXPERIMENT_ID)
    else:
        FT_METADATA = inizialize_fine_tuning_metadata(EXPERIMENT_ID, METRIC, CH_LAYERS, CROP_SIZE, BATCH_SIZE, OPTIMIZER, LR, LR_SCHEDULER, LR_FINAL_DECAY_RATIO, WEIGHT_DECAY, LABEL_SMOOTHING, EARLY_STOPPING, ES_PATIENCE, TRAIN_REPLICAS, RANDOM_SEED, EPOCHS, TRAIN_TRANSFORMS, FT_MODE)
    
    EXPERIMENT_FT_DIR = get_experiment_ft_dir(EXPERIMENT_ID)
    DEVICE = setup_device()
    
    logger.info(f"*** Experiment: {EXPERIMENT_ID} -> START OF FINE TUNING-PROCESS ***\n")
    
    ### PHASE 1: DATASET CREATION ###
    logger.info("PHASE 1 -> DATASET CREATION")
    create_dataset(EXPERIMENT_FT_DIR, EXPERIMENT_METADATA, FT_METADATA)
    mean_, std_ = compute_train_rgb_mean_std(EXPERIMENT_FT_DIR, EXPERIMENT_METADATA)
    
    logger.info("Dataset creation completed!\n")
    
    ### PHASE 2: MODEL FINE-TUNING ###
    if "MODEL_FINE_TUNING" in FT_METADATA["TIMESTAMPS"]:
        logger.warning("Skipping PHASE 2 (Model Fine-Tuning): it has already been completed!\n")
    else:
        logger.info("PHASE 2 -> MODEL FINE-TUNING")
        RANDOM_SEED = FT_METADATA["HYPERPARAMETERS"].get("random_seed")
        set_random_seed(RANDOM_SEED)
        
        model, resume_cp = load_model(EXPERIMENT_FT_DIR, EXPERIMENT_METADATA, FT_METADATA, DEVICE)
        train_dl = get_dataloader(EXPERIMENT_FT_DIR, "train", model.get_input_size(), mean_, std_, EXPERIMENT_METADATA, FT_METADATA, DEVICE, num_workers=4)
        val_dl = get_dataloader(EXPERIMENT_FT_DIR, "validation", model.get_input_size(), mean_, std_, EXPERIMENT_METADATA, FT_METADATA, DEVICE, num_workers=4)

        train_model(EXPERIMENT_ID, EXPERIMENT_FT_DIR, model, resume_cp, train_dl, val_dl, FT_METADATA, DEVICE)
        
        logger.info("Model fine-tuning completed successfully!\n")
    
    ### PHASE 3: MODEL TESTING ###
    if "MODEL_TESTING" in FT_METADATA["TIMESTAMPS"]:
        logger.warning("Skipping PHASE 3 (Model Testing): it has already been completed!\n")
    else:
        logger.info(f"PHASE 3 -> MODEL TESTING")
        
        model, _ = load_model(EXPERIMENT_FT_DIR, EXPERIMENT_METADATA, FT_METADATA, DEVICE)
        test_dl = get_dataloader(EXPERIMENT_FT_DIR, "test", model.get_input_size(), mean_, std_, EXPERIMENT_METADATA, FT_METADATA, DEVICE, num_workers=4)
        test_model(EXPERIMENT_ID, EXPERIMENT_FT_DIR, model, test_dl, EXPERIMENT_METADATA, FT_METADATA, DEVICE)
        
        logger.info("Model testing completed successfully!\n")
    
    if not KEEP_CROPS: remove_subdirectories(EXPERIMENT_FT_DIR, EXPERIMENT_METADATA)
    
    logger.info(f"*** Experiment: {EXPERIMENT_ID} -> END OF FINE TUNING-PROCESS ***\n")
