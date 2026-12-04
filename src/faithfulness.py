from cli.arg_parsers import get_faithfulness_args
from src.utils.metadata.operations import get_experiment_metadata, get_xai_metadata, get_faithfulness_metadata, initialize_faithfulness_entry, get_xai_instances_metadata, get_fine_tuning_metadata, add_end_timestamp_to_faithfulness_metadata
from src.utils.fine_tuning.operations import get_experiment_ft_dir, compute_train_rgb_mean_std, load_model
from src.utils.explain.operations import get_experiment_xai_dir
from src.utils.faithfulness.operations import get_experiment_faith_dir, compute_mask_rates, retrieve_test_instances_for_faithfulness_process, get_masker, create_test_sets, evaluate_faithfulness, remove_test_sets, remove_masked_images
from src.utils.models.model_utils import setup_device
from src.utils.logger import Logger

logger = Logger(__name__)

if __name__ == "__main__":
    EXPERIMENT_ID, XAI_ALGORITHM, XAI_ENTRY, MASK_CEIL, MASK_STEP, MASK_RULE, PATCHES_COLOR, KEEP_MASKED_IMAGES, KEEP_TEST_SETS, RANDOM_SEED = get_faithfulness_args()
    
    EXPERIMENT_METADATA = get_experiment_metadata(EXPERIMENT_ID)
    XAI_METADATA = get_xai_metadata(EXPERIMENT_ID)
    FAITHFULNESS_METADATA = get_faithfulness_metadata(EXPERIMENT_ID)
    FAITHFULNESS_METADATA, FAITHFULNESS_ENTRY = initialize_faithfulness_entry(EXPERIMENT_ID, XAI_ALGORITHM, XAI_ENTRY, MASK_CEIL, MASK_STEP, MASK_RULE, PATCHES_COLOR, RANDOM_SEED, XAI_METADATA, FAITHFULNESS_METADATA)
    
    EXPERIMENT_FT_DIR = get_experiment_ft_dir(EXPERIMENT_ID)
    EXPERIMENT_XAI_DIR = get_experiment_xai_dir(EXPERIMENT_ID, XAI_ALGORITHM, XAI_ENTRY)
    
    if FAITHFULNESS_ENTRY not in FAITHFULNESS_METADATA[XAI_ALGORITHM][XAI_ENTRY]:
        EXPERIMENT_FAITH_DIR = get_experiment_faith_dir(EXPERIMENT_ID, XAI_ALGORITHM, XAI_ENTRY, FAITHFULNESS_ENTRY)
        
        mask_rates = compute_mask_rates(MASK_CEIL, MASK_STEP)
        
        XAI_INSTANCES_METADATA = get_xai_instances_metadata(EXPERIMENT_XAI_DIR)
        INSTANCE_PATHS = retrieve_test_instances_for_faithfulness_process(EXPERIMENT_FT_DIR, EXPERIMENT_METADATA, XAI_INSTANCES_METADATA)
        
        DATASET = EXPERIMENT_METADATA.get("DATASET")
        mean_, std_ = compute_train_rgb_mean_std(EXPERIMENT_FT_DIR, EXPERIMENT_METADATA)
        masker = get_masker(EXPERIMENT_ID, DATASET, XAI_ALGORITHM, XAI_ENTRY, FAITHFULNESS_ENTRY, MASK_RULE, mask_rates, PATCHES_COLOR, RANDOM_SEED, mean_, XAI_METADATA)
        masker(INSTANCE_PATHS)
        
        FT_METADATA = get_fine_tuning_metadata(EXPERIMENT_ID)
        crop_size = FT_METADATA["HYPERPARAMETERS"].get("crop_size")
        create_test_sets(EXPERIMENT_ID, XAI_ALGORITHM, XAI_ENTRY, FAITHFULNESS_ENTRY, INSTANCE_PATHS, mask_rates, crop_size, EXPERIMENT_METADATA)
        
        DEVICE = setup_device()
        model, _ = load_model(EXPERIMENT_FT_DIR, EXPERIMENT_METADATA, FT_METADATA, DEVICE)
        
        evaluate_faithfulness(EXPERIMENT_FAITH_DIR, model, mask_rates, mean_, std_, EXPERIMENT_METADATA, FT_METADATA, DEVICE)

        if not KEEP_TEST_SETS: remove_test_sets(EXPERIMENT_FAITH_DIR)
        if not KEEP_MASKED_IMAGES: remove_masked_images(masker.masking_root, FAITHFULNESS_ENTRY)
        add_end_timestamp_to_faithfulness_metadata(EXPERIMENT_ID, FAITHFULNESS_METADATA, XAI_ALGORITHM, XAI_ENTRY, FAITHFULNESS_ENTRY)

        logger.info(f"*** Experiment: {EXPERIMENT_ID}, XAI Algorithm: {XAI_ALGORITHM}, XAI Entry: {XAI_ENTRY} -> END OF FAITHFULNESS PROCESS FOR ENTRY '{FAITHFULNESS_ENTRY}'***\n")
    
    else: logger.warning(f"Faithfulness evaluation for entry '{FAITHFULNESS_ENTRY}' has already been completed.\n")
