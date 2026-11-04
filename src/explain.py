import os, torch

from src.utils.logger import Logger
from cli.arg_parsers import get_explain_args
from src.utils.metadata.operations import get_experiment_metadata, get_fine_tuning_metadata, get_xai_metadata, initialize_xai_entry, get_xai_instances_metadata, add_end_timestamp_to_xai_metadata
from src.utils.fine_tuning.operations import get_experiment_ft_dir, load_model
from src.utils.explain.operations import get_experiment_xai_dir, retrieve_instances_and_labels_for_explanation_process, execute_instances_preprocessing, setup_explainer, explain_instances, build_exp_visualizations
from src.utils.models.model_utils import setup_device, cleanup_memory

logger = Logger(__name__)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if __name__ == "__main__":
    EXPERIMENT_ID, XAI_ALGORITHM, XAI_DETAILS, SUBSAMPLE, LABELS, SAVE_SAMPLES, SAVE_SAMPLES_INFO, SEG_TYPE, PATCH_DIM, AGGRESSIVENESS, GROUPING_METHOD, NUM_SAMPLES, KERNEL_WIDTH, ALPHA, BATCH_SIZE, RANDOM_SEED = get_explain_args()
    
    EXPERIMENT_METADATA = get_experiment_metadata(EXPERIMENT_ID)
    FT_METADATA = get_fine_tuning_metadata(EXPERIMENT_ID)
    XAI_METADATA = get_xai_metadata(EXPERIMENT_ID)
    XAI_METADATA, XAI_ENTRY = initialize_xai_entry(EXPERIMENT_ID, XAI_METADATA, XAI_ALGORITHM, XAI_DETAILS, SUBSAMPLE, LABELS, SEG_TYPE, PATCH_DIM, AGGRESSIVENESS, GROUPING_METHOD, NUM_SAMPLES, KERNEL_WIDTH, ALPHA, BATCH_SIZE, RANDOM_SEED)
    
    EXPERIMENT_FT_DIR = get_experiment_ft_dir(EXPERIMENT_ID)
    EXPERIMENT_XAI_DIR = get_experiment_xai_dir(EXPERIMENT_ID, XAI_ALGORITHM, XAI_ENTRY)
    
    DEVICE = setup_device()

    logger.info(f"*** Experiment: {EXPERIMENT_ID} -> START OF EXPLAINABILITY PROCESS ***\n")
    model, explainer = None, None
    try:
        model, _ = load_model(EXPERIMENT_FT_DIR, EXPERIMENT_METADATA, FT_METADATA, DEVICE)

        XAI_INSTANCES_METADATA = get_xai_instances_metadata(EXPERIMENT_XAI_DIR)
        explainer = setup_explainer(EXPERIMENT_FT_DIR, XAI_ALGORITHM, XAI_ENTRY, model, EXPERIMENT_METADATA, XAI_METADATA, DEVICE, save_samples=SAVE_SAMPLES, save_samples_info=SAVE_SAMPLES_INFO)
        INSTANCE_PATHS, INSTANCE_LABELS = retrieve_instances_and_labels_for_explanation_process(EXPERIMENT_FT_DIR, EXPERIMENT_METADATA, SUBSAMPLE, LABELS)
        execute_instances_preprocessing(EXPERIMENT_XAI_DIR, INSTANCE_PATHS, XAI_ALGORITHM, XAI_ENTRY, FT_METADATA, XAI_METADATA, XAI_INSTANCES_METADATA)
        explain_instances(explainer, INSTANCE_PATHS, INSTANCE_LABELS, EXPERIMENT_XAI_DIR, XAI_INSTANCES_METADATA)
    finally:
        # Visualizations reload source pages and saved scores, so the model can be released first.
        explainer, model = None, None
        cleanup_memory(DEVICE)

    build_exp_visualizations(INSTANCE_PATHS, EXPERIMENT_XAI_DIR, XAI_INSTANCES_METADATA, SEG_TYPE)
    add_end_timestamp_to_xai_metadata(EXPERIMENT_ID, XAI_METADATA, XAI_ALGORITHM, XAI_ENTRY)

    logger.info("All the requested instances have been explained!")
    logger.info(f"*** Experiment: {EXPERIMENT_ID} -> END OF EXPLAINABILITY PROCESS ***\n")
