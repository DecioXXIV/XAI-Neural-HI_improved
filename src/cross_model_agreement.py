from cli.arg_parsers import get_cm_agreement_args
from src.utils.metadata.operations import get_xai_metadata
from src.utils.cross_model_agreement.operations import validate_xai_entries, execute_cross_model_agreement_assessment

if __name__ == "__main__":
    EXPERIMENT_ID1, EXPERIMENT_ID2, XAI_ALGORITHM, XAI_ENTRY1, XAI_ENTRY2, N_BOOTSTRAP, RANDOM_SEED = get_cm_agreement_args()
    XAI_METADATA1, XAI_METADATA2 = get_xai_metadata(EXPERIMENT_ID1), get_xai_metadata(EXPERIMENT_ID2)

    validate_xai_entries(EXPERIMENT_ID1, EXPERIMENT_ID2, XAI_METADATA1, XAI_METADATA2, XAI_ALGORITHM, XAI_ENTRY1, XAI_ENTRY2)

    execute_cross_model_agreement_assessment(EXPERIMENT_ID1, EXPERIMENT_ID2, XAI_ALGORITHM, XAI_ENTRY1, XAI_ENTRY2, N_BOOTSTRAP, RANDOM_SEED)
