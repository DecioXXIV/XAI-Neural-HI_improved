from cli.arg_parsers import get_stability_args
from src.utils.metadata.operations import get_xai_metadata
from src.utils.stability.operations import get_xai_entries_from_root_entry, validate_xai_entries, execute_stability_assessment

if __name__ == "__main__":
    EXPERIMENT_ID, XAI_ALGORITHM, XAI_ROOT_ENTRY = get_stability_args()
    
    XAI_METADATA = get_xai_metadata(EXPERIMENT_ID)
    xai_entries = get_xai_entries_from_root_entry(XAI_ROOT_ENTRY, XAI_ALGORITHM, XAI_METADATA)
    xai_entries = validate_xai_entries(xai_entries, XAI_ROOT_ENTRY)
    
    execute_stability_assessment(EXPERIMENT_ID, XAI_ALGORITHM, XAI_ROOT_ENTRY, xai_entries)