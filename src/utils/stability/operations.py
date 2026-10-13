from typing import List, Dict, Any

from src.utils.logger import Logger
from src.utils.stability.stability_evaluator import StabilityEvaluator

logger = Logger(__name__)

def get_xai_entries_from_root_entry(root_entry: str, xai_algorithm: str, xai_metadata: Dict[str, Any]) -> List[str]:
    subdict = xai_metadata.get(xai_algorithm, {})
    
    if subdict is not None:
        all_xai_entries = list(subdict.keys())
        return [e for e in all_xai_entries if e.startswith(root_entry) and "END_TIMESTAMP" in subdict[e].keys()]
    else: return []

def validate_xai_entries(xai_entries: List[str], root_entry: str) -> List[str]:
    unique_entries = list(dict.fromkeys(xai_entries))
    
    if len(unique_entries) != len(xai_entries): logger.warning("Duplicate XAI entries have been removed.")
    
    if len(unique_entries) < 2:
        message = f"root entry '{root_entry}' has not enough sub-entries (only: '{len(xai_entries)}') for the Stability assessment."
        logger.error(message)
        raise ValueError("Reset the Stability assessment.")
    
    return unique_entries

def execute_stability_assessment(experiment_id: str, xai_algorithm: str, xai_root_entry: str, xai_entries: List[str]) -> Dict[str, Any]:
    return StabilityEvaluator(experiment_id, xai_algorithm, xai_root_entry, xai_entries)()
