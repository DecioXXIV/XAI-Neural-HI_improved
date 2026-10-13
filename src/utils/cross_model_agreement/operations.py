from typing import Dict, Any

from src.utils.logger import Logger
from src.utils.cross_model_agreement.cross_model_agreement_evaluator import CrossModelAgreementEvaluator

logger = Logger(__name__)

def validate_xai_entries(experiment_id1: str, experiment_id2: str, xai_metadata1: Dict[str, Any], xai_metadata2: Dict[str, Any], xai_algorithm: str, xai_entry1: str, xai_entry2: str):
    error_trigger, error_messages = False, []
    
    if xai_algorithm not in xai_metadata1 or xai_algorithm not in xai_metadata2:
        error_trigger = True
        if xai_algorithm not in xai_metadata1: error_messages.append(f"'{xai_algorithm}' has not been exploited to explain '{experiment_id1}.")
        if xai_algorithm not in xai_metadata2: error_messages.append(f"'{xai_algorithm}' has not been exploited to explain '{experiment_id2}.")
        
    if xai_entry1 not in xai_metadata1.get(xai_algorithm):
        error_trigger = True
        error_messages.append(f"'{xai_entry1}' configuration has not been used to generate explanations for '{experiment_id1}' with '{xai_algorithm}'.")
    
    if xai_entry2 not in xai_metadata2.get(xai_algorithm):
        error_trigger = True
        error_messages.append(f"'{xai_entry2}' configuration has not been used to generate explanations for '{experiment_id2}' with '{xai_algorithm}'.")
    
    if "END_TIMESTAMP" not in xai_metadata1[xai_algorithm].get(xai_entry1):
        error_trigger = True
        error_messages.append(f"Explanation generation for '{experiment_id1}' exploiting '{xai_algorithm}' under '{xai_entry1}' configuration has not been completed.")
    
    if "END_TIMESTAMP" not in xai_metadata2[xai_algorithm].get(xai_entry2):
        error_trigger = True
        error_messages.append(f"Explanation generation for '{experiment_id1}' exploiting '{xai_algorithm}' under '{xai_entry1}' configuration has not been completed.")
    
    if error_trigger:
        for message in error_messages:
            logger.error(message)
        raise ValueError("Reset the Cross-Model Agreement hyperparameters.")

def execute_cross_model_agreement_assessment(experiment_id1: str, experiment_id2: str, xai_algorithm: str, xai_entry1: str, xai_entry2: str, n_bootstrap: int, random_seed: int):
    CrossModelAgreementEvaluator(experiment_id1, experiment_id2, xai_algorithm, xai_entry1, xai_entry2, n_bootstrap, random_seed)()
