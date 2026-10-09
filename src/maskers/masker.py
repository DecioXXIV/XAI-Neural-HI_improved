import os
from typing import List
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from src.utils.constants import EXPERIMENTS_ROOT
from src.utils.logger import Logger

logger = Logger(__name__)

class Masker(ABC):
    def __init__(self, experiment_id: str, xai_algorithm: str, xai_entry: str, faith_entry: str, mask_rates: List[float], patches_color: str, random_seed: int):
        self.experiment_id = experiment_id
        self.xai_algorithm = xai_algorithm
        self.xai_entry = xai_entry
        self.faith_entry = faith_entry
        self.mask_rates = mask_rates
        self.patches_color = patches_color
        self.random_seed = random_seed
        
        self.masking_root = os.path.join(EXPERIMENTS_ROOT, self.experiment_id, "masked_images", self.xai_algorithm, self.xai_entry)
        os.makedirs(self.masking_root, exist_ok=True)
    
    @abstractmethod
    def mask_instance(self, instance_path: str): pass
    
    def __call__(self, instance_paths: List[str]):
        logger.info(f"*** BEGINNING OF MASKING PROCESS -> Experiment: {self.experiment_id} | XAI Algorithm: {self.xai_algorithm} | XAI Entry: {self.xai_entry} ***")
        logger.info(f"Rule = {self.mask_rule} | Ceil = {self.mask_rates[-1]} | Step = {self.mask_rates[0]} | Patches color = {self.patches_color}")
    
        with ThreadPoolExecutor() as executor:
            futures = {executor.submit(self.mask_instance, path) for path in instance_paths}
            for future in tqdm(as_completed(futures), total=len(futures), desc="Masking instances", position=0, leave=True, dynamic_ncols=True):
                future.result()
            
        logger.info(f"*** END OF MASKING PROCESS ***")