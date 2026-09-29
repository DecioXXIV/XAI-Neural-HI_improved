import os
from typing import List

from src.utils.constants import DATA_ROOT

def get_instance_paths(dataset: str, classes: List[str], subset: str) -> List[str]:
    instance_paths = {}
    
    for cls in classes:
        class_source_dir = os.path.join(DATA_ROOT, dataset, cls, subset)
        class_instances = sorted(os.listdir(class_source_dir))
        instance_paths[cls] = [os.path.join(class_source_dir, file) for file in class_instances]
    
    return instance_paths
  