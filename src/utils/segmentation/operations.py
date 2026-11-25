import os
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from src.utils.constants import DATA_ROOT
from src.utils.models.model_utils import setup_device
from src.utils.segmentation.instance_binarizer import InstanceBinarizer
from src.utils.segmentation.line_detector import LineDetector

def retrieve_instances_for_segmentation_process(dataset: str) -> List[str]:
    dataset_root = os.path.abspath(os.path.join(DATA_ROOT, dataset))
    instance_paths = []
    
    classes = os.listdir(dataset_root)
    for cls in classes:
        cls_dir = os.path.join(dataset_root, cls)
        splits = os.listdir(cls_dir)
        for split in splits:
            instances = os.listdir(os.path.join(cls_dir, split))
            for inst in instances:
                instance_paths.append(os.path.join(cls_dir, split, inst))

    return instance_paths

def binarize_instances(instance_paths: List[str]) -> List[str]:
    binarizer = InstanceBinarizer()
    binarization_paths = [None] * len(instance_paths)
    
    with ThreadPoolExecutor() as executor:
        futures = {
            executor.submit(binarizer.binarize, path): index for index, path in enumerate(instance_paths)
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Binarizing Pages", unit="page", dynamic_ncols=True):
            binarization_paths[futures[future]] = future.result()

    return binarization_paths

def detect_lines(binarization_paths: List[str]):
    device = setup_device()
    line_detector = LineDetector(device)
    for binarization_path in tqdm(binarization_paths, desc="Detecting Lines", unit="page", dynamic_ncols=True):
        line_detector.detect(binarization_path)
