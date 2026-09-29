import os, shutil
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
from tqdm import tqdm

from data.general_utils import get_instance_paths
from data.crop_retriever import CropRetriever

PHASES = ("train", "validation", "test")

class FTDatasetPreparator:
    def __init__(self, experiment_dir: str, dataset: str, classes: List[str]):
        self.experiment_dir = experiment_dir
        self.dataset = dataset
        self.classes = classes
        self._create_subdirectories()
    
    def _create_subdirectories(self):
        for phase in PHASES:
            for cls in self.classes:
                dir_path = os.path.join(self.experiment_dir, phase, cls)
                os.makedirs(dir_path, exist_ok=True)
    
    def remove_subdirectories(self):
        for phase in PHASES:
            dir_path = os.path.join(self.experiment_dir, phase)
            shutil.rmtree(dir_path, ignore_errors=True)
    
    def extract_crops(self, crop_size: int, train_replicas: int) -> Dict[str, Dict[str, int]]:
        crops_per_instance = {"train": {}, "validation": {}, "test": {}}
        crop_retriever = CropRetriever(crop_size)
        instance_paths = self._collect_instance_paths()

        # max_workers=None -> min(32, os.cpu_count() + 4) as per Python 3.8+
        with ThreadPoolExecutor() as executor:
            for phase in PHASES:
                futures = {
                    executor.submit(self._extract_crops_from_instance, instance_path, cls, phase, train_replicas, crop_retriever): instance_path
                    for cls, paths in instance_paths[phase].items()
                    for instance_path in paths
                }

                for future in tqdm(as_completed(futures), total=len(futures), desc=f"Extracting '{phase}' crops", unit="page", dynamic_ncols=True):
                    instance_path = futures[future]
                    crops_per_instance[phase][instance_path] = future.result()

                # Keep source order in metadata regardless of worker completion order.
                crops_per_instance[phase] = {
                    instance_path: crops_per_instance[phase][instance_path]
                    for instance_path in futures.values()
                }

        return crops_per_instance

    def _extract_crops_from_instance(self, instance_path: str, cls: str, phase: str, train_replicas: int, crop_retriever: CropRetriever) -> int:
        stem = os.path.splitext(os.path.basename(instance_path))[0]
        output_dir = os.path.join(self.experiment_dir, phase, cls)

        with Image.open(instance_path) as image:
            with image.convert("RGB") as rgb_image:
                crops = crop_retriever.get_crops(rgb_image)

        id_pad_width = len(str(len(crops)))
        replicas = train_replicas if phase == "train" else 1

        try:
            for replica in range(1, replicas + 1):
                prefix = f"{stem}_cp{replica}" if phase == "train" else stem
                for crop_n, crop in enumerate(crops, start=1):
                    crop_filename = f"{prefix}_crop{crop_n:0{id_pad_width}d}.png"
                    crop.save(os.path.join(output_dir, crop_filename))
        finally:
            for crop in crops:
                crop.close()

        return len(crops)

    def _collect_instance_paths(self) -> Dict[str, Dict[str, List[str]]]:
        instance_paths = {}
        for phase in PHASES: instance_paths[phase] = get_instance_paths(self.dataset, self.classes, phase)
        return instance_paths
