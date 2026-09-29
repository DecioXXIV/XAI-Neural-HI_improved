import os, json
from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from tqdm import tqdm

class TrainRGBMeanStdComputer:
    def __init__(self, experiment_ft_dir: str, classes: List[str]):
        self.experiment_ft_dir = experiment_ft_dir
        self.classes = classes
        
    def __call__(self) -> Tuple[List[float], List[float]]:
        filepath = os.path.join(self.experiment_ft_dir, "rgb_train_stats.json")
        try:
            with open(filepath, 'r', encoding="utf-8") as f: data = json.load(f)
            mean_, std_ = data.get("mean"), data.get("std")
        except FileNotFoundError:
            mean_, std_ = self._compute_train_rgb_mean_std()
        
        return mean_, std_
    
    def _compute_train_rgb_mean_std(self) -> Tuple[List[float], List[float]]:
        instance_paths = []
        for cls in self.classes:
            cls_dir = os.path.join(self.experiment_ft_dir, "train", cls)
            instance_paths.extend([os.path.join(cls_dir, filename) for filename in os.listdir(cls_dir) if filename.endswith(".png")])
        instance_paths.sort()

        total_pixels = 0
        channel_sum = np.zeros(3, dtype=np.float64)
        channel_squared_sum = np.zeros(3, dtype=np.float64)

        with ThreadPoolExecutor() as executor:
            results = executor.map(self._process_instance, instance_paths)
            for pixel_count, sum_, squared_sum in tqdm(results, total=len(instance_paths), desc="Computing train RGB mean and std", unit="crop", dynamic_ncols=True):
                total_pixels += pixel_count
                channel_sum += sum_
                channel_squared_sum += squared_sum

        mean = channel_sum / total_pixels
        variance = channel_squared_sum / total_pixels - np.square(mean)
        std = np.sqrt(np.maximum(variance, 0.0))
        mean_, std_ = mean.tolist(), std.tolist()

        filepath = os.path.join(self.experiment_ft_dir, "rgb_train_stats.json")
        with open(filepath, 'w', encoding="utf-8") as f:
            json.dump({"mean": mean_, "std": std_}, f, indent=4)

        return mean_, std_

    def _process_instance(self, instance_path: str) -> Tuple[int, np.ndarray, np.ndarray]:
        with Image.open(instance_path) as image:
            with image.convert("RGB") as rgb_image:
                pixels = np.asarray(rgb_image, dtype=np.float64) / 255.0

        pixel_count = pixels.shape[0] * pixels.shape[1]
        channel_sum = pixels.sum(axis=(0, 1))
        channel_squared_sum = np.square(pixels).sum(axis=(0, 1))

        return pixel_count, channel_sum, channel_squared_sum
