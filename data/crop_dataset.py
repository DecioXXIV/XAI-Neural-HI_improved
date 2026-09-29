import os, random, torch
import numpy as np
from contextlib import contextmanager
from typing import List, Tuple
from torchvision.transforms import v2
from torchvision.datasets import ImageFolder

from data.samplers import CropRequest, _derive_seed

@contextmanager
def _augmentation_seed(seed: int):
    """Seed CPU augmentation with a 32-bit seed, preserving the caller's RNG states."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        # Workers process CPU images; never initialize or seed CUDA here.
        with torch.random.fork_rng(devices=[]):
            random.seed(seed)
            np.random.seed(seed)
            torch.default_generator.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)

class CropDataset(ImageFolder):
    """Read <class>/<crop>.png using the requested classes and a fixed mapping.

    Training requests contain (index, epoch) or (index, epoch, occurrence).
    Integer requests use epoch 1; repeated draws carry their occurrence number.
    sample_ids and page_ids follow the filenames produced by FTDatasetPreparator;
    page IDs include the class to distinguish identical names in different classes.
    """

    def __init__(self, directory: str, classes: List[str], transform: v2.Compose, random_seed: int | None = None):
        self._selected_classes = sorted(classes)
        self.random_seed = random_seed
        super().__init__(root=directory, transform=transform)
        self.sample_ids = [os.path.relpath(path, self.root).replace(os.sep, "/") for path, _ in self.samples]
        self.page_ids = [self._get_page_id(path, label) for path, label in self.samples]

    def find_classes(self, directory: str) -> Tuple[List[str], dict]:
        for cls in self._selected_classes:
            class_dir = os.path.join(directory, cls)
            if not os.path.isdir(class_dir):
                raise FileNotFoundError(f"Missing class directory '{class_dir}'.")
        return self._selected_classes, {cls: idx for idx, cls in enumerate(self._selected_classes)}

    def _get_page_id(self, path: str, label: int) -> str:
        stem = os.path.splitext(os.path.basename(path))[0]
        page_stem, separator, crop_number = stem.rpartition("_crop")
        if separator and crop_number.isdigit():
            stem = page_stem
            if self.random_seed is not None:
                page_stem, separator, replica = stem.rpartition("_cp")
                if separator and replica.isdigit(): stem = page_stem
        return f"{self.classes[label]}/{stem}"

    def __getitem__(self, index: int | CropRequest) -> Tuple[torch.Tensor, int]:
        occurrence = 0
        if isinstance(index, tuple):
            if len(index) == 3: index, epoch, occurrence = index
            else: index, epoch = index
        else: epoch = 1
        if self.random_seed is None: return super().__getitem__(index)

        seed_parts = (self.random_seed, "augmentation", epoch, self.sample_ids[index])
        # Preserve existing seeds for the first visit; vary only repeated draws.
        if occurrence > 0: seed_parts += (occurrence,)
        seed = _derive_seed(*seed_parts)
        with _augmentation_seed(seed):
            return super().__getitem__(index)
