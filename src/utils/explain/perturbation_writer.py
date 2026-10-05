import os, json, tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

class PerturbationWriter:
    """Write optional sample metadata and save PNG images asynchronously."""

    MAX_PENDING_IMAGES = 8

    def __init__(self, crop_xai_dir: str, save_samples: bool = False, save_samples_info: bool = False):
        self.metadata_path = os.path.join(crop_xai_dir, "samples_info.json")
        self.samples_dir = os.path.join(crop_xai_dir, "samples")
        self.save_samples = save_samples
        self.save_samples_info = save_samples_info
        self.stream = None
        self.executor = None
        self.pending_images = deque()

    def __enter__(self):
        if self.save_samples: os.makedirs(self.samples_dir, exist_ok=True)
        if self.save_samples_info:
            directory = os.path.dirname(self.metadata_path)
            os.makedirs(directory, exist_ok=True)
            self.stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False)
            self.stream.write("{\n")
        if self.save_samples: self.executor = ThreadPoolExecutor(max_workers=1)
        return self

    def __call__(self, index: int, sample: np.ndarray, masked_indices: np.ndarray, masked_ids: np.ndarray) -> None:
        """Record a perturbation; its array must remain unchanged while PNG work is pending."""
        if self.save_samples_info:
            if index: self.stream.write(",\n")
            self.stream.write(f'    "sample_{index}": ')
            metadata = {"masked_sp_idxs": masked_indices.tolist(), "masked_segment_ids": masked_ids.tolist(),
                        "n_masked_sps": int(len(masked_indices))}
            text = json.dumps(metadata, indent=4).replace("\n", "\n    ")
            self.stream.write(text)
        if self.save_samples:
            # Bound retained images and propagate failures before queuing more work.
            if len(self.pending_images) == self.MAX_PENDING_IMAGES:
                self.pending_images[0].result()
                self.pending_images.popleft()
            self.pending_images.append(self.executor.submit(self._save_image, index, sample))

    def _save_image(self, index: int, sample: np.ndarray) -> None:
        with Image.fromarray(sample) as image:
            image.save(os.path.join(self.samples_dir, f"sample_{index}.png"))

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=exc_type is not None)
                if exc_type is None:
                    for future in self.pending_images: future.result()
            if self.stream is not None:
                if exc_type is None: self.stream.write("\n}\n")
                self.stream.close()
                if exc_type is None: os.replace(self.stream.name, self.metadata_path)
        finally:
            if self.stream is not None:
                if not self.stream.closed: self.stream.close()
                if os.path.exists(self.stream.name): os.remove(self.stream.name)
            self.pending_images.clear()
