import random, torch
import numpy as np
from abc import ABC, abstractmethod
from collections import Counter
from typing import List, Tuple
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from data.crop_dataset import CropDataset
from data.samplers import EpochAwareSampler, WeightedEpochAwareSampler, _derive_seed
from data.train_transform_presets import TRAIN_TRANSFORM_PRESETS

def _seed_worker(worker_id: int):
    seed = _derive_seed(torch.initial_seed(), "worker")
    random.seed(seed)
    np.random.seed(seed)

class BaseDataLoader(ABC):
    """Build and reuse a PyTorch loader for one phase directory.

    directory is <experiment_ft_dir>/<train|validation|test>.
    Set num_workers > 0 to enable parallel loading. With zero workers, prefetch,
    persistent workers and the multiprocessing context are disabled.
    """

    def __init__(self, directory: str, classes: List[str], batch_size: int, model_input_size: int,
                 mean_: List[float], std_: List[float], device: str | torch.device, *,
                 random_seed: int = 0, num_workers: int = 0, prefetch_factor: int | None = 2,
                 persistent_workers: bool = True, multiprocessing_context: str | None = None):
        if num_workers < 0:
            raise ValueError("'num_workers' cannot be negative.")
        if num_workers > 0 and prefetch_factor is not None and prefetch_factor < 1:
            raise ValueError("'prefetch_factor' must be positive when workers are enabled.")

        self.directory = directory
        self.classes = sorted(classes)
        self.batch_size = batch_size
        self.model_input_size = model_input_size
        self.mean = mean_
        self.std = std_
        self.device = torch.device(device)
        self.random_seed = random_seed
        self.num_workers = num_workers
        self.pin_memory = self.device.type == "cuda"
        self.prefetch_factor = prefetch_factor if num_workers > 0 else None
        self.persistent_workers = persistent_workers and num_workers > 0
        self.multiprocessing_context = None
        if num_workers > 0:
            self.multiprocessing_context = multiprocessing_context
            if self.multiprocessing_context is None and self.device.type == "cuda":
                self.multiprocessing_context = "spawn"
        self.drop_last = False
        self._dataset: CropDataset | None = None
        self._sampler: EpochAwareSampler | None = None
        self._loader: DataLoader | None = None

    def __call__(self) -> Tuple[CropDataset, DataLoader]: return self.load_data()

    def generate_dataset(self) -> CropDataset: return CropDataset(self.directory, self.classes, self.compose_transform())

    def _build_sampler(self, dataset: CropDataset) -> EpochAwareSampler | None: return None

    def load_data(self) -> Tuple[CropDataset, DataLoader]:
        if self._loader is None:
            self._dataset = self.generate_dataset()
            if self.drop_last and len(self._dataset) < self.batch_size:
                raise ValueError("'drop_last=True' would discard the entire training dataset.")
            self._sampler = self._build_sampler(self._dataset)
            generator = torch.Generator().manual_seed(_derive_seed(self.random_seed, "workers"))
            self._loader = DataLoader(
                self._dataset, batch_size=self.batch_size, sampler=self._sampler,
                num_workers=self.num_workers, pin_memory=self.pin_memory,
                drop_last=self.drop_last, generator=generator, worker_init_fn=_seed_worker,
                prefetch_factor=self.prefetch_factor, persistent_workers=self.persistent_workers,
                multiprocessing_context=self.multiprocessing_context
            )
        return self._dataset, self._loader

    @abstractmethod
    def compose_transform(self) -> v2.Compose: ...

class TestDataLoader(BaseDataLoader):
    """Deterministic preprocessing for validation and test; keep every crop."""

    def compose_transform(self) -> v2.Compose:
        return v2.Compose([
            v2.ToImage(),
            v2.Resize((self.model_input_size, self.model_input_size), interpolation=v2.InterpolationMode.BILINEAR, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=self.mean, std=self.std)
        ])

class TrainDataLoader(BaseDataLoader):
    """Deterministic sampling and augmentation, independent of workers and batch size.

    Equal class counts select a shuffle without replacement; otherwise classes
    are sampled with equal probability and replacement.

    With BatchNorm1d in the classification head, use batch_size >= 2 and handle
    single-sample final batches explicitly (for example with drop_last=True).
    """

    def __init__(self, directory: str, classes: List[str], batch_size: int, model_input_size: int,
                 mean_: List[float], std_: List[float], device: str | torch.device,
                 random_seed: int, train_transforms: str, epoch: int = 1, *,
                 num_workers: int = 0, prefetch_factor: int | None = 2,
                 persistent_workers: bool = True, multiprocessing_context: str | None = None,
                 drop_last: bool = False):
        super().__init__(
            directory, classes, batch_size, model_input_size, mean_, std_, device,
            random_seed=random_seed, num_workers=num_workers, prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers, multiprocessing_context=multiprocessing_context
        )
        if train_transforms not in TRAIN_TRANSFORM_PRESETS:
            raise ValueError(f"Unknown training transforms '{train_transforms}'.")
        self.train_transforms = train_transforms
        self.epoch = epoch
        self.drop_last = drop_last

    def generate_dataset(self) -> CropDataset: return CropDataset(self.directory, self.classes, self.compose_transform(), self.random_seed)

    def _build_sampler(self, dataset: CropDataset) -> EpochAwareSampler:
        class_counts = Counter(dataset.targets)
        sampler_class = EpochAwareSampler if len(set(class_counts.values())) == 1 else WeightedEpochAwareSampler
        return sampler_class(dataset, self.random_seed, self.epoch)

    def compose_transform(self) -> v2.Compose:
        config = TRAIN_TRANSFORM_PRESETS[self.train_transforms]
        fill = tuple(int(m * 255) for m in self.mean)
        # return v2.Compose([
        #     v2.ToImage(),
        #     v2.Resize((self.model_input_size, self.model_input_size), interpolation=v2.InterpolationMode.BILINEAR, antialias=True),
        #     v2.RandomApply(
        #         [v2.RandomAffine(**config["randaffine"], interpolation=v2.InterpolationMode.BILINEAR, fill=fill)], p=config["randaffine_p"]
        #     ),
        #     v2.RandomApply(
        #         [v2.ColorJitter(**config["cjitter"])], p=config["cjitter_p"]
        #     ),
        #     v2.RandomGrayscale(p=config["gray_p"]),
        #     v2.RandomApply(
        #         [v2.GaussianBlur(**config["gaussian_blur"])], p=config["blur_p"]
        #     ),
        #     v2.ToDtype(torch.float32, scale=True),
        #     v2.RandomErasing(**config["rand_eras"], value=self.mean),
        #     # Noise acts on pixels in [0, 1], before normalization.
        #     v2.RandomApply(
        #         [v2.GaussianNoise(**config["gaussian_noise"], clip=True)], p=config["gn_p"]
        #     ),
        #     v2.Normalize(mean=self.mean, std=self.std)
        # ])
        
        return v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.uint8, scale=True),
            v2.RandomApply(
                [v2.RandomAffine(**config["randaffine"], interpolation=v2.InterpolationMode.BILINEAR, fill=fill)], p=config["randaffine_p"]
            ),
            v2.RandomChoice(
                [v2.RandomResizedCrop(
                    size=(self.model_input_size, self.model_input_size),
                    scale=config["randresizedcrop"]["scale"],
                    ratio=config["randresizedcrop"]["ratio"],
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=True),
                v2.Resize(
                    size=(self.model_input_size, self.model_input_size),
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=True),
                ],
                p=[config["randresizedcrop_p"], 1.0 - config["randresizedcrop_p"]]
            ),
            v2.RandomApply(
                [v2.ColorJitter(**config["cjitter"])], p=config["cjitter_p"]
            ),
            v2.RandomGrayscale(p=config["gray_p"]),
            v2.RandomApply(
                [v2.GaussianBlur(**config["gaussian_blur"])], p=config["blur_p"]
            ),
            v2.ToDtype(torch.float32, scale=True),
            v2.RandomErasing(**config["rand_eras"], value=self.mean),
            v2.RandomApply(
                [v2.GaussianNoise(**config["gaussian_noise"], clip=True)], p=config["gn_p"]
            ),
            v2.Normalize(mean=self.mean, std=self.std)
        ])

    def update_epoch(self, epoch: int):
        self.epoch = epoch
        if self._sampler is not None: self._sampler.set_epoch(self.epoch)
