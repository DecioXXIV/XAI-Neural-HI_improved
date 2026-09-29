from __future__ import annotations

import hashlib, json, torch
from collections import Counter
from typing import TYPE_CHECKING, Iterator, Tuple
from torch.utils.data import Sampler

if TYPE_CHECKING: from data.crop_dataset import CropDataset

CropRequest = Tuple[int, int] | Tuple[int, int, int]

def _derive_seed(*parts: int | str) -> int:
    """Hash a structured key directly into an unsigned 32-bit seed."""
    key = json.dumps(parts, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "big")

class EpochAwareSampler(Sampler[CropRequest]):
    """Shuffle every crop once per epoch and send the epoch with each request."""

    def __init__(self, dataset: CropDataset, random_seed: int, epoch: int = 1):
        self.dataset = dataset
        self.random_seed = random_seed
        self.set_epoch(epoch)

    def set_epoch(self, epoch: int): self.epoch = epoch

    def __iter__(self) -> Iterator[CropRequest]:
        # Snapshot the epoch so prefetched requests never read mutable epoch state.
        epoch = self.epoch
        generator = torch.Generator().manual_seed(_derive_seed(self.random_seed, "shuffle", epoch))
        indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        return iter((index, epoch) for index in indices)

    def __len__(self) -> int: return len(self.dataset)

class WeightedEpochAwareSampler(EpochAwareSampler):
    """Sample classes with equal probability and replacement, keeping epoch length."""

    def __init__(self, dataset: CropDataset, random_seed: int, epoch: int = 1):
        super().__init__(dataset, random_seed, epoch)
        class_counts = Counter(dataset.targets)
        self.weights = torch.tensor(
            [1 / class_counts[label] for label in dataset.targets], dtype=torch.float64, device="cpu"
        )

    def __iter__(self) -> Iterator[Tuple[int, int, int]]:
        epoch = self.epoch
        generator = torch.Generator(device="cpu").manual_seed(_derive_seed(self.random_seed, "sampling", epoch))
        indices = torch.multinomial(self.weights, len(self.dataset), replacement=True, generator=generator).tolist()
        occurrences = Counter()
        requests = []
        # Assign occurrences before worker dispatch; never depend on worker timing.
        for index in indices:
            requests.append((index, epoch, occurrences[index]))
            occurrences[index] += 1
        return iter(requests)
