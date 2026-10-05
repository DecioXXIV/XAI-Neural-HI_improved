import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import ABC, abstractmethod
from typing import List, Callable
from PIL import Image
from torchvision.transforms import v2

from src.utils.models.model_blocks import build_classification_head

class BaseClassifier(nn.Module, ABC):
    FEATURE_DIM: int

    def __init__(self, num_classes: int, ft_mode: str, layers: List[str], pretrained: bool = True):
        super().__init__()
        self.ft_mode = ft_mode
        self.feature_encoder = self._build_encoder(pretrained)
        self.classification_head = build_classification_head(self.FEATURE_DIM, num_classes, layers)
        if self.ft_mode == "frozen": self.feature_encoder.requires_grad_(False)
        self.train(self.training)

    @abstractmethod
    def _build_encoder(self, pretrained: bool) -> nn.Module: ...

    @abstractmethod
    def get_input_size(self) -> int: ...

    @abstractmethod
    def get_model_name(self) -> str: ...

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen features must also keep their buffers and stochastic behavior fixed.
        if self.ft_mode == "frozen": self.feature_encoder.eval()
        return self

    def extract_visual_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the features consumed by the classification head."""
        features = self.feature_encoder(x)
        if features.ndim > 2: features = torch.flatten(features, start_dim=1)
        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classification_head(self.extract_visual_features(x))

    @staticmethod
    def build_inference_transforms(mean: List[float], std: List[float], input_size: int) -> v2.Compose:
        return v2.Compose([
            v2.ToImage(),
            v2.Resize((input_size, input_size), interpolation=v2.InterpolationMode.BILINEAR, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std)
        ])

    def prepare_inference_batch(self, inputs: List[Image.Image | np.ndarray], transforms: v2.Compose) -> torch.Tensor:
        """Prepare a batch on the CPU using the supplied inference transforms."""
        images = []
        for image in inputs:
            if isinstance(image, np.ndarray): image = Image.fromarray(image)
            with image.convert("RGB") as rgb_image:
                images.append(transforms(rgb_image))
        return torch.stack(images, dim=0)

    def predict_prepared_batch(self, batch: torch.Tensor, device: str | torch.device, apply_softmax: bool = True,
                               forward_fn: Callable[[torch.Tensor], torch.Tensor] | None = None) -> np.ndarray:
        """Move a prepared batch to the device and run inference."""
        batch = batch.to(device)
        was_training = self.training
        try:
            self.eval()
            with torch.inference_mode():
                prediction_fn = forward_fn if forward_fn is not None else self
                logits = prediction_fn(batch)
                output = F.softmax(logits, dim=1) if apply_softmax else logits
                return output.detach().cpu().numpy()
        finally:
            self.train(was_training)

    def batch_predict_function(self, inputs: List[Image.Image | np.ndarray], mean: List[float], std: List[float], device: str | torch.device,
                               apply_softmax: bool = True, forward_fn: Callable[[torch.Tensor], torch.Tensor] | None = None) -> np.ndarray:
        """Prepare and predict a non-empty batch of PIL images or RGB uint8 arrays."""
        transforms = self.build_inference_transforms(mean, std, self.get_input_size())
        batch = self.prepare_inference_batch(inputs, transforms)
        return self.predict_prepared_batch(batch, device, apply_softmax, forward_fn)

class SwinBase(BaseClassifier):
    FEATURE_DIM: int = 768

    def get_input_size(self) -> int: return 224
