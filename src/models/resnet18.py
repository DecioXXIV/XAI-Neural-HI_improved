import os, torch
import torch.nn as nn
import torchvision.models as models

from src.utils.constants import MODELS_ROOT
from src.models.base_classifiers import BaseClassifier

PRETRAINED_CHECKPOINT_FILENAME = "Test_3_TL_val_best_model.pth"

class ResNet18FeatureEncoder(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.enc = nn.Sequential(*list(backbone.children())[:-1])
        expansion_layer = nn.Linear(512, 1024)
        nn.init.xavier_normal_(expansion_layer.weight)
        nn.init.zeros_(expansion_layer.bias)
        self.fc_layers = nn.Sequential()
        # Preserve the parameter names used by the original encoder checkpoint.
        self.fc_layers.add_module("fc0", nn.Sequential(expansion_layer))

        if pretrained:
            checkpoint_path = os.path.join(MODELS_ROOT, "cp", PRETRAINED_CHECKPOINT_FILENAME)
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state_dict"), dict):
                raise ValueError(f"Checkpoint '{checkpoint_path}' must contain a 'model_state_dict' dictionary.")
            state_dict = checkpoint["model_state_dict"].copy()
            state_dict.pop("alpha", None)
            self.load_state_dict(state_dict, strict=True)

    def extract_backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.enc(x), start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_layers(self.extract_backbone_features(x))

class ResNet18(BaseClassifier):
    FEATURE_DIM: int = 1024

    def _build_encoder(self, pretrained: bool) -> nn.Module:
        return ResNet18FeatureEncoder(pretrained=pretrained)

    def get_input_size(self) -> int: return 380

    def get_model_name(self) -> str: return "ResNet18"

    def extract_backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_encoder.extract_backbone_features(x)
