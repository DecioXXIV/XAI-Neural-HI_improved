import torch.nn as nn
from typing import List

_ACTIVATIONS = {
    "relu": nn.ReLU, "leakyrelu": nn.LeakyReLU, "gelu": nn.GELU,
    "celu": nn.CELU, "silu": nn.SiLU, "swish": nn.SiLU, "mish": nn.Mish
}

def _build_linear(input_dim: int, output_dim: int) -> nn.Linear:
    layer = nn.Linear(input_dim, output_dim)
    nn.init.xavier_normal_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer

def build_classification_head(input_dim: int, n_classes: int, layers: List[str]) -> nn.Sequential:
    modules, current_dim = [], input_dim

    for token in layers:
        parts = token.strip().split(":")
        if len(parts) > 2: raise ValueError(f"Invalid classification head token: '{token}'")
        layer_id = parts[0].strip()
        param = parts[1].strip() if len(parts) == 2 else None

        if layer_id == "fc":
            output_dim = int(param)
            layer = _build_linear(current_dim, output_dim)
            current_dim = output_dim

        elif layer_id == "act":
            if param not in _ACTIVATIONS: raise ValueError(f"Unknown activation in token '{token}'.")
            layer = _ACTIVATIONS[param]()

        elif layer_id == "dropout":
            try:
                probability = float(param)
            except (TypeError, ValueError):
                raise ValueError(f"Token '{token}' requires a dropout probability in the range (0, 1).") from None
            if not 0 <= probability <= 1: raise ValueError(f"Token '{token}' requires a dropout probability in the range (0, 1).")
            layer = nn.Dropout(probability)

        elif layer_id in ("bn", "ln"):
            if param is not None: raise ValueError(f"Token '{token}' does not accept a parameter.")
            if layer_id == "bn": layer = nn.BatchNorm1d(current_dim)
            elif layer_id == "ln": layer = nn.LayerNorm(current_dim)

        else: raise ValueError(f"Unknown classification head token: '{token}'")
        
        modules.append(layer)

    # Add final classification layer
    modules.append(_build_linear(current_dim, n_classes))
    return nn.Sequential(*modules)
