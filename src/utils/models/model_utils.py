import os, tempfile, gc, torch
from datetime import datetime
from typing import List, Dict, Any, Tuple

from data.dataloaders import TrainDataLoader, TestDataLoader

from src.utils.constants import METADATA_ROOT
from src.utils.logger import Logger
from src.utils.metadata.metadata_handler import MetadataHandler
from src.utils.metadata.operations import FINE_TUNING_METADATA_FILENAME
from src.utils.models.model_trainer import ModelTrainer
from src.utils.models.model_tester import ModelTester
from src.utils.fine_tuning.recap_writers import TrainingRecapWriter
from src.utils.fine_tuning.testing_recap_writer import TestingRecapWriter

logger = Logger(__name__)

def setup_device() -> str:
    if not torch.cuda.is_available():
        logger.warning("CUDA runtime not available. Using CPU.")
        return "cpu"

    try:
        torch.cuda.init()
        probe = torch.empty(1, device="cuda")
        del probe
        
        n_devices = torch.cuda.device_count()
        logger.info(f"Device(s): {[torch.cuda.get_device_name(i) for i in range(n_devices)]}")
        return "cuda"
    
    except RuntimeError as e:
        logger.warning(f"CUDA was reported available but failed to initialize: {e}. Using CPU.")
        return "cpu"

def cleanup_memory(device: str | torch.device) -> None:
    """Collect released objects and return unused CUDA allocations to the runtime."""
    gc.collect()
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

def load_trained_model(model_name: str, classes: List[str], ft_mode: str, ch_layers: str, checkpoint_path: str, device: str) -> torch.nn.Module:
    model, _ = _load_model_from_checkpoint(model_name, classes, ft_mode, ch_layers, checkpoint_path, device)
    model.eval()
    return model

def load_last_checkpoint(model_name: str, classes: List[str], ft_mode: str, ch_layers: str, checkpoint_path: str, device: str) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    model, checkpoint = _load_model_from_checkpoint(model_name, classes, ft_mode, ch_layers, checkpoint_path, device)
    model.train()
    return model, checkpoint

def load_model_to_train(model_name: str, classes: List[str], ft_mode: str, ch_layers: str, device: str) -> torch.nn.Module:
    model = _instantiate_model(model_name, classes, ft_mode, ch_layers, pretrained=True)
    model = model.to(device)
    model.train()
    logger.info(f"Pretrained '{model_name}' successfully loaded for fine-tuning.")
    return model

def _load_model_from_checkpoint(model_name: str, classes: List[str], ft_mode: str, ch_layers: str, checkpoint_path: str, device: str) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    # Read all saved states on CPU before moving only the model to its device.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state_dict"), dict):
        raise ValueError(f"Checkpoint '{checkpoint_path}' must contain a 'model_state_dict' dictionary.")

    model = _instantiate_model(model_name, classes, ft_mode, ch_layers, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device)
    logger.info(f"Model '{model_name}' successfully loaded from '{checkpoint_path}'.")
    return model, checkpoint

def _instantiate_model(model_name: str, classes: List[str], ft_mode: str, ch_layers: str, pretrained: bool) -> torch.nn.Module:
    """Model constructors build on CPU and load pretrained weights only when requested."""
    ch_layers = ch_layers.strip() if ch_layers is not None else ""
    layers = [] if ch_layers.lower() in ("", "none") else [layer.strip() for layer in ch_layers.split(",")]

    # Local imports keep device setup usable before the model classes are added.
    if model_name == "ResNet18":
        from src.models.resnet18 import ResNet18
        return ResNet18(num_classes=len(classes), ft_mode=ft_mode, layers=layers, pretrained=pretrained)
    elif model_name == "SwinTiny":
        from src.models.swintiny import SwinTiny
        return SwinTiny(num_classes=len(classes), ft_mode=ft_mode, layers=layers, pretrained=pretrained)
    elif model_name == "SwinSmall":
        from src.models.swinsmall import SwinSmall
        return SwinSmall(num_classes=len(classes), ft_mode=ft_mode, layers=layers, pretrained=pretrained)
    raise ValueError(f"Unknown model name: '{model_name}'")

def train_model(experiment_id: str, experiment_ft_dir: str, model: torch.nn.Module, resume_cp: Dict[str, Any] | None, train_dl: TrainDataLoader, val_dl: TestDataLoader, ft_metadata: Dict[str, Any], device: str):
    ModelTrainer(experiment_id, experiment_ft_dir, model, resume_cp, train_dl, val_dl, ft_metadata, device)()
    TrainingRecapWriter(experiment_ft_dir)()

def test_model(experiment_id: str, experiment_ft_dir: str, model: torch.nn.Module, test_dl: TestDataLoader,
               exp_metadata: Dict[str, Any], ft_metadata: Dict[str, Any], device: str):
    model_tester = ModelTester(model, test_dl, exp_metadata, ft_metadata, device)
    results = model_tester()

    testing_recap_writer = TestingRecapWriter(experiment_ft_dir)
    metrics = testing_recap_writer(results)

    metadata_path = os.path.join(METADATA_ROOT, experiment_id, FINE_TUNING_METADATA_FILENAME)
    updated_metadata = {**ft_metadata, "TIMESTAMPS": {**ft_metadata.get("TIMESTAMPS", {}),
                          "MODEL_TESTING": datetime.now().isoformat()}}
    directory = os.path.dirname(os.path.abspath(metadata_path))
    os.makedirs(directory, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
            temporary_path = stream.name
        MetadataHandler(temporary_path).save_metadata(updated_metadata)
        os.replace(temporary_path, metadata_path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path): os.remove(temporary_path)
    ft_metadata["TIMESTAMPS"] = updated_metadata["TIMESTAMPS"]
    return metrics
