import os, json, random, torch
import numpy as np
from typing import Dict, Any, List

from data.dataloaders import BaseDataLoader, TrainDataLoader, TestDataLoader

from src.utils.constants import EXPERIMENTS_ROOT
from src.utils.logger import Logger
from src.utils.fine_tuning.ft_dataset_preparator import FTDatasetPreparator
from src.utils.fine_tuning.train_rgb_mean_std_computer import TrainRGBMeanStdComputer
from src.utils.models.model_utils import load_trained_model, load_last_checkpoint, load_model_to_train

logger = Logger(__name__)

def create_experiment_ft_dir(experiment_id: str) -> str:
    experiment_ft_dir = os.path.join(EXPERIMENTS_ROOT, experiment_id, "fine_tuning")
    os.makedirs(experiment_ft_dir, exist_ok=True)
    
    return experiment_ft_dir

def create_dataset(experiment_ft_dir: str, experiment_metadata: Dict[str, Any], ft_metadata: Dict[str, Any]):    
    dataset, classes = experiment_metadata.get("DATASET"), experiment_metadata.get("CLASSES")
    crop_size, train_replicas = ft_metadata["HYPERPARAMETERS"].get("crop_size"), ft_metadata["HYPERPARAMETERS"].get("train_replicas")
    
    ds_preparator = FTDatasetPreparator(experiment_ft_dir, dataset, classes)
    n_crops_per_instance = ds_preparator.extract_crops(crop_size, train_replicas)
    n_crops_per_instance_path = os.path.join(experiment_ft_dir, "n_crops_per_instance.json")
    with open(n_crops_per_instance_path, 'w', encoding="utf-8") as f: json.dump(n_crops_per_instance, f, indent=4)

def compute_train_rgb_mean_std(experiment_ft_dir: str, exp_metadata: Dict[str, Any]):
    classes = exp_metadata.get("CLASSES")
    return TrainRGBMeanStdComputer(experiment_ft_dir, classes)()

def set_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_model(experiment_ft_dir: str, experiment_metadata: Dict[str, Any], ft_metadata: Dict[str, Any], device: str):
    model_name, classes = experiment_metadata.get("MODEL_NAME"), experiment_metadata.get("CLASSES")
    ft_mode, ch_layers = ft_metadata["HYPERPARAMETERS"].get("ft_mode"), ft_metadata["HYPERPARAMETERS"].get("ch_layers")
    
    checkpoint_dir = os.path.join(experiment_ft_dir, "checkpoints")

    if "MODEL_FINE_TUNING" in ft_metadata["TIMESTAMPS"]:
        logger.info(f"Fine-tuning is completed. Loading a fully-trained '{model_name}'")
        best_checkpoint_path = os.path.join(checkpoint_dir, "val_best_model.pth")
        model = load_trained_model(model_name, classes, ft_mode, ch_layers, best_checkpoint_path, device)
        return model, None

    epochs_completed = ft_metadata["FINE_TUNING_DETAILS"].get("EPOCHS_COMPLETED", 0)
    if epochs_completed > 0:
        logger.info(f"Fine-tuning has been stopped after '{epochs_completed}' epochs. Resuming...")
        last_checkpoint_path = os.path.join(checkpoint_dir, "last_checkpoint.pth")
        model, resume_checkpoint = load_last_checkpoint(model_name, classes, ft_mode, ch_layers, last_checkpoint_path, device)

        # The trainer must resume from the epoch stored alongside its saved state.
        checkpoint_epochs = resume_checkpoint.get("epochs_completed")
        if type(checkpoint_epochs) is not int or checkpoint_epochs <= 0:
            raise ValueError(f"Checkpoint '{last_checkpoint_path}' must contain a positive integer 'epochs_completed'.")
        if checkpoint_epochs != epochs_completed:
            raise ValueError(
                f"Cannot resume fine-tuning: metadata reports {epochs_completed} completed epochs, "
                f"but checkpoint '{last_checkpoint_path}' reports {checkpoint_epochs}."
            )
        return model, resume_checkpoint

    model = load_model_to_train(model_name, classes, ft_mode, ch_layers, device)
    return model, None
    

def get_dataloader(experiment_ft_dir: str, phase: str, model_input_size: int, mean_: List[float], std_: List[float],
                   experiment_metadata: Dict[str, Any], ft_metadata: Dict[str, Any], device: str, epoch: int = 1, *,
                   num_workers: int = 0) -> BaseDataLoader:
    """Build a reusable loader wrapper; training uses the seed stored in metadata."""
    if phase not in ("train", "validation", "test"):
        raise ValueError(f"Unknown phase '{phase}'. Expected 'train', 'validation' or 'test'.")

    directory = os.path.join(experiment_ft_dir, phase)
    classes = experiment_metadata["CLASSES"]
    batch_size = ft_metadata["HYPERPARAMETERS"].get("batch_size")

    if phase == "train":
        train_transforms = ft_metadata["HYPERPARAMETERS"].get("train_transforms")
        random_seed = ft_metadata["HYPERPARAMETERS"].get("random_seed")
        return TrainDataLoader(
            directory=directory, classes=classes, batch_size=batch_size, model_input_size=model_input_size,
            mean_=mean_, std_=std_, device=device, random_seed=random_seed,
            train_transforms=train_transforms, epoch=epoch, num_workers=num_workers
        )

    return TestDataLoader(
        directory=directory, classes=classes, batch_size=batch_size, model_input_size=model_input_size,
        mean_=mean_, std_=std_, device=device, num_workers=num_workers
    )

def remove_subdirectories(experiment_ft_dir: str, experiment_metadata: Dict[str, Any]):
    dataset, classes = experiment_metadata.get("DATASET"), experiment_metadata.get("CLASSES")
    FTDatasetPreparator(experiment_ft_dir, dataset, classes).remove_subdirectories()
