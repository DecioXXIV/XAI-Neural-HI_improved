import os, copy, json, hashlib, tempfile, torch
import numpy as np
from datetime import datetime
from time import perf_counter
from typing import Dict, Any, List
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.optim import Optimizer, SGD, Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from data.dataloaders import TrainDataLoader, TestDataLoader
from data.train_transform_presets import TRAIN_TRANSFORM_PRESETS
from src.utils.constants import METADATA_ROOT
from src.utils.logger import Logger
from src.utils.metadata.metadata_handler import MetadataHandler
from src.utils.metadata.operations import FINE_TUNING_METADATA_FILENAME
from src.utils.fine_tuning.early_stopping import EarlyStopping
from src.utils.fine_tuning.history_handler import HistoryHandler
from src.utils.fine_tuning.checkpoint_saver import CheckpointSaver, capture_rng_state, restore_rng_state

logger = Logger(__name__)

class ModelTrainer:
    """Train crops and checkpoint the complete state between epochs.

    With early stopping, total_epochs is the minimum number of epochs; patience
    starts afterwards. max_epochs defaults to 100 and must cover total_epochs.
    Seed before model construction and keep data/runtime fixed for exact resume.
    Samplers and crop datasets manage their own epoch seeds.
    Duration sums completed epochs (training and validation), excluding
    setup, artifact writes, interrupted epochs and pauses between runs.
    Total duration is unknown for checkpoints created without a timer.
    """

    def __init__(self, experiment_id: str, experiment_ft_dir: str, model: nn.Module, resume_cp: Dict[str, Any] | None,
                 train_dl: TrainDataLoader, val_dl: TestDataLoader, ft_metadata: Dict[str, Any],
                 device: str | torch.device, *, max_epochs: int | None = None, min_delta: float = 0.0):
        self.experiment_id = experiment_id
        self.experiment_ft_dir = experiment_ft_dir
        self.model = model
        self.resume_cp = resume_cp
        self.train_dl = train_dl
        self.val_dl = val_dl
        self.ft_metadata = ft_metadata
        self.device = torch.device(device)
        
        self.hyperparameters = ft_metadata.get("HYPERPARAMETERS").copy()
        self.metric = self.hyperparameters.get("metric")
        self.num_epochs = self.hyperparameters.get("total_epochs")
        self.use_early_stopping = self.hyperparameters.get("early_stopping")
        self.max_epochs = max_epochs if max_epochs is not None else (100 if self.use_early_stopping else self.num_epochs)
        self.early_stopping = EarlyStopping(self.metric, self.hyperparameters.get("es_patience"), min_delta) if self.use_early_stopping else None
        
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.history: List[Dict[str, Any]] = []
        self.epochs_completed = 0
        self.training_duration_seconds: float | None = 0.0
        self.best_metric = np.inf if self.metric == "loss" else -np.inf
        self.best_epoch = 0
        self.training_complete = False

    def _set_optimizer(self) -> Optimizer:
        parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        optimizer = self.hyperparameters.get("optimizer").lower()
        options = {"lr": self.hyperparameters["lr"], "weight_decay": self.hyperparameters["weight_decay"]}
        optimizer_class = {"sgd": SGD, "adam": Adam, "adamw": AdamW}[optimizer]
        if optimizer_class is SGD: options["momentum"] = 0.9
        return optimizer_class(parameters, **options)

    def _set_scheduler(self, optimizer: Optimizer) -> CosineAnnealingLR | None:
        scheduler = self.hyperparameters.get("lr_scheduler")
        if scheduler is None: return None
        return CosineAnnealingLR(optimizer, T_max=self.num_epochs, eta_min=self.hyperparameters["lr"] * self.hyperparameters["lr_final_decay_ratio"])

    def _reset_scheduler(self, optimizer: Optimizer) -> CosineAnnealingLR:
        for group in optimizer.param_groups: group["initial_lr"] = group["lr"]
        return CosineAnnealingLR(optimizer, T_max=self.max_epochs - self.num_epochs, eta_min=self.hyperparameters.get("lr") * self.hyperparameters.get("lr_final_decay_ratio") * 0.1)

    def _prepare_data(self):
        self.train_dataset, self.t_dl = self.train_dl.load_data()
        self.val_dataset, self.v_dl = self.val_dl.load_data()
        
        if len(self.train_dataset) == 0 or len(self.val_dataset) == 0: raise ValueError("Training and validation datasets must contain crops.")
        if self.train_dl.model_input_size != self.val_dl.model_input_size or self.v_dl.drop_last: raise ValueError("Validation must use the training input size and retain every crop.")
        if self.train_dataset.class_to_idx != self.val_dataset.class_to_idx: raise ValueError("Training and validation class mappings must match.")
        if (self.train_dl.mean, self.train_dl.std) != (self.val_dl.mean, self.val_dl.std): raise ValueError("Training and validation must use the same normalization.")
        
        self.class_to_idx = dict(self.train_dataset.class_to_idx)
        self.num_classes = len(self.class_to_idx)
        has_batch_norm = any(isinstance(module, nn.BatchNorm1d) and module.training for module in self.model.modules())
        if has_batch_norm:
            batch_size = self.t_dl.batch_size
            if batch_size == 1 or (not self.t_dl.drop_last and len(self.t_dl.sampler) % batch_size == 1):
                raise ValueError("BatchNorm1d cannot train on singleton batches. Use LayerNorm or handle the final batch explicitly.")

    def _data_configuration(self) -> Dict[str, Any]:
        signatures = {}
        for phase, dataset in (("train", self.train_dataset), ("validation", self.val_dataset)):
            samples = list(zip(dataset.sample_ids, dataset.targets))
            signatures[phase] = hashlib.sha256(json.dumps(samples, separators=(",", ":")).encode("utf-8")).hexdigest()

        train_transforms = TRAIN_TRANSFORM_PRESETS[self.train_dl.train_transforms]
        extra_probabilities = ("randresizedcrop_p", "cjitter_p", "gray_p", "blur_p", "gn_p")
        if all(train_transforms.get(key) == 0 for key in extra_probabilities) and train_transforms["rand_eras"]["p"] == 0:
            # Affine-only checkpoints store just the parameters of the active pipeline.
            train_transforms = {key: train_transforms[key] for key in ("randaffine", "randaffine_p")}

        return {
            "sample_ids": signatures, "batch_size": self.t_dl.batch_size, "drop_last": self.t_dl.drop_last,
            "validation_batch_size": self.v_dl.batch_size, "sampler": type(self.t_dl.sampler).__name__,
            "input_size": self.train_dl.model_input_size,
            "train_transforms": copy.deepcopy(train_transforms)
        }

    def _runtime(self) -> Dict[str, Any]:
        return {
            "torch_version": str(torch.__version__), 
            "device_type": self.device.type,
            "device_index": (self.device.index if self.device.index is not None else torch.cuda.current_device()) if self.use_amp else None,
            "cuda_device_count": torch.cuda.device_count() if self.use_amp else 0, 
            "amp": self.use_amp,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "matmul_precision": torch.get_float32_matmul_precision()
        }

    def _restore_training_state(self, optimizer: Optimizer, scheduler: CosineAnnealingLR | None):
        checkpoint = self.resume_cp
        if checkpoint.get("format_version") != 1: raise ValueError("Unsupported training checkpoint format.")
        if checkpoint["hyperparameters"] != self.hyperparameters or checkpoint["max_epochs"] != self.max_epochs:
            raise ValueError("Training configuration differs from the checkpoint.")
        if checkpoint["class_to_idx"] != self.class_to_idx: raise ValueError("Class mapping differs from the checkpoint.")
        if checkpoint["normalization"] != {"mean": list(self.train_dl.mean), "std": list(self.train_dl.std)}:
            raise ValueError("Normalization differs from the checkpoint.")
        if checkpoint["runtime"] != self._runtime(): raise ValueError("Training runtime differs from the checkpoint.")
        if checkpoint["data_configuration"] != self._data_configuration():
            raise ValueError("Crop IDs, batch configuration or augmentation parameters differ from the checkpoint.")
        epoch = checkpoint["epochs_completed"]
        history = checkpoint["history"]
        duration = checkpoint.get("training_duration_seconds")
        if duration is not None and (type(duration) not in (int, float) or not np.isfinite(duration) or duration < 0):
            raise ValueError("Invalid checkpoint training duration.")
        if duration is None:
            logger.warning("Previous training duration is unavailable; total duration will remain unknown.")
        if type(epoch) is not int or not 1 <= epoch <= self.max_epochs: raise ValueError("Invalid checkpoint epoch.")
        if not isinstance(history, list) or len(history) != epoch or any(record["epoch"] != index for index, record in enumerate(history, 1)):
            raise ValueError("Checkpoint history does not match its completed epochs.")
        if not np.isfinite(checkpoint["best_metric"]) or not 1 <= checkpoint["best_epoch"] <= epoch:
            raise ValueError("Invalid best-model checkpoint state.")
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if scheduler is not None:
            if checkpoint["scheduler_state_dict"] is None: raise ValueError("Missing scheduler state.")
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        elif checkpoint["scheduler_state_dict"] is not None: raise ValueError("Unexpected scheduler state.")
        # Load optimizer last: scheduler construction must not overwrite its LR.
        optimizer.load_state_dict(copy.deepcopy(checkpoint["optimizer_state_dict"]))
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if self.early_stopping is not None: self.early_stopping.load_state_dict(checkpoint["early_stopping"])
        elif checkpoint["early_stopping"] is not None: raise ValueError("Unexpected early stopping state.")
        self.history = copy.deepcopy(history)
        self.epochs_completed = epoch
        self.training_duration_seconds = float(duration) if duration is not None else None
        self.best_metric = float(checkpoint["best_metric"])
        self.best_epoch = checkpoint["best_epoch"]
        self.training_complete = checkpoint["training_complete"]
        early_stop = self.early_stopping is not None and self.early_stopping.early_stop
        expected_completion = early_stop or epoch == self.max_epochs
        if type(self.training_complete) is not bool or self.training_complete != expected_completion:
            raise ValueError("Inconsistent checkpoint completion state.")
        # Restore after model, optimizer, scheduler and loaders are prepared.
        restore_rng_state(checkpoint["rng_state"], self.use_amp)
        self.resume_cp = None

    def _compute_metrics(self, loss_sum: float, targets: List[torch.Tensor], predictions: List[torch.Tensor]) -> Dict[str, float]:
        labels = torch.cat(targets).cpu().numpy()
        predicted = torch.cat(predictions).cpu().numpy()
        classes = np.arange(self.num_classes)

        return {
            "loss": float(loss_sum / len(labels)),
            "accuracy": float(accuracy_score(labels, predicted)),
            "macrof1": float(f1_score(labels, predicted, labels=classes, average="macro", zero_division=0)),
            "weightedf1": float(f1_score(labels, predicted, labels=classes, average="weighted", zero_division=0))
        }

    def _run_epoch(self, loader, criterion: nn.Module, epoch: int, optimizer: Optimizer | None = None) -> Dict[str, float]:
        training = optimizer is not None
        self.model.train(training)
        predictions, targets = [], []
        loss_sum, total_samples = 0.0, 0
        updates, skipped_steps = 0, 0
        log_interval = max(1, len(loader) // 20)
        pbar = tqdm(loader, desc=f"{'Training' if training else 'Validation'} epoch {epoch}", dynamic_ncols=True)
        with torch.enable_grad() if training else torch.inference_mode():
            for batch_index, (data, target) in enumerate(pbar, 1):
                data = data.to(self.device, non_blocking=self.device.type == "cuda")
                target = target.to(self.device, non_blocking=self.device.type == "cuda")
                if training: optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                    output = self.model(data)
                    if output.ndim != 2 or output.shape != (target.size(0), self.num_classes):
                        raise ValueError("Model output must contain one logit per class and crop.")
                    loss = criterion(output, target)
                value = float(loss.detach().item())
                if not np.isfinite(value):
                    raise FloatingPointError(f"Non-finite loss in epoch {epoch}, batch {batch_index}.")
                if training:
                    self.scaler.scale(loss).backward()
                    previous_scale = self.scaler.get_scale() if self.use_amp else 1.0
                    self.scaler.step(optimizer)
                    self.scaler.update()
                    skipped = self.use_amp and self.scaler.get_scale() < previous_scale
                    skipped_steps += int(skipped)
                    updates += int(not skipped)
                batch_size = target.size(0)
                loss_sum += value * batch_size
                total_samples += batch_size
                predictions.append(output.detach().argmax(dim=1))
                targets.append(target)
                if batch_index % log_interval == 0: pbar.set_postfix(loss=loss_sum / total_samples, refresh=False)
        if total_samples == 0: raise ValueError("The data loader produced no crops.")
        if training:
            self.optimizer_updates = updates
            if skipped_steps: logger.warning(f"Epoch {epoch}: AMP skipped {skipped_steps} optimizer updates.")
        metrics = self._compute_metrics(loss_sum, targets, predictions)
        if not all(np.isfinite(value) for value in metrics.values()): raise FloatingPointError("Non-finite epoch metrics.")
        return metrics

    def _train_one_epoch(self, epoch: int, optimizer: Optimizer, criterion: nn.Module) -> Dict[str, float]:
        self.train_dl.update_epoch(epoch)
        return self._run_epoch(self.t_dl, criterion, epoch, optimizer)

    def _validate_one_epoch(self, epoch: int, criterion: nn.Module) -> Dict[str, float]:
        return self._run_epoch(self.v_dl, criterion, epoch)

    def _create_checkpoint(self, optimizer: Optimizer, scheduler: CosineAnnealingLR | None) -> Dict[str, Any]:
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        return {
            "format_version": 1, 
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(), 
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": self.scaler.state_dict(), 
            "early_stopping": self.early_stopping.state_dict() if self.early_stopping is not None else None,
            "rng_state": capture_rng_state(self.use_amp), 
            "epochs_completed": self.epochs_completed,
            "training_duration_seconds": self.training_duration_seconds,
            "best_metric": self.best_metric, 
            "best_epoch": self.best_epoch, 
            "history": self.history,
            "hyperparameters": self.hyperparameters, 
            "max_epochs": self.max_epochs, 
            "class_to_idx": self.class_to_idx,
            "normalization": {"mean": list(self.train_dl.mean), "std": list(self.train_dl.std)}, 
            "runtime": self._runtime(),
            "data_configuration": self._data_configuration(),
            "training_complete": self.training_complete
        }

    def _save_metadata(self, path: str):
        details = self.ft_metadata.setdefault("FINE_TUNING_DETAILS", {})
        details.update({"EPOCHS_COMPLETED": self.epochs_completed, "BEST_EPOCH": self.best_epoch,
                        "BEST_METRIC": self.best_metric, "TRAINING_COMPLETE": self.training_complete})
        if self.training_complete:
            details["DURATION_SECONDS"] = self.training_duration_seconds
            self.ft_metadata.setdefault("TIMESTAMPS", {}).setdefault("MODEL_FINE_TUNING", datetime.now().isoformat())
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
                temporary_path = stream.name
            MetadataHandler(temporary_path).save_metadata(self.ft_metadata)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and os.path.exists(temporary_path): os.remove(temporary_path)

    def __call__(self):
        """Persist progress; pass a metadata path outside experiments/<id>/fine_tuning."""
        ft_metadata_path = os.path.join(METADATA_ROOT, self.experiment_id, FINE_TUNING_METADATA_FILENAME)
        self.model.to(self.device)
        self.model.train()
        self._prepare_data()
        optimizer = self._set_optimizer()
        scheduler = self._set_scheduler(optimizer)
        criterion = nn.CrossEntropyLoss(label_smoothing=self.hyperparameters["label_smoothing"])
        history_handler = HistoryHandler(self.experiment_ft_dir)
        checkpoint_saver = CheckpointSaver(self.experiment_ft_dir)
        if self.resume_cp is not None:
            self._restore_training_state(optimizer, scheduler)
        elif (self.ft_metadata.get("FINE_TUNING_DETAILS", {}).get("EPOCHS_COMPLETED", 0) or history_handler.load_history()
              or os.path.exists(os.path.join(self.experiment_ft_dir, "checkpoints", "last_checkpoint.pth"))):
            raise ValueError("Existing training progress requires a resume checkpoint.")
        logger.info(f"Trainable parameters: {sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)}")
        if self.training_complete:
            # A completed checkpoint can regenerate exports without another epoch.
            history_handler.save_history(self.history)
            self._save_metadata(ft_metadata_path)
        else:
            for epoch in range(self.epochs_completed + 1, self.max_epochs + 1):
                epoch_start = perf_counter()
                learning_rate = float(optimizer.param_groups[0]["lr"])
                train_metrics = self._train_one_epoch(epoch, optimizer, criterion)
                val_metrics = self._validate_one_epoch(epoch, criterion)
                self.history.append({"epoch": epoch, "learning_rate": learning_rate, "train": train_metrics,
                                     "validation": val_metrics, "optimizer_updates": self.optimizer_updates})
                value = val_metrics[self.metric]
                improved = value < self.best_metric if self.metric == "loss" else value > self.best_metric
                if improved: self.best_metric, self.best_epoch = float(value), epoch
                early_stop = self.early_stopping.step(value, count_patience=epoch > self.num_epochs) if self.early_stopping is not None else False
                if scheduler is not None:
                    if self.optimizer_updates: scheduler.step()
                    if self.use_early_stopping and epoch == self.num_epochs and self.max_epochs > self.num_epochs:
                        scheduler = self._reset_scheduler(optimizer)
                self.epochs_completed = epoch
                self.training_complete = early_stop or epoch == self.max_epochs
                epoch_duration = perf_counter() - epoch_start
                if self.training_duration_seconds is not None:
                    self.training_duration_seconds += epoch_duration
                # Every state now describes the next epoch, including phase transitions.
                checkpoint = self._create_checkpoint(optimizer, scheduler)
                if improved:
                    best_checkpoint = {key: checkpoint[key] for key in ("format_version", "model_state_dict", "epochs_completed", "class_to_idx", "normalization", "hyperparameters")}
                    best_checkpoint.update({"metric": self.metric, "metric_value": self.best_metric})
                    checkpoint_saver("val_best_model", best_checkpoint)
                checkpoint_saver("last_checkpoint", checkpoint)
                history_handler.save_history(self.history)
                self._save_metadata(ft_metadata_path)
                logger.info(f"Epoch {epoch}/{self.max_epochs} | LR: {learning_rate:.6g} | Train: {train_metrics} | Validation: {val_metrics}")
                if self.training_complete: break
