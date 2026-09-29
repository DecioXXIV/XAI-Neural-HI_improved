import math
from typing import Dict, Any


class EarlyStopping:
    def __init__(self, metric: str, patience: int, min_delta: float = 0.0):
        if not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("'min_delta' must be finite and non-negative.")
        self.metric = metric
        self.patience = patience
        self.min_delta = float(min_delta)
        self.best_val_metric = math.inf if metric == "loss" else -math.inf
        self.patience_counter = 0
        self.early_stop = False

    def step(self, value: float, *, count_patience: bool = True) -> bool:
        if not math.isfinite(value): raise FloatingPointError("Early stopping received a non-finite metric.")
        if self.early_stop: return True
        improved = value < self.best_val_metric - self.min_delta if self.metric == "loss" else value > self.best_val_metric + self.min_delta
        if improved:
            self.best_val_metric = float(value)
            self.patience_counter = 0
        elif count_patience:
            self.patience_counter += 1
            self.early_stop = self.patience_counter >= self.patience
        return self.early_stop

    def state_dict(self) -> Dict[str, Any]:
        return {
            "metric": self.metric, "patience": self.patience, "min_delta": self.min_delta,
            "best_val_metric": float(self.best_val_metric), "patience_counter": self.patience_counter,
            "early_stop": self.early_stop
        }

    def load_state_dict(self, state: Dict[str, Any]):
        if (state["metric"], state["patience"], state["min_delta"]) != (self.metric, self.patience, self.min_delta):
            raise ValueError("Early stopping configuration differs from the checkpoint.")
        counter = state["patience_counter"]
        if type(counter) is not int or counter < 0 or type(state["early_stop"]) is not bool:
            raise ValueError("Invalid early stopping state.")
        if not math.isfinite(state["best_val_metric"]): raise ValueError("Invalid best early stopping metric.")
        if state["early_stop"] != (counter >= self.patience): raise ValueError("Inconsistent early stopping counter.")
        self.best_val_metric = float(state["best_val_metric"])
        self.patience_counter = counter
        self.early_stop = state["early_stop"]
