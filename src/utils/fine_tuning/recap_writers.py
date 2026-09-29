import os, json
import numpy as np
from typing import List, Dict, Any
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from src import METRICS
from src.utils.logger import Logger
from src.utils.fine_tuning.history_handler import HistoryHandler

logger = Logger(__name__)


class TrainingRecapWriter:
    """Summarize saved epoch metrics and draw their training/validation curves.

    Each metric has its own best epoch; these extrema do not select a checkpoint.
    Reports can be regenerated from history.json without loading the model.
    """

    def __init__(self, experiment_ft_dir: str):
        self.history_handler = HistoryHandler(experiment_ft_dir)
        self.history_dir = self.history_handler.history_dir

    def _validate_history(self, history: List[Dict[str, Any]]):
        if not history: raise ValueError("Cannot create a training recap from an empty history.")
        for epoch, record in enumerate(history, 1):
            if not isinstance(record, dict) or type(record.get("epoch")) is not int or record["epoch"] != epoch:
                raise ValueError("Training history must contain consecutive epochs starting at 1.")
            learning_rate = record.get("learning_rate")
            if type(learning_rate) not in (int, float) or not np.isfinite(learning_rate) or learning_rate < 0:
                raise ValueError(f"Invalid learning rate in epoch {epoch}.")
            for phase in ("train", "validation"):
                values = record.get(phase)
                if not isinstance(values, dict): raise ValueError(f"Missing {phase} metrics in epoch {epoch}.")
                for metric in METRICS:
                    value = values.get(metric)
                    if type(value) not in (int, float) or not np.isfinite(value):
                        raise ValueError(f"Invalid {phase} {metric} in epoch {epoch}.")

    def _create_metric_recaps(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        recap = {"epochs_completed": len(history), "train": {}, "validation": {}}
        for phase in ("train", "validation"):
            for metric in METRICS:
                select = min if metric == "loss" else max
                best = select(history, key=lambda record: record[phase][metric])
                recap[phase][metric] = {
                    "best_value": float(best[phase][metric]), "best_epoch": best["epoch"],
                    "final_value": float(history[-1][phase][metric])
                }
        return recap

    def _save_recap(self, recap: Dict[str, Any]):
        path = os.path.join(self.history_dir, "training_recap.json")
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(recap, stream, indent=4, allow_nan=False)

    def _plot_series(self, epochs: List[int], series: Dict[str, List[float]], title: str, ylabel: str, filename: str):
        figure = Figure(figsize=(8, 5))
        FigureCanvasAgg(figure)
        try:
            axis = figure.subplots()
            for label, values in series.items():
                axis.plot(epochs, values, label=label, marker="o" if len(epochs) == 1 else None)
            axis.set(title=title, xlabel="Epoch", ylabel=ylabel)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
            axis.set_xlim(1, max(2, epochs[-1]))
            axis.grid(True, alpha=0.3)
            axis.legend(loc="best")
            figure.savefig(os.path.join(self.history_dir, filename), dpi=150, bbox_inches="tight")
        finally:
            figure.clear()

    def _plot_metric_recaps(self, history: List[Dict[str, Any]]):
        epochs = [record["epoch"] for record in history]
        for metric in METRICS:
            name = metric.replace("f1", "_f1")
            series = {
                "Training": [record["train"][metric] for record in history],
                "Validation": [record["validation"][metric] for record in history]
            }
            title = name.replace("_", " ").title()
            self._plot_series(epochs, series, title, title, f"{name}.png")

    def _plot_learning_rates(self, history: List[Dict[str, Any]]):
        epochs = [record["epoch"] for record in history]
        series = {"Learning rate": [record["learning_rate"] for record in history]}
        self._plot_series(epochs, series, "Learning Rate Schedule", "Learning rate", "learning_rates.png")

    def __call__(self) -> Dict[str, Any]:
        history = self.history_handler.load_history()
        self._validate_history(history)
        os.makedirs(self.history_dir, exist_ok=True)
        recap = self._create_metric_recaps(history)
        self._save_recap(recap)
        self._plot_metric_recaps(history)
        self._plot_learning_rates(history)
        logger.info(f"Training recap saved in '{self.history_dir}'.")
        return recap
