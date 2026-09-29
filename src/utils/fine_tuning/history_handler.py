import os, json, tempfile
from typing import List, Dict, Any


class HistoryHandler:
    def __init__(self, experiment_ft_dir: str):
        self.history_dir = os.path.join(experiment_ft_dir, "history")
        self.history_path = os.path.join(self.history_dir, "history.json")

    def load_history(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.history_path): return []
        with open(self.history_path, encoding="utf-8") as stream:
            history = json.load(stream)
        if not isinstance(history, list): raise ValueError("Training history must contain a list of epoch records.")
        return history

    def save_history(self, history: List[Dict[str, Any]]):
        os.makedirs(self.history_dir, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.history_dir, suffix=".tmp", delete=False) as stream:
                temporary_path = stream.name
                json.dump(history, stream, indent=4, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, self.history_path)
        finally:
            if temporary_path is not None and os.path.exists(temporary_path): os.remove(temporary_path)
