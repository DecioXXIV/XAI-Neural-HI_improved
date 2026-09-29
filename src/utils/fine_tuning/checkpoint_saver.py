import os, random, tempfile, torch
import numpy as np
from typing import Dict, Any

def capture_rng_state(include_cuda: bool) -> Dict[str, Any]:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(), "torch": torch.get_rng_state(),
        # Plain Python values remain compatible with torch.load(weights_only=True).
        "numpy": {
            "algorithm": numpy_state[0], "keys": numpy_state[1].tolist(),
            "position": int(numpy_state[2]), "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4])
        },
        "cuda": torch.cuda.get_rng_state_all() if include_cuda else None
    }

def restore_rng_state(state: Dict[str, Any], include_cuda: bool):
    numpy_state = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((numpy_state["algorithm"], np.asarray(numpy_state["keys"], dtype=np.uint32),
                         numpy_state["position"], numpy_state["has_gauss"], numpy_state["cached_gaussian"]))
    torch.set_rng_state(state["torch"].cpu())
    if include_cuda:
        if state["cuda"] is None or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG states do not match the available devices.")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])

class CheckpointSaver:
    def __init__(self, experiment_ft_dir: str):
        self.checkpoint_dir = os.path.join(experiment_ft_dir, "checkpoints")

    def __call__(self, cp_name: str, checkpoint: Dict[str, Any]):
        if cp_name not in ("last_checkpoint", "val_best_model"):
            raise ValueError(f"Unknown checkpoint name: '{cp_name}'.")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        path = os.path.join(self.checkpoint_dir, f"{cp_name}.pth")
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.checkpoint_dir, suffix=".tmp", delete=False) as stream:
                temporary_path = stream.name
                torch.save(checkpoint, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and os.path.exists(temporary_path): os.remove(temporary_path)
