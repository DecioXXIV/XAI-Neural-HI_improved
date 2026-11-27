import json, logging, subprocess
from contextlib import ExitStack
from urllib.parse import urlsplit
from urllib.request import urlopen

from src.utils.segmentation.medusa_transcriber import LM_STUDIO_URL, MODEL_NAME

logger = logging.getLogger(__name__)

class LMStudioService:
    """Provide a loaded Medusa instance for the duration of a transcription run."""

    def __enter__(self) -> str:
        address = urlsplit(LM_STUDIO_URL)

        # Keep callbacks active even if startup fails before entering the caller's block.
        with ExitStack() as cleanup:
            daemon = self._status("daemon", "status", "--json")
            if daemon["status"] == "not-running":
                self._run("daemon", "up")
                cleanup.callback(self._release, "daemon", "down")

            server = self._status("server", "status", "--json", "--quiet")
            if not server["running"]:
                self._run(
                    "server", "start",
                    "--bind", address.hostname,
                    "--port", str(address.port),
                )
                cleanup.callback(self._release, "server", "stop")
            elif server["port"] != address.port:
                raise RuntimeError(
                    f"LM Studio is running on port {server['port']}, "
                    f"but transcription uses port {address.port}."
                )

            model = self._find_model()
            loaded_ids = [instance["id"] for instance in model["loaded_instances"]]
            if loaded_ids:
                model_id = MODEL_NAME if MODEL_NAME in loaded_ids else loaded_ids[0]
            else:
                model_id = MODEL_NAME
                self._run(
                    "load", model["key"],
                    "--gpu", "max",
                    "--context-length", "8192",
                    "--parallel", "2",
                    "--identifier", model_id,
                    "--yes",
                )
                cleanup.callback(self._release, "unload", model_id)

                loaded_instances = self._find_model()["loaded_instances"]
                if not any(instance["id"] == model_id for instance in loaded_instances):
                    raise RuntimeError(f"LM Studio did not expose model instance '{model_id}'.")

            self._cleanup = cleanup.pop_all()

        return model_id

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._cleanup.close()

    @staticmethod
    def _run(*args: str, capture_output: bool = False) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["lms", *args],
            check=True,
            text=True,
            capture_output=capture_output,
            timeout=600,
        )

    def _status(self, *args: str) -> dict:
        return json.loads(self._run(*args, capture_output=True).stdout)

    def _release(self, *args: str) -> None:
        try:
            self._run(*args)
        except (OSError, subprocess.SubprocessError) as error:
            logger.warning("Could not run lms %s during cleanup: %s", " ".join(args), error)

    @staticmethod
    def _find_model() -> dict:
        with urlopen(f"{LM_STUDIO_URL}/api/v1/models", timeout=10) as response:
            models = json.load(response)["models"]

        matches = [model for model in models if MODEL_NAME in model["key"].lower()]
        if len(matches) != 1:
            keys = [model["key"] for model in matches]
            raise RuntimeError(f"Expected one LM Studio model matching '{MODEL_NAME}', found: {keys}")

        return matches[0]
