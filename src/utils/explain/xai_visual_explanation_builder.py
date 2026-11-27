import os, json, base64, tempfile
from contextlib import contextmanager
from html import escape
from typing import Dict, Iterator, Tuple
from urllib.parse import quote

import numpy as np
import pandas as pd
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap

from data.crop_retriever import CropRetriever
from src.utils.logger import Logger

logger = Logger(__name__)

class XaiVisualExplanationBuilder:
    TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "templates")
    SEGMENT_COLOR_MULTIPLIER = 0x9E3779

    def __init__(self, segmentation_entry: str, *, overlay_alpha: float = 0.5):
        if not 0 <= overlay_alpha <= 1: raise ValueError("'overlay_alpha' must be between 0 and 1.")
        self.seg_type, self.overlay_alpha = segmentation_entry.split('_')[0], overlay_alpha

    def __call__(self, page_name: str, page_xai_dir: str, instance_path: str, segments_path: str) -> None:
        """Build visualizations from the original page, saved scores and precomputed segments."""
        if self.is_current(page_name, page_xai_dir, instance_path, segments_path):
            logger.debug(f"Reusing visualization for '{page_name}'.")
            return

        paths = self.get_output_paths(page_name, page_xai_dir)
        with np.load(segments_path, allow_pickle=False) as archive:
            segments = archive["segments"]
        self._validate_segments(segments)
        with open(os.path.join(page_xai_dir, "aggregated_scores.json"), "r", encoding="utf-8") as f:
            raw_scores = json.load(f)
        scores, score_map = self._retrieve_scores_and_map(segments, raw_scores)

        configuration = self._get_configuration(instance_path, page_xai_dir, segments_path)
        crop_coordinates = pd.read_csv(os.path.join(page_xai_dir, "crop_coordinates.csv"))
        with Image.open(instance_path) as image, CropRetriever.prepare_page_image(image, crop_coordinates) as padded_image:
            # The final marker must remain absent if regeneration is interrupted.
            if os.path.exists(paths["metadata"]): os.remove(paths["metadata"])
            self._build_static_visualization(padded_image, score_map, paths["static"])
            self._build_interactive_visualization(
                page_name, segments, scores, paths, configuration["page_image_src"], image.size
            )
        self._save_text(paths["metadata"], json.dumps(configuration, indent=4))

    @staticmethod
    def get_output_paths(page_name: str, page_xai_dir: str) -> Dict[str, str]:
        suffixes = {
            "static": "visual_exp.png", "html": "interactive.html", "css": "interactive.css",
            "javascript": "interactive.js", "data": "interactive_data.js",
            "segment_map": "segment_id_map.png", "scores": "interactive_scores.json",
            "metadata": "visualization_metadata.json"
        }
        return {key: os.path.join(page_xai_dir, f"{page_name}_{suffix}") for key, suffix in suffixes.items()}

    def is_current(self, page_name: str, page_xai_dir: str, instance_path: str, segments_path: str) -> bool:
        paths = self.get_output_paths(page_name, page_xai_dir)
        try:
            required_paths = [
                *paths.values(), instance_path,
                os.path.join(page_xai_dir, "crop_coordinates.csv"),
                segments_path,
                os.path.join(page_xai_dir, "aggregated_scores.json"),
            ]
            if any(not os.path.isfile(path) or os.path.getsize(path) == 0 for path in required_paths): return False
            with open(paths["metadata"], "r", encoding="utf-8") as f:
                return json.load(f) == self._get_configuration(instance_path, page_xai_dir, segments_path)
        except (OSError, ValueError): return False

    def _get_configuration(self, instance_path: str, page_xai_dir: str, segments_path: str) -> dict:
        relative_path = os.path.relpath(instance_path, page_xai_dir).replace(os.sep, "/")
        return {
            "seg_type": self.seg_type,
            "overlay_alpha": self.overlay_alpha,
            "page_image_src": quote(relative_path, safe="/"),
            "segments_path": os.path.relpath(segments_path, page_xai_dir),
        }

    @staticmethod
    def _validate_segments(segments: np.ndarray) -> None:
        """Check the ID range required by the interactive PNG encoding."""
        if np.max(segments) > 0xFFFFFF:
            raise ValueError("Segment IDs exceed the 24-bit RGB encoding limit.")

    def _retrieve_scores_and_map(self, segments: np.ndarray, raw_scores: Dict[str, float]) -> Tuple[Dict[int, float], np.ma.MaskedArray]:
        scores = {int(key): float(value) for key, value in raw_scores.items()}
        if not all(np.isfinite(value) for value in scores.values()):
            raise ValueError("Attribution scores must be finite.")
        # A compact lookup also supports sparse IDs without allocating up to the largest ID.
        segment_ids, inverse = np.unique(segments, return_inverse=True)
        present_ids = set(segment_ids)
        scores = {key: value for key, value in sorted(scores.items())
                  if key in present_ids and (self.seg_type != "semantic" or key != 0)}
        values = np.asarray([scores.get(int(segment_id), np.nan) for segment_id in segment_ids], dtype=np.float64)
        score_map = values[inverse].reshape(segments.shape)
        return scores, np.ma.masked_invalid(score_map)

    def _build_static_visualization(self, image: Image.Image, score_map: np.ma.MaskedArray, path: str) -> None:
        if score_map.shape != (image.height, image.width):
            raise ValueError("Segment map dimensions must match the page image.")
        cmap = LinearSegmentedColormap.from_list("RdWhGn", ["red", "white", "green"])
        cmap.set_bad((0, 0, 0, 0))
        rgba = cmap((score_map + 1) / 2, bytes=True)
        rgba[..., 3] = np.rint(rgba[..., 3] * self.overlay_alpha).astype(np.uint8)
        with image.convert("RGBA") as page, Image.fromarray(rgba) as overlay:
            with Image.alpha_composite(page, overlay) as composite, composite.convert("RGB") as result:
                with self._atomic_output_path(path) as temporary_path:
                    result.save(temporary_path, format="PNG")

    def _build_interactive_visualization(self, page_name: str, segments: np.ndarray,
                                       scores: Dict[int, float], paths: Dict[str, str],
                                       page_image_src: str, original_size: Tuple[int, int]) -> None:
        original_width, original_height = original_size
        encoding = self._save_segment_map(segments, paths["segment_map"])
        self._save_text(paths["scores"], json.dumps(scores, indent=4, allow_nan=False))
        with open(paths["segment_map"], "rb") as f:
            # Embedding this map permits canvas pixel reads when the HTML is opened from disk.
            segment_map_src = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
        payload = {
            "pageName": page_name, "segType": self.seg_type,
            "pageImageSrc": page_image_src,
            "pageImageSize": {"width": original_width, "height": original_height},
            "pagePadding": {
                "right": segments.shape[1] - original_width,
                "bottom": segments.shape[0] - original_height,
            },
            "segmentMapSrc": segment_map_src, "segmentMapEncoding": encoding, "scores": scores
        }
        self._save_text(paths["data"], "window.XAI_INTERACTIVE_DATA = Object.freeze(" +
                        json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False) + ");\n")
        for key, template_name in (("css", "interactive_explanation.css"), ("javascript", "interactive_explanation.js")):
            self._save_text(paths[key], self._load_template(template_name))

        replacements = {
            "__XAI_PAGE_TITLE__": escape(page_name),
            "__XAI_CSS_FILE__": escape(quote(os.path.basename(paths["css"]), safe=""), quote=True),
            "__XAI_DATA_FILE__": escape(quote(os.path.basename(paths["data"]), safe=""), quote=True),
            "__XAI_JS_FILE__": escape(quote(os.path.basename(paths["javascript"]), safe=""), quote=True)
        }
        html = self._load_template("interactive_explanation.html")
        for placeholder, value in replacements.items(): html = html.replace(placeholder, value)
        self._save_text(paths["html"], html)

    def _get_segment_map_encoding(self, segments: np.ndarray) -> dict:
        offset = 0 if self.seg_type == "semantic" else 0x4A90E2
        inverse_multiplier = pow(self.SEGMENT_COLOR_MULTIPLIER, -1, 1 << 24)
        if self.seg_type == "sqpatches":
            black_id = (-offset * inverse_multiplier) & 0xFFFFFF
            if np.any(segments == black_id):
                # Map an absent ID to black, preserving unique colors for every present segment.
                segment_ids = np.unique(segments)
                gaps = np.flatnonzero(segment_ids != np.arange(len(segment_ids)))
                unused_id = int(gaps[0]) if len(gaps) else len(segment_ids)
                if unused_id > 0xFFFFFF:
                    raise ValueError("Cannot reserve black with more than 16777215 square segments.")
                offset = (-unused_id * self.SEGMENT_COLOR_MULTIPLIER) & 0xFFFFFF
        return {"offset": offset, "inverseMultiplier": inverse_multiplier}

    def _save_segment_map(self, segments: np.ndarray, path: str) -> dict:
        # An odd multiplier permutes all 24-bit IDs, giving unique, reversible colors.
        encoding = self._get_segment_map_encoding(segments)
        color_codes = (segments.astype(np.uint32) * self.SEGMENT_COLOR_MULTIPLIER + encoding["offset"]) & 0xFFFFFF
        rgb_map = np.empty((*segments.shape, 3), dtype=np.uint8)
        rgb_map[..., 0] = (color_codes >> 16) & 255
        rgb_map[..., 1] = (color_codes >> 8) & 255
        rgb_map[..., 2] = color_codes & 255
        with Image.fromarray(rgb_map) as image, self._atomic_output_path(path) as temporary_path:
            image.save(temporary_path, format="PNG")
        return encoding

    def _load_template(self, template_name: str) -> str:
        with open(os.path.join(self.TEMPLATE_DIR, template_name), "r", encoding="utf-8") as f: return f.read()

    def _save_text(self, path: str, text: str) -> None:
        with self._atomic_output_path(path) as temporary_path:
            with open(temporary_path, "w", encoding="utf-8") as f: f.write(text)

    @staticmethod
    @contextmanager
    def _atomic_output_path(path: str) -> Iterator[str]:
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), suffix=".tmp", delete=False) as stream:
            temporary_path = stream.name
        try:
            yield temporary_path
            os.replace(temporary_path, path)
        finally:
            if os.path.exists(temporary_path): os.remove(temporary_path)
