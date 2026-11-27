import os, json, re, cv2, tempfile, unicodedata
import numpy as np
from dataclasses import dataclass
from PIL import Image

from src.utils.constants import DATA_ROOT, SEGMENTATIONS_ROOT
from src.utils.segmentation.segments_handler import SegmentsHandler

@dataclass(frozen=True)
class Cut:
    x: int
    cost: float

class WordSemanticSegmentsHandler(SegmentsHandler):
    """Align line transcriptions with ink and save the word segment map."""

    def __init__(self, width_weight=2.6, use_baseline_band=False):
        self.width_weight = width_weight
        self.use_baseline_band = use_baseline_band

    def generate_segments(self, instance_path: str) -> None:
        """Save word segments and their colored image."""
        relative_path = os.path.relpath(instance_path, DATA_ROOT)
        dataset, cls, split, filename = relative_path.split(os.sep)
        instance_name = os.path.splitext(filename)[0]
        input_dir = os.path.join(SEGMENTATIONS_ROOT, dataset, cls, instance_name)
        output_dir = os.path.join(input_dir, "semantic_word")

        page_shape, lines, transcriptions_by_id, colored_lines = self._load_page_inputs(
            instance_path, input_dir
        )
        height, width = page_shape
        segments = np.zeros(page_shape, dtype=np.int32)
        next_segment_id = 1
        for line in lines:
            if line["status"] != "ok":
                continue

            line_id = line["line"]
            source = transcriptions_by_id.get(line_id, {})
            text = source.get("text")

            polygon = np.asarray(line["boundary"], dtype=np.int32)
            x, y, w, h = cv2.boundingRect(polygon)
            if x < 0 or y < 0 or x + w > width or y + h > height or w <= 0 or h <= 0:
                raise ValueError(f"Invalid boundary for line {line_id} in {input_dir}")
            if source.get("status") != "ok" or not isinstance(text, str) or not text.strip():
                continue

            line_region = np.s_[y:y + h, x:x + w]
            color_code = ((line_id + 1) * 0x9E3779) & 0xFFFFFF
            color = (color_code >> 16, (color_code >> 8) & 255, color_code & 255)
            ink = np.all(colored_lines[line_region] == color, axis=2)
            if not ink.any():
                continue

            line_segments = segments[line_region]
            for start, stop in self._word_spans(text, ink, line.get("baseline", []), x, y):
                word_ink = ink[:, start:stop]
                target = line_segments[:, start:stop]
                if np.any(target[word_ink]):
                    raise ValueError(f"Overlapping word segments in line {line_id} in {input_dir}")
                target[word_ink] = next_segment_id
                next_segment_id += 1

        self._save_segments(segments, output_dir)
        self._save_colored_segments(segments, os.path.join(output_dir, "segments_colorized.png"))

    @staticmethod
    def _load_page_inputs(instance_path: str, directory: str):
        binarization_path = os.path.join(directory, "binarization.npz")
        with np.load(binarization_path, allow_pickle=False) as archive:
            page_shape = archive["binarization"].shape
        if len(page_shape) != 2:
            raise ValueError(f"Expected a 2D binarization in {binarization_path}")

        with open(os.path.join(directory, "lines.json"), encoding="utf-8") as file:
            lines = json.load(file)["lines"]
        with open(os.path.join(directory, "transcription.json"), encoding="utf-8") as file:
            transcriptions = json.load(file)["lines"]
        transcriptions_by_id = {record["line"]: record for record in transcriptions}
        if len(transcriptions_by_id) != len(transcriptions):
            raise ValueError(f"Duplicate transcription line IDs in {directory}")
        line_ids = {line["line"] for line in lines}
        if len(line_ids) != len(lines):
            raise ValueError(f"Duplicate line IDs in {directory}")

        height, width = page_shape
        with Image.open(os.path.join(directory, "lines_colorized.png")) as image:
            if image.size != (width, height):
                raise ValueError(f"Line image and binarization have different dimensions: {directory}")
            colored_lines = np.asarray(image.convert("RGB"))
        with Image.open(instance_path) as image:
            if image.size != (width, height):
                raise ValueError(f"Page image and binarization have different dimensions: {instance_path}")

        return page_shape, lines, transcriptions_by_id, colored_lines

    @staticmethod
    def _save_colored_segments(segments, destination):
        max_id = int(segments.max())
        if max_id > 0xFFFFFF:
            raise ValueError("Too many segments to assign a unique RGB color to each one.")

        # Multiplication by an odd number permutes the 24-bit colors and keeps zero black.
        ids = np.arange(max_id + 1, dtype=np.uint32)
        codes = (ids * np.uint32(0x9E3779)) & np.uint32(0xFFFFFF)
        palette = np.column_stack((codes >> 16, (codes >> 8) & 255, codes & 255)).astype(np.uint8)
        colored = palette[segments]

        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=os.path.dirname(destination), prefix=".segments_colorized-",
                                             suffix=".png", delete=False) as file:
                temporary_path = file.name
                Image.fromarray(colored).save(file, format="PNG")
            os.replace(temporary_path, destination)
        finally:
            if temporary_path is not None and os.path.exists(temporary_path):
                os.unlink(temporary_path)

    @staticmethod
    def _runs(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        return zip(edges[::2], edges[1::2], strict=True)

    def _profile(self, ink, baseline, crop_x, crop_y):
        full = ink.sum(axis=0)
        if not self.use_baseline_band or len(baseline) < 2:
            return full
        points = np.asarray(baseline) - [crop_x, crop_y]
        xs, indices = np.unique(points[:, 0], return_index=True)
        if xs.size < 2:
            return full
        baseline_y = np.interp(np.arange(ink.shape[1]), xs, points[indices, 1])
        y, x = np.nonzero(ink)
        lower, upper = np.quantile(y - baseline_y[x], [0.15, 0.85])
        if upper - lower < 4:
            return full
        offsets = np.arange(ink.shape[0])[:, None] - baseline_y
        return (ink & (offsets >= lower) & (offsets <= upper)).sum(axis=0)

    def _candidates(self, ink, profile, left, right):
        span = profile[left:right]
        height = np.count_nonzero(ink.any(axis=1))
        gap_scale = max(1.0, 0.05 * height)
        candidates = []

        def add(x, evidence_cost):
            crossings = int(np.count_nonzero(ink[:, x - 1] & ink[:, x]))
            candidates.append(Cut(x, evidence_cost + 6.0 * crossings / height))

        for start, stop in self._runs(span == 0):
            if 0 < start and stop < span.size:
                width = int(stop - start)
                add(int(left + (start + stop) // 2),
                    0.8 - np.log1p(width / gap_scale))
        if span.size >= 5:
            neighborhoods = np.lib.stride_tricks.sliding_window_view(span, 5)
            centers = neighborhoods[:, 2]
            density_scale = max(1, int(profile.max()))
            minima = ((centers > 0) & (centers <= 0.30 * density_scale)
                      & (centers == neighborhoods.min(axis=1)))
            for start, stop in self._runs(minima):
                x = int(left + 2 + (start + stop - 1) // 2)
                add(x, 1.25 + 6.0 * profile[x] / density_scale)
        return sorted(candidates, key=lambda cut: cut.x)

    @staticmethod
    def _token_width(token):
        known = token.replace("[]", "")
        width = sum(
            0.4 if category.startswith("P") else 1.0
            for category in map(unicodedata.category, unicodedata.normalize("NFD", known))
            if category == "Co" or not category.startswith(("M", "C"))
        )
        return max(0.4, width + 2.0 * token.count("[]"))

    def _align(self, words, candidates, occupied, left, right):
        if len(candidates) < len(words) - 1:
            return None
        positions = np.array([left, *(cut.x for cut in candidates), right])
        costs = np.array([0.0, *(cut.cost for cut in candidates), 0.0])
        widths = np.array([self._token_width(word) for word in words])
        expected = (right - left) * widths / widths.sum()
        prefix = np.r_[0, np.cumsum(occupied)]
        previous = np.full(len(positions), np.inf)
        previous[0] = 0.0
        backtracks = np.full((len(words), len(positions)), -1, dtype=int)

        for i, (word, expected_width) in enumerate(zip(words, expected, strict=True)):
            current = np.full_like(previous, np.inf)
            words_left = len(words) - i - 1
            ends = range(i + 1, len(positions) - words_left) if words_left else [len(positions) - 1]
            weight = self.width_weight * (0.25 if "[]" in word else 1.0)
            for j in ends:
                x = positions[j]
                starts = positions[:j]
                nonempty = prefix[x] > prefix[starts]
                width_cost = weight * np.log((x - starts) / expected_width) ** 2
                options = previous[:j] + (width_cost + costs[j])
                options[~nonempty] = np.inf
                best_start = int(options.argmin())
                score = options[best_start]
                if np.isfinite(score):
                    current[j] = score
                    backtracks[i, j] = best_start
            previous = current

        if not np.isfinite(previous[-1]):
            return None
        cuts = []
        j = len(positions) - 1
        for i in range(len(words) - 1, -1, -1):
            j = backtracks[i, j]
            if i > 0:
                cuts.append(int(positions[j]))
        return cuts[::-1]

    def _word_spans(self, text, ink, baseline, crop_x, crop_y):
        # Some existing transcriptions contain '[ ]' for the same marker as '[]'.
        normalized = re.sub(r"\[\s+\]", "[]", text)
        words = normalized.split()
        occupied = ink.any(axis=0)
        x_ink = np.flatnonzero(occupied)
        left, right = int(x_ink[0]), int(x_ink[-1] + 1)
        profile = self._profile(ink, baseline, crop_x, crop_y)
        candidates = self._candidates(ink, profile, left, right)
        cuts = self._align(words, candidates, occupied, left, right)
        if cuts is None:
            return ()
        edges = [left, *cuts, right]
        return zip(edges[:-1], edges[1:], strict=True)
