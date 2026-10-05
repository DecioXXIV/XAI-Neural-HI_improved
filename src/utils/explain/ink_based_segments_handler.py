import cv2
import numpy as np
from PIL import Image
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from itertools import count
from typing import Callable, Dict, List, Tuple

from src.utils.explain.segments_handler import SegmentsHandler

BG_KERNEL_FACTOR = 0.045
BG_KERNEL_MIN = 31
COLOR_WEIGHT = 0.25
MIN_COMPONENT_AREA = 4
BORDER_MARGIN = 1
TOP_LINE_Y_MAX = 60
TOP_LINE_MAX_HEIGHT = 20
TOP_LINE_MIN_WIDTH = 90
TOP_LINE_MIN_RATIO = 10.0
MIN_COMPONENT_HEIGHT = 2
COMPONENT_MAX_HEIGHT_FACTOR = 0.25
COMPONENT_MAX_WIDTH_FACTOR = 0.35
MIN_PIECE_WIDTH_FACTOR = 0.28
PROJECTION_WINDOW_FACTOR = 0.1
VALLEY_THRESHOLD = 0.16
MIN_VALLEY_DEPTH = 0.2
VALLEY_CONTEXT_FACTOR = 0.5
VALLEY_WIDTH_FACTOR = 0.15

@dataclass(frozen=True)
class CutCandidate:
    position: int  # Boundary before this column; no pixel is erased.
    quality: float  # Comparable separation quality in [0, 1].

@dataclass(frozen=True)
class _SegmentRegion:
    mask: np.ndarray
    background: np.ndarray
    x: int
    y: int
    parent_id: int
    line_id: int = 0

class InkBasedSegmentsHandler(SegmentsHandler):
    def __init__(self, aggressiveness: int = 0, method: str = "hull",
                 retrieve_candidates: Callable[[np.ndarray, np.ndarray], List[CutCandidate]] | None = None,
                 alpha: float = 0.75):
        if retrieve_candidates is not None and not callable(retrieve_candidates):
            raise ValueError("'retrieve_candidates' must be callable.")

        self.aggressiveness = aggressiveness
        self.method = method
        self.alpha = float(alpha)
        self._candidate_retriever = retrieve_candidates

    def retrieve_candidates(self, mask: np.ndarray, background: np.ndarray) -> List[CutCandidate]:
        """Find plausible boundaries independently of the split budget and centrality."""
        if self._candidate_retriever is not None:
            candidates = list(self._candidate_retriever(mask, background))
            width = mask.shape[1]
            for candidate in candidates:
                cut = candidate.position
                if (isinstance(cut, (bool, np.bool_)) or not isinstance(cut, (int, np.integer))
                        or not 0 < cut < width):
                    raise ValueError("Candidate positions must be internal integer boundaries.")
                if not 0 <= candidate.quality <= 1:
                    raise ValueError("Candidate quality must be in [0, 1].")
            return candidates
        return self._retrieve_projection_candidates(mask, background)

    def generate_segments(self, image: Image.Image) -> np.ndarray:
        segments, _ = self.generate_segments_with_parent_ids(image)
        return segments

    def generate_segments_with_parent_ids(self, image: Image.Image) -> Tuple[np.ndarray, Dict[int, int]]:
        """Return ordered ink segments and their original word IDs, without changing the image."""
        with image.convert("RGB") as rgb_image:
            image_bgr = cv2.cvtColor(np.asarray(rgb_image), cv2.COLOR_RGB2BGR)
        foreground = self._estimate_foreground(image_bgr)
        foreground, stats = self._clean_foreground(foreground)
        typical_height = self._estimate_text_height(stats, foreground.shape)
        words = self._group_into_words(foreground, typical_height)
        regions = self._assign_line_ids(self._get_word_regions(words), typical_height)

        min_piece_width = max(2, int(round(MIN_PIECE_WIDTH_FACTOR * typical_height)))
        final_regions = []
        for region in regions:
            final_regions.extend(self._split_word(region, min_piece_width))
        final_regions.sort(key=lambda region: (region.line_id, region.x, region.y, region.parent_id))

        segments = np.zeros(words.shape, dtype=np.int32)
        parent_ids = {}
        for segment_id, region in enumerate(final_regions, start=1):
            height, width = region.mask.shape
            target = segments[region.y:region.y + height, region.x:region.x + width]
            target[region.mask] = segment_id
            parent_ids[segment_id] = region.parent_id
        return segments, parent_ids

    @staticmethod
    def _odd_at_least(value: float, minimum: int) -> int:
        value = max(minimum, int(round(value)))
        return value if value % 2 else value + 1

    def _estimate_foreground(self, image_bgr: np.ndarray) -> np.ndarray:
        kernel = self._odd_at_least(int(min(image_bgr.shape[:2]) * BG_KERNEL_FACTOR), BG_KERNEL_MIN)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        dark_score = cv2.subtract(cv2.medianBlur(gray, kernel), gray).astype(np.float32)

        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        local_background = cv2.medianBlur(lab, kernel)
        chroma_difference = lab[:, :, 1:].astype(np.float32) - local_background[:, :, 1:].astype(np.float32)
        chroma_score = np.sqrt(np.sum(chroma_difference ** 2, axis=2))
        score = dark_score + COLOR_WEIGHT * chroma_score
        score = cv2.normalize(score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, foreground = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return foreground

    @staticmethod
    def _clean_foreground(foreground: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
        x, y, width, height, area = stats.T
        image_height, image_width = foreground.shape
        touches_border = ((x <= BORDER_MARGIN) | (y <= BORDER_MARGIN)
                          | (x + width >= image_width - BORDER_MARGIN)
                          | (y + height >= image_height - BORDER_MARGIN))
        top_horizontal = ((y < TOP_LINE_Y_MAX) & (height <= TOP_LINE_MAX_HEIGHT)
                          & (width >= TOP_LINE_MIN_WIDTH)
                          & (width / np.maximum(height, 1) >= TOP_LINE_MIN_RATIO))
        keep = (area >= MIN_COMPONENT_AREA) & ~touches_border & ~top_horizontal
        keep[0] = False
        # A lookup avoids a full-page scan for every connected component.
        cleaned = (keep[labels].astype(np.uint8) * 255)
        return cleaned, stats[keep]

    @staticmethod
    def _estimate_text_height(stats: np.ndarray, image_shape: Tuple[int, int]) -> float:
        if len(stats) == 0: return 10.0
        image_height, image_width = image_shape
        widths, heights = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
        valid = ((heights >= MIN_COMPONENT_HEIGHT)
                 & (heights <= COMPONENT_MAX_HEIGHT_FACTOR * image_height)
                 & (widths <= COMPONENT_MAX_WIDTH_FACTOR * image_width))
        return max(3.0, float(np.median(heights[valid]))) if np.any(valid) else 10.0

    def _group_into_words(self, foreground: np.ndarray, typical_height: float) -> np.ndarray:
        """Use the legacy word grouping parameters with a fixed grouping strength of 1."""
        binary = (foreground > 0).astype(np.uint8)
        if self.method == "hull":
            proxy = np.zeros_like(binary)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                cv2.drawContours(proxy, [cv2.convexHull(contour)], -1, 1, thickness=cv2.FILLED)
            pad_x = int(round(0.25 * typical_height))
            pad_y = int(round(0.04 * typical_height))
            kernel_size = (2 * pad_x + 1, 2 * pad_y + 1)
        else:
            proxy = binary
            kernel_size = (self._odd_at_least(0.75 * typical_height, 5),
                           self._odd_at_least(0.12 * typical_height, 3))

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        proxy = cv2.dilate(proxy, kernel, iterations=1)
        count_labels, proxy_labels = cv2.connectedComponents(proxy, connectivity=8)
        visible_ids = np.unique(proxy_labels[binary > 0])
        lookup = np.zeros(count_labels, dtype=np.int32)
        lookup[visible_ids] = np.arange(1, len(visible_ids) + 1, dtype=np.int32)
        labels = lookup[proxy_labels]
        labels[binary == 0] = 0
        return labels

    @staticmethod
    def _get_word_regions(words: np.ndarray) -> List[_SegmentRegion]:
        rows, columns = np.nonzero(words)
        if len(rows) == 0: return []
        word_ids = words[rows, columns]
        count_words = int(word_ids.max())
        left = np.full(count_words + 1, words.shape[1], dtype=np.int64)
        top = np.full(count_words + 1, words.shape[0], dtype=np.int64)
        right = np.zeros(count_words + 1, dtype=np.int64)
        bottom = np.zeros(count_words + 1, dtype=np.int64)
        np.minimum.at(left, word_ids, columns)
        np.minimum.at(top, word_ids, rows)
        np.maximum.at(right, word_ids, columns)
        np.maximum.at(bottom, word_ids, rows)

        regions = []
        for word_id in range(1, count_words + 1):
            x, y = int(left[word_id]), int(top[word_id])
            roi = words[y:int(bottom[word_id]) + 1, x:int(right[word_id]) + 1]
            regions.append(_SegmentRegion(roi == word_id, roi == 0, x, y, word_id))
        return regions

    @staticmethod
    def _assign_line_ids(regions: List[_SegmentRegion], typical_height: float) -> List[_SegmentRegion]:
        """Estimate spatial rows once on the words; their children inherit the same row."""
        def center_y(region): return region.y + region.mask.shape[0] / 2

        lines = []
        for region in sorted(regions, key=lambda item: (center_y(item), item.x)):
            matches = []
            for line_id, line in enumerate(lines):
                line_center = float(np.median([center_y(item) for item in line]))
                line_height = float(np.median([item.mask.shape[0] for item in line]))
                tolerance = max(typical_height, min(line_height, region.mask.shape[0])) / 2
                distance = abs(center_y(region) - line_center)
                if distance <= tolerance: matches.append((distance, line_id))
            if matches: lines[min(matches)[1]].append(region)
            else: lines.append([region])

        lines.sort(key=lambda line: float(np.median([center_y(region) for region in line])))
        return [replace(region, line_id=line_id) for line_id, line in enumerate(lines) for region in line]

    def _split_word(self, root: _SegmentRegion, min_piece_width: int) -> List[_SegmentRegion]:
        if self.aggressiveness == 0: return [root]
        segment_ids = count()
        root_id = next(segment_ids)
        leaves, queue = {root_id: root}, []

        def enqueue(segment_id: int) -> None:
            region = leaves[segment_id]
            best_cut = self._get_best_cut(region, min_piece_width)
            if best_cut is None: return
            candidate, score = best_cut
            heappush(queue, (-score, -region.mask.shape[1], region.x, region.y,
                            candidate.position, segment_id))

        enqueue(root_id)
        for step in range(self.aggressiveness):
            if not queue: break
            _, _, _, _, cut, segment_id = heappop(queue)
            region = leaves.pop(segment_id)
            children = (
                self._trim_region(region.mask[:, :cut], region.background[:, :cut], region.x, region.y, region),
                self._trim_region(region.mask[:, cut:], region.background[:, cut:], region.x + cut, region.y, region),
            )
            for child in children:
                child_id = next(segment_ids)
                leaves[child_id] = child
                if step + 1 < self.aggressiveness: enqueue(child_id)
        return list(leaves.values())

    def _get_best_cut(self, region: _SegmentRegion, min_piece_width: int) -> Tuple[CutCandidate, float] | None:
        width = region.mask.shape[1]
        if width < 2 * min_piece_width: return None
        column_areas = region.mask.sum(axis=0, dtype=np.int64)
        cumulative_area = np.cumsum(column_areas)
        occupied_columns = np.flatnonzero(column_areas)
        best_cut, best_key = None, None

        for candidate in self.retrieve_candidates(region.mask, region.background):
            cut = candidate.position
            separation = int(np.searchsorted(occupied_columns, cut))
            if separation == 0 or separation == len(occupied_columns): continue
            left_width = occupied_columns[separation - 1] - occupied_columns[0] + 1
            right_width = occupied_columns[-1] - occupied_columns[separation] + 1
            left_area = int(cumulative_area[cut - 1])
            right_area = int(cumulative_area[-1]) - left_area
            if min(left_width, right_width) < min_piece_width: continue
            if min(left_area, right_area) < MIN_COMPONENT_AREA: continue

            centrality = 1.0 - abs(2.0 * cut / width - 1.0)
            score = self.alpha * candidate.quality + (1.0 - self.alpha) * centrality
            key = (score, centrality, -cut)
            if best_key is None or key > best_key:
                best_cut, best_key = (candidate, float(score)), key
        return best_cut

    @staticmethod
    def _trim_region(mask: np.ndarray, background: np.ndarray, x: int, y: int,
                     parent: _SegmentRegion) -> _SegmentRegion:
        rows, columns = np.nonzero(mask)
        top, bottom = int(rows.min()), int(rows.max()) + 1
        left, right = int(columns.min()), int(columns.max()) + 1
        return _SegmentRegion(mask[top:bottom, left:right], background[top:bottom, left:right],
                              x + left, y + top, parent.parent_id, parent.line_id)

    @classmethod
    def _retrieve_projection_candidates(cls, mask: np.ndarray, background: np.ndarray) -> List[CutCandidate]:
        """Score valleys by boundary occupancy, relative depth and width at half depth.

        Absolute density and dimensionless ratios keep qualities comparable
        between children; no per-segment min/max normalization is applied.
        """
        height, width = mask.shape
        if height == 0 or width < 3 or not np.any(mask): return []

        raw_density, profile, observed = cls._get_boundary_profiles(mask, background)
        context = max(1, int(round(VALLEY_CONTEXT_FACTOR * height)))
        width_reference = max(1.0, VALLEY_WIDTH_FACTOR * height)
        qualities = np.zeros(width - 1, dtype=np.float64)

        for start, stop, shoulder in cls._get_valley_ranges(profile, observed, context):
            relative_depth = np.clip((shoulder - profile[start:stop]) / shoulder, 0, 1)
            occupancy_quality = np.clip(1.0 - raw_density[start:stop] / VALLEY_THRESHOLD, 0, 1)
            width_quality = min(1.0, (stop - start) / width_reference)
            # Width is a bonus: a narrow but evident separation remains eligible.
            quality = occupancy_quality * relative_depth * (0.5 + 0.5 * width_quality)
            quality[relative_depth < MIN_VALLEY_DEPTH] = 0
            qualities[start:stop] = np.maximum(qualities[start:stop], quality)

        # Keep alternative positions in a valley for the later centrality ranking.
        return [CutCandidate(int(index) + 1, float(qualities[index]))
                for index in np.flatnonzero(qualities > 0)]

    @classmethod
    def _get_boundary_profiles(cls, mask: np.ndarray, background: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Measure both columns adjacent to each cut; excluded pixels carry no weight."""
        height, width = mask.shape
        window = min(cls._odd_at_least(PROJECTION_WINDOW_FACTOR * height, 3),
                     width if width % 2 else width - 1)

        def smooth(values):
            return np.convolve(np.pad(values, (window // 2, window // 2), mode="edge"),
                               np.ones(window) / window, mode="valid")

        ink = mask.sum(axis=0, dtype=np.float64)
        available = (mask | background).sum(axis=0, dtype=np.float64)
        raw_available = available[:-1] + available[1:]
        raw_density = np.divide(ink[:-1] + ink[1:], raw_available,
                                out=np.full(width - 1, np.inf), where=raw_available > 0)
        smooth_ink, smooth_available = smooth(ink), smooth(available)
        boundary_available = smooth_available[:-1] + smooth_available[1:]
        profile = np.divide(smooth_ink[:-1] + smooth_ink[1:], boundary_available,
                            out=np.full(width - 1, np.inf), where=boundary_available > 0)
        # Entirely excluded columns cannot establish evidence for a separation.
        observed = (available[:-1] > 0) & (available[1:] > 0)
        return raw_density, profile, observed

    @staticmethod
    def _get_valley_ranges(profile: np.ndarray, observed: np.ndarray, context: int) -> List[Tuple[int, int, float]]:
        """Find two-sided minima without crossing columns belonging only to other segments."""
        edges = np.diff(np.pad(observed.astype(np.int8), (1, 1)))
        block_starts, block_stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        valleys = []

        for block_start, block_stop in zip(block_starts, block_stops):
            values = profile[block_start:block_stop]
            changes = np.flatnonzero(~np.isclose(values[:-1], values[1:], rtol=0, atol=1e-12)) + 1
            bounds = np.concatenate(([0], changes, [len(values)])) + block_start
            for start, stop in zip(bounds[:-1], bounds[1:]):
                if start == block_start or stop == block_stop: continue
                floor = float(profile[start])
                if profile[start - 1] <= floor or profile[stop] <= floor: continue

                left_limit = max(int(block_start), int(start) - context)
                right_limit = min(int(block_stop), int(stop) + context)
                shoulder = min(float(profile[left_limit:start].max()), float(profile[stop:right_limit].max()))
                if shoulder <= 0 or (shoulder - floor) / shoulder < MIN_VALLEY_DEPTH: continue

                half_depth = floor + (shoulder - floor) / 2
                valley_start, valley_stop = int(start), int(stop)
                while valley_start > left_limit and profile[valley_start - 1] <= half_depth:
                    valley_start -= 1
                while valley_stop < right_limit and profile[valley_stop] <= half_depth:
                    valley_stop += 1
                valleys.append((valley_start, valley_stop, shoulder))
        return valleys
