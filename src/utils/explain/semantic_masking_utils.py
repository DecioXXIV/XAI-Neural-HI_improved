import cv2
import numpy as np
from typing import Dict, Iterable, List, Tuple

MASK_DILATION_RADIUS = 1
LOCAL_BACKGROUND_INITIAL_PADDING = 2
LOCAL_BACKGROUND_EXPANSION_STEP = 4
LOCAL_BACKGROUND_MAX_EXPANSIONS = 5
LOCAL_BACKGROUND_MIN_PIXELS = 16

def _normalise_segment_ids(segment_ids: Iterable[int]) -> List[int]:
    return list(dict.fromkeys(int(segment_id) for segment_id in segment_ids if int(segment_id) != 0))

def _get_segment_bboxes(segments: np.ndarray) -> Dict[int, Tuple[int, int, int, int]]:
    """Retrieve all foreground bounding boxes without scanning the crop for each ID."""
    rows, columns = np.nonzero(segments)
    if len(rows) == 0: return {}
    ids, inverse = np.unique(segments[rows, columns], return_inverse=True)
    left = np.full(len(ids), segments.shape[1], dtype=np.int64)
    top = np.full(len(ids), segments.shape[0], dtype=np.int64)
    right, bottom = np.zeros(len(ids), dtype=np.int64), np.zeros(len(ids), dtype=np.int64)
    np.minimum.at(left, inverse, columns)
    np.minimum.at(top, inverse, rows)
    np.maximum.at(right, inverse, columns)
    np.maximum.at(bottom, inverse, rows)
    return {int(segment_id): (int(left[index]), int(top[index]), int(right[index]), int(bottom[index]))
            for index, segment_id in enumerate(ids)}

def _median_rgb(pixels: np.ndarray, dtype: np.dtype) -> np.ndarray:
    color = np.median(pixels, axis=0)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(color), info.min, info.max).astype(dtype)
    return color.astype(dtype)

def _fallback_background_color(image_rgb: np.ndarray, segments: np.ndarray) -> np.ndarray:
    pixels = image_rgb[segments == 0]
    if pixels.size == 0: pixels = image_rgb.reshape(-1, image_rgb.shape[2])
    return _median_rgb(pixels, image_rgb.dtype)

def estimate_background_color_from_bbox(image_rgb: np.ndarray, segments: np.ndarray,
                                        left: int, top: int, right: int, bottom: int,
                                        initial_padding: int = LOCAL_BACKGROUND_INITIAL_PADDING,
                                        expansion_step: int = LOCAL_BACKGROUND_EXPANSION_STEP,
                                        max_expansions: int = LOCAL_BACKGROUND_MAX_EXPANSIONS,
                                        min_pixels: int = LOCAL_BACKGROUND_MIN_PIXELS) -> np.ndarray:
    """Estimate the legacy erase colour around an inclusive segment bounding box."""
    height, width = segments.shape
    left, top = max(0, int(left)), max(0, int(top))
    right, bottom = min(width - 1, int(right)), min(height - 1, int(bottom))
    if left > right or top > bottom: return _fallback_background_color(image_rgb, segments)

    for expansion in range(max_expansions + 1):
        padding = int(initial_padding) + expansion * int(expansion_step)
        x0, y0 = max(0, left - padding), max(0, top - padding)
        x1, y1 = min(width, right + padding + 1), min(height, bottom + padding + 1)
        roi = image_rgb[y0:y1, x0:x1]
        pixels = roi[segments[y0:y1, x0:x1] == 0]
        if len(pixels) >= min_pixels: return _median_rgb(pixels, image_rgb.dtype)
    return _fallback_background_color(image_rgb, segments)

def build_ink_replacement_mask_in_bbox(segments: np.ndarray, segment_id: int,
                                      left: int, top: int, right: int, bottom: int,
                                      dilation_radius: int = MASK_DILATION_RADIUS) -> Tuple[Tuple[int, int, int, int], np.ndarray]:
    """Dilate selected ink only into background, keeping other segments intact."""
    height, width = segments.shape
    padding = max(0, int(dilation_radius))
    x0, y0 = max(0, int(left) - padding), max(0, int(top) - padding)
    x1, y1 = min(width - 1, int(right) + padding), min(height - 1, int(bottom) + padding)
    if int(segment_id) == 0 or x0 > x1 or y0 > y1:
        return (x0, y0, x1, y1), np.zeros((0, 0), dtype=bool)
    roi = segments[y0:y1 + 1, x0:x1 + 1]
    target_mask = roi == int(segment_id)
    if padding <= 0 or not np.any(target_mask): return (x0, y0, x1, y1), target_mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * padding + 1, 2 * padding + 1))
    dilated = cv2.dilate(target_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    return (x0, y0, x1, y1), target_mask | (dilated & (roi == 0))

def build_semantic_masking_cache(image_rgb: np.ndarray, segments: np.ndarray, segment_ids: Iterable[int],
                                 dilation_radius: int = MASK_DILATION_RADIUS) -> Dict[int, dict]:
    """Build replacement masks and colours for selected IDs, with 0 reserved for background."""
    bboxes = _get_segment_bboxes(segments)
    cache = {}
    for segment_id in _normalise_segment_ids(segment_ids):
        bbox = bboxes.get(segment_id)
        if bbox is None: continue
        left, top, right, bottom = bbox
        roi, mask = build_ink_replacement_mask_in_bbox(segments, segment_id, *bbox, dilation_radius=dilation_radius)
        color = estimate_background_color_from_bbox(image_rgb, segments, left, top, right, bottom)
        cache[segment_id] = {"bbox": bbox, "roi": roi, "replacement_mask": mask, "replacement_color": color}
    return cache

def mask_semantic_segments_from_cache(target_rgb: np.ndarray, segment_ids: Iterable[int],
                                       masking_cache: Dict[int, dict]) -> np.ndarray:
    """Apply the cached masks and colours in place to a copy of the source image."""
    for segment_id in sorted(_normalise_segment_ids(segment_ids)):
        data = masking_cache.get(segment_id)
        if data is None: continue
        left, top, right, bottom = data["roi"]
        target = target_rgb[top:bottom + 1, left:right + 1]
        target[data["replacement_mask"]] = data["replacement_color"]
    return target_rgb
