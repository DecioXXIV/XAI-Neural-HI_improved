import os, cv2
import numpy as np
from PIL import Image

from src.utils.constants import DATA_ROOT, SEGMENTATIONS_ROOT

BG_KERNEL_MULT_FACTOR = 0.045
BG_KERNEL_MIN = 31
THRESHOLD_SCALE = 1.0
COLOR_WEIGHT = 0.25
SATURATION_WEIGHT = 0.0

MIN_AREA = 4
REMOVE_TOP_HORIZONTAL = True
TOP_LINE_Y_MAX = 60
LONG_HORIZONTAL_MIN_WIDTH = 90
LONG_HORIZONTAL_MAX_HEIGHT = 20
LONG_HORIZONTAL_MIN_RATIO = 10.0
MAX_COMPONENT_AREA_FRACTION = 0.0

class InstanceBinarizer:

    def _estimate_foreground(self, image_rgb: np.ndarray) -> np.ndarray:
        """Background-relative luminance/chromaticity score, normalized + Otsu."""
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        k = int(min(height, width) * BG_KERNEL_MULT_FACTOR)
        k = BG_KERNEL_MIN if k < BG_KERNEL_MIN else (k + 1 if k % 2 == 0 else k)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        background_gray = cv2.medianBlur(gray, k)
        darkness = cv2.subtract(background_gray, gray).astype(np.float32)

        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        background_lab = cv2.medianBlur(lab, k)
        a_diff = lab[:, :, 1].astype(np.float32) - background_lab[:, :, 1].astype(np.float32)
        b_diff = lab[:, :, 2].astype(np.float32) - background_lab[:, :, 2].astype(np.float32)
        chromatic_difference = np.sqrt(a_diff * a_diff + b_diff * b_diff)

        score = darkness + COLOR_WEIGHT * chromatic_difference
        if SATURATION_WEIGHT != 0.0:
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            score += SATURATION_WEIGHT * hsv[:, :, 1].astype(np.float32)

        score_u8 = cv2.normalize(score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        otsu, _ = cv2.threshold(score_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        threshold = float(np.clip(float(otsu) * THRESHOLD_SCALE, 0.0, 255.0))
        return np.where(score_u8 > threshold, 255, 0).astype(np.uint8)
    
    def _clean_components(self, foreground: np.ndarray) -> np.ndarray:
        """Remove small and unwanted components while retaining border components."""
        height, width = foreground.shape

        count, labels, stats, _ = cv2.connectedComponentsWithStats((foreground > 0).astype(np.uint8), connectivity=8)
        y = stats[:, cv2.CC_STAT_TOP]
        w = stats[:, cv2.CC_STAT_WIDTH]
        h = stats[:, cv2.CC_STAT_HEIGHT]
        area = stats[:, cv2.CC_STAT_AREA]

        reject = area < MIN_AREA
        if REMOVE_TOP_HORIZONTAL:
            reject |= (
                (y < TOP_LINE_Y_MAX)
                & (h <= LONG_HORIZONTAL_MAX_HEIGHT)
                & (w >= LONG_HORIZONTAL_MIN_WIDTH)
                & ((w / np.maximum(h, 1)) >= LONG_HORIZONTAL_MIN_RATIO)
            )
        if MAX_COMPONENT_AREA_FRACTION > 0:
            reject |= area > MAX_COMPONENT_AREA_FRACTION * height * width

        keep = (~reject).astype(np.uint8)
        keep[0] = 0
        assert len(keep) == count
        return (keep[labels] * 255).astype(np.uint8)
    
    def _save_binarization(self, binarization: np.ndarray, instance_path: str) -> str:
        relative_path = os.path.relpath(instance_path, DATA_ROOT)
        dataset, cls, split, filename = relative_path.split(os.sep)
        instance_name = os.path.splitext(filename)[0]
        
        output_dir = os.path.join(SEGMENTATIONS_ROOT, dataset, cls, instance_name)
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, "binarization.npz")
        np.savez_compressed(output_path, binarization=binarization)
        return output_path

    def binarize(self, instance_path: str) -> str:
        with Image.open(instance_path) as image: image_rgb = np.asarray(image.convert("RGB"))
        
        foreground = self._estimate_foreground(image_rgb)
        cleaned = self._clean_components(foreground)
        return self._save_binarization(cleaned, instance_path)
