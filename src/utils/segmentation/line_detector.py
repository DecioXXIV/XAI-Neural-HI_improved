import json, os
import torch, cv2
import numpy as np
from typing import Dict, Any, Tuple
from PIL import Image
from kraken.configs import SegmentationInferenceConfig
from kraken.tasks import SegmentationTaskModel
from kraken.ketos.util import to_ptl_device

NUM_THREADS = 1

class LineDetector:
    def __init__(self, device: str | torch.device):
        self.device = device
        
        kraken_device = str(device)
        if kraken_device == "cuda": kraken_device = "cuda:0"
        
        # accelerator, devices = to_ptl_device(device)
        accelerator, devices = to_ptl_device(kraken_device)
        self.config = SegmentationInferenceConfig(accelerator=accelerator, device=devices, num_threads=NUM_THREADS)
        torch.set_num_threads(NUM_THREADS)
        self.model = SegmentationTaskModel.load_model()

    def _points(self, value, minimum: int) -> np.ndarray | None:
        try: points = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError): return None
        
        if (
            points.ndim != 2 
            or points.shape[1] != 2
            or len(points) < minimum 
            or not np.isfinite(points).all()
            ):
            return None
        
        return points
    
    def _line_geometry(self, line_id: int, line, width: int, height: int) -> Dict[str, Any]:
        baseline = self._points(getattr(line, "baseline", None), 2)
        record = {
            "line": line_id,
            "baseline": baseline.astype(int).tolist() if baseline is not None else [],
            "boundary": [],
        }
        boundary = getattr(line, "boundary", None)
        if boundary is None:
            return {**record, "status": "missing_boundary"}
        polygon = self._points(boundary, 3)
        if polygon is None:
            return {**record, "status": "invalid_boundary"}

        x, y = polygon.T
        if (x.max() < 0 or x.min() > width - 1
                or y.max() < 0 or y.min() > height - 1):
            return {**record, "status": "outside_image"}

        points = np.rint(np.clip(polygon, 0, (width - 1, height - 1))).astype(np.int32)
        if abs(cv2.contourArea(points)) < 1:
            return {**record, "status": "empty_boundary"}
        return {**record, "status": "ok", "boundary": points.tolist()}
    
    def _create_line_detections_as_image(self, result: Dict[str, Any], binarization: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        height, width = binarization.shape
        colorized = np.zeros((height, width, 3), dtype=np.uint8)
        line_pixels = np.zeros((height, width), dtype=np.uint8)
        foreground = binarization > 0
        
        if len(result["lines"]) > 0xFFFFFF:
            raise ValueError("Too many lines to assign a unique RGB color to each line.")
        
        for record in result["lines"]:
            if record["status"] != "ok": continue
            polygon = np.asarray(record["boundary"], dtype=np.int32)
            x, y, roi_width, roi_height = cv2.boundingRect(polygon)
            mask = np.zeros((roi_height, roi_width), dtype=np.uint8)
            cv2.fillPoly(mask, [polygon - (x, y)], 1)
            region = np.s_[y:y + roi_height, x:x + roi_width]
            selected = (mask != 0) & foreground[region] & (line_pixels[region] == 0)
            color_code = ((record["line"] + 1) * 0x9E3779) & 0xFFFFFF
            color = ((color_code >> 16) & 255, (color_code >> 8) & 255, color_code & 255)
            colorized[region][selected] = color
            line_pixels[region][selected] = 255
        
        return colorized, line_pixels

    def detect(self, binarization_path: str):
        output_dir = os.path.dirname(binarization_path)
        lines_filepath = os.path.join(output_dir, "lines.json")
        
        with np.load(binarization_path, allow_pickle=False) as archive: binarization = archive["binarization"]
        
        height, width = binarization.shape
        with Image.fromarray(255 - binarization).convert("RGB") as image:
            lines = self.model.predict(image, self.config).lines
            
        result = {
            "lines": [self._line_geometry(line_id, line, width, height) for line_id, line in enumerate(lines)]
        }
        
        colorized, line_pixels = self._create_line_detections_as_image(result, binarization)
        Image.fromarray(colorized).save(os.path.join(output_dir, "lines_colorized.png"))
        Image.fromarray(line_pixels).save(os.path.join(output_dir, "lines_bn.png"))
        with open(lines_filepath, "w", encoding="utf-8") as file: json.dump(result, file, indent=4)
