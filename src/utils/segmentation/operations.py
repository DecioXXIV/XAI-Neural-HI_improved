import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List
from tqdm import tqdm
from datetime import datetime

from src.utils.constants import DATA_ROOT, SEGMENTATIONS_ROOT
from src.utils.logger import Logger
from src.utils.metadata.metadata_handler import MetadataHandler
from src.utils.models.model_utils import setup_device
from src.utils.segmentation.instance_binarizer import InstanceBinarizer
from src.utils.segmentation.line_detector import LineDetector
from src.utils.segmentation.lm_studio_service import LMStudioService
from src.utils.segmentation.medusa_transcriber import MedusaTranscriber
from src.utils.segmentation.square_patches_segments_handler import SquarePatchesSegmentsHandler
from src.utils.segmentation.word_semantic_segments_handler import WordSemanticSegmentsHandler

def segmentation_already_performed(dataset: str, segmentation_type: str, segments_dim: int | str, logger: Logger) -> bool:
    seg_metadata_path = os.path.join(SEGMENTATIONS_ROOT, "segmentation-metadata.json")
    seg_metadata = MetadataHandler(seg_metadata_path).load_metadata()
    
    seg_entry = f"{segmentation_type}_{segments_dim}"
    if seg_entry in seg_metadata.get(dataset, {}):
        logger.info(f"Segmentation '{seg_entry}' already completed for dataset '{dataset}'.")
        return True
    else: return False

def retrieve_instances_for_segmentation_process(dataset: str) -> List[str]:
    dataset_root = os.path.abspath(os.path.join(DATA_ROOT, dataset))
    instance_paths = []
    
    classes = os.listdir(dataset_root)
    for cls in classes:
        cls_dir = os.path.join(dataset_root, cls)
        splits = os.listdir(cls_dir)
        for split in splits:
            instances = os.listdir(os.path.join(cls_dir, split))
            for inst in instances:
                instance_paths.append(os.path.join(cls_dir, split, inst))

    return sorted(instance_paths)

def binarize_instances(instance_paths: List[str]) -> List[str]:
    binarizer = InstanceBinarizer()
    binarization_paths = [None] * len(instance_paths)
    
    with ThreadPoolExecutor() as executor:
        futures = {
            executor.submit(binarizer.binarize, path): index for index, path in enumerate(instance_paths)
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Binarizing Pages", unit="page", dynamic_ncols=True):
            binarization_paths[futures[future]] = future.result()

    return binarization_paths

def detect_lines(binarization_paths: List[str]):
    pending_paths = [
        path for path in binarization_paths
        if not os.path.exists(os.path.join(os.path.dirname(path), "lines.json"))
    ]
    
    if pending_paths:
        device = setup_device()
        line_detector = LineDetector(device)
        for binarization_path in tqdm(pending_paths, desc="Detecting Lines", unit="page", dynamic_ncols=True):
            line_detector.detect(binarization_path)

def transcribe_pages(instance_paths: List[str], binarization_paths: List[str]):
    pending_pages = [
        (instance_path, binarization_path)
        for instance_path, binarization_path in zip(instance_paths, binarization_paths, strict=True)
        if not os.path.exists(
            os.path.join(os.path.dirname(binarization_path), "transcription.json")
            )
    ]
    
    if pending_pages:
        with LMStudioService() as model_id:
            transcriber = MedusaTranscriber()
            transcriber.model = model_id
            
            pages = zip(instance_paths, binarization_paths)
            for instance_path, binarization_path in tqdm(pages, total=len(instance_paths), desc="Transcribing Pages", unit="page", dynamic_ncols=True):
                transcriber.transcribe(instance_path, binarization_path)

def execute_word_semantic_segmentation(instance_paths: List[str]):
    segmenter = WordSemanticSegmentsHandler()

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(segmenter.generate_segments, path) for path in instance_paths]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Segmenting Words", unit="page", dynamic_ncols=True):
            future.result()

def execute_sq_patches_segmentation(instance_paths: List[str], segments_dim: int):
    segmenter = SquarePatchesSegmentsHandler(segments_dim)

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(segmenter.generate_segments, path) for path in instance_paths]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Segmenting Square Patches", unit="page", dynamic_ncols=True):
            future.result()

def update_segmentation_metadata(dataset: str, segmentation_type: str, segments_dim: int | str):
    seg_metadata_path = os.path.join(SEGMENTATIONS_ROOT, "segmentation-metadata.json")
    seg_mh = MetadataHandler(seg_metadata_path)
    seg_metadata = seg_mh.load_metadata()
    
    seg_entry = f"{segmentation_type}_{segments_dim}"
    seg_metadata.setdefault(dataset, {})[seg_entry] = datetime.now().isoformat()
    seg_mh.save_metadata(seg_metadata)
