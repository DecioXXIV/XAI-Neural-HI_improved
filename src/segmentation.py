from cli.arg_parsers import get_segmentation_args
from src.utils.logger import Logger
from src.utils.segmentation.operations import segmentation_already_performed, retrieve_instances_for_segmentation_process, binarize_instances, detect_lines, transcribe_pages, execute_word_semantic_segmentation, execute_sq_patches_segmentation, update_segmentation_metadata

logger = Logger(__name__)

if __name__ == "__main__":
    DATASET, SEGMENTATION_TYPE, SEGMENTS_DIM = get_segmentation_args()
    
    if not segmentation_already_performed(DATASET, SEGMENTATION_TYPE, SEGMENTS_DIM, logger):

        instance_paths = retrieve_instances_for_segmentation_process(DATASET)
        if SEGMENTATION_TYPE == "semantic":
            binarization_paths = binarize_instances(instance_paths)
            detect_lines(binarization_paths)
            transcribe_pages(instance_paths, binarization_paths)
            execute_word_semantic_segmentation(instance_paths)
        else:
            execute_sq_patches_segmentation(instance_paths, int(SEGMENTS_DIM))
    
        update_segmentation_metadata(DATASET, SEGMENTATION_TYPE, SEGMENTS_DIM)
