from cli.arg_parsers import get_segment_args
from src.utils.segmentation.operations import retrieve_instances_for_segmentation_process, binarize_instances, detect_lines

if __name__ == "__main__":
    DATASET, SEG_TYPE = get_segment_args()
    
    INSTANCE_PATHS = retrieve_instances_for_segmentation_process(DATASET)
    
    # if SEG_TYPE == "semantic_words":
    BINARIZATION_PATHS = binarize_instances(INSTANCE_PATHS)
    detect_lines(BINARIZATION_PATHS)
