CLASSIFIERS = ["ResNet18", "SwinTiny", "SwinSmall"]

METRICS = ["loss", "accuracy", "macrof1", "weightedf1"]
OPTIMIZERS = ["SGD", "Adam", "AdamW"]
LR_SCHEDULERS = ["CosineAnnealingLR"]
FT_MODES = ["frozen", "full"]
TRAIN_TRANSFORMS = ["v3", "v4"]

EXPLAINERS = ["Occlusion", "Lime", "GLimeBinomial"]
SEGMENTATIONS = ["sq_patches", "ink_based"]
SQ_PATCHES_BASE_DIMS = (128,)
INK_SEG_GROUPING_METHODS = ["hull", "dilation"]