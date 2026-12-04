CLASSIFIERS = ["ResNet18", "SwinTiny", "SwinSmall"]

METRICS = ["loss", "accuracy", "macrof1", "weightedf1"]
OPTIMIZERS = ["SGD", "Adam", "AdamW"]
LR_SCHEDULERS = ["CosineAnnealingLR"]
FT_MODES = ["frozen", "full"]
TRAIN_TRANSFORMS = ["v4", "v4_wob"]

EXPLAINERS = ["Occlusion", "Lime", "GLimeBinomial"]
SEGMENTATIONS = ["sqpatches", "semantic"]
SQ_PATCHES_BASE_DIMS = (128,)
