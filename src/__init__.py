CLASSIFIERS = ["ResNet18", "SwinTiny", "SwinSmall"]

METRICS = ["loss", "accuracy", "macrof1", "weightedf1"]
OPTIMIZERS = ["SGD", "Adam", "AdamW"]
LR_SCHEDULERS = ["CosineAnnealingLR"]
FT_MODES = ["frozen", "full"]
TRAIN_TRANSFORMS = ["v3", "v4"]