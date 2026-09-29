# Training augmentation parameters for the v2 pipeline.
TRAIN_TRANSFORM_PRESETS = {
    "v3": {
        "randaffine": {"degrees": (-2.0, 2.0), "translate": (0.02, 0.02), "scale": (0.97, 1.03), "shear": 0},
        "randaffine_p": 0.8,
        "cjitter": {"brightness": (0.85, 1.15), "contrast": (0.80, 1.20), "saturation": (0.70, 1.10), "hue": 0},
        "cjitter_p": 0.65,
        "gray_p": 0.25,
        "gaussian_blur": {"kernel_size": 3, "sigma": (0.2, 0.6)},
        "blur_p": 0.10,
        "rand_eras": {"p": 0.12, "scale": (0.005, 0.02), "ratio": (0.5, 2.0)},
        "gaussian_noise": {"mean": 0.0, "sigma": 0.006},
        "gn_p": 0.15
    },
    "v4": {
        "randaffine": {"degrees": (-2.0, 2.0), "translate": None, "scale": None, "shear": None},
        "randaffine_p": 0.70,
        "randresizedcrop": {"scale": (0.88, 1.00), "ratio": (1.00, 1.00)},
        "randresizedcrop_p": 0.75,
        "cjitter": {"brightness": (0.85, 1.15), "contrast": (0.78, 1.22), "saturation": (0.70, 1.10), "hue": 0},
        "cjitter_p": 0.60,
        "gray_p": 0.20,
        "gaussian_blur": {"kernel_size": 3,"sigma": (0.2, 0.7)},
        "blur_p": 0.12,
        "rand_eras": {"p": 0.18, "scale": (0.005, 0.03), "ratio": (0.5, 2.0)},
        "gaussian_noise": {"mean": 0.0, "sigma": 0.006},
        "gn_p": 0.15,
    }
}