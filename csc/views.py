"""Batch-shared AugMix. Preserve the sequence of NumPy and CUDA RNG draws."""

import numpy as np
import torch
import torchvision.transforms.functional as TF


def int_parameter(level, maxval):
    return int(level * maxval / 10)


def float_parameter(level, maxval):
    return float(level) * maxval / 10.0


def apply_op(image, op, level):
    if op == "autocontrast":
        return TF.autocontrast(image)
    elif op == "equalize":
        return TF.equalize(image)
    elif op == "posterize":
        return TF.posterize(image, 8 - int_parameter(level, 4))
    elif op == "rotate":
        degrees = float_parameter(level, 30)
        if np.random.random() > 0.5:
            degrees = -degrees
        return TF.rotate(image, degrees)
    elif op == "solarize":
        return TF.solarize(image, float_parameter(level, 255.0))
    elif op == "shear_x":
        degrees = float_parameter(level, 30)
        if np.random.random() > 0.5:
            degrees = -degrees
        return TF.affine(
            image, angle=0, translate=[0, 0], scale=1.0, shear=[degrees, 0]
        )
    elif op == "shear_y":
        degrees = float_parameter(level, 30)
        if np.random.random() > 0.5:
            degrees = -degrees
        return TF.affine(
            image, angle=0, translate=[0, 0], scale=1.0, shear=[0, degrees]
        )
    elif op == "translate_x":
        pixels = float_parameter(level, image.shape[-1] / 3)
        if np.random.random() > 0.5:
            pixels = -pixels
        return TF.affine(image, angle=0, translate=[pixels, 0], scale=1.0, shear=[0, 0])
    elif op == "translate_y":
        pixels = float_parameter(level, image.shape[-2] / 3)
        if np.random.random() > 0.5:
            pixels = -pixels
        return TF.affine(image, angle=0, translate=[0, pixels], scale=1.0, shear=[0, 0])
    elif op == "color":
        return TF.adjust_saturation(image, float_parameter(level, 1.8) + 0.1)
    elif op == "contrast":
        return TF.adjust_contrast(image, float_parameter(level, 1.8) + 0.1)
    elif op == "brightness":
        return TF.adjust_brightness(image, float_parameter(level, 1.8) + 0.1)
    elif op == "sharpness":
        return TF.adjust_sharpness(image, float_parameter(level, 1.8) + 0.1)
    return image


AUGMENTATIONS = [
    "autocontrast",
    "equalize",
    "posterize",
    "rotate",
    "solarize",
    "shear_x",
    "shear_y",
    "translate_x",
    "translate_y",
    "color",
    "contrast",
    "brightness",
    "sharpness",
]


def augmix_one(x, width=3, depth=-1, alpha=1.0):

    x_uint8 = (x * 255).clamp(0, 255).to(dtype=torch.uint8)

    ws = np.float32(np.random.dirichlet([alpha] * width))
    m = np.float32(np.random.beta(alpha, alpha))

    mix = torch.zeros_like(x)

    for i in range(width):
        image_aug = x_uint8.clone()
        d = depth if depth > 0 else np.random.randint(1, 4)
        for _ in range(d):
            op = np.random.choice(AUGMENTATIONS)
            level = np.random.uniform(0.1, 10)
            image_aug = apply_op(image_aug, op, level)

        mix += ws[i] * (image_aug.to(dtype=x.dtype) / 255.0)

    return (1 - m) * x + m * mix


def rtpt_make_views(x, nviews: int, sigma: float):
    """
    x: [B,3,H,W] in [0,1]
    Returns nviews AugMix-ed views.
    """
    if nviews <= 1:
        return [x]
    views = []

    for _ in range(nviews):
        view = augmix_one(x)
        if sigma > 0:
            view = view + (sigma / 255.0) * torch.randn_like(view)
            view = view.clamp(0, 1)
        views.append(view)
    return views
