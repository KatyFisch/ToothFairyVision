"""
Data augmentation for panoramic radiographs (OPGs).

Every transform here is a small class with the signature

    __call__(image, target) -> (image, target)

where ``image`` is a float tensor [C, H, W] in [0, 1] and ``target`` is the dict
returned by ``PanoraDentDataset`` (boxes in pixel xyxy). Transforms that change
geometry (the flip) must also update ``target["boxes"]``; photometric ones
(brightness, contrast, CLAHE) only touch the pixels.

Why these augmentations?
* Horizontal flip: an OPG is roughly left/right symmetric, and none of the
  PanoraDent classes depend on the side. (If you ever add FDI tooth numbering,
  a flip turns tooth 36 into tooth 46, so the labels would have to change too.)
* Brightness / contrast: the two hospitals use different devices and export
  settings, so exposure varies a lot between images.
* CLAHE (Contrast Limited Adaptive Histogram Equalisation): a classic X-ray
  preprocessing step that boosts local contrast, e.g. around root tips.
  Applied deterministically (train *and* eval) when enabled, because it is a
  preprocessing choice rather than random noise.

Scale augmentation is *not* done here: Faster R-CNN's built-in transform does
multi-scale training when ``min_size`` is a tuple (see ``models.py``).
"""

import random

import cv2
import numpy as np
import torch


class Compose:
    """Apply a list of transforms one after another."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target

    def __repr__(self):
        return f"Compose({self.transforms})"


class RandomHorizontalFlip:
    """Mirror the image left-right with probability ``p`` and move the boxes with it."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image, target):
        if random.random() < self.p:
            width = image.shape[-1]
            image = image.flip(-1)  # flip along the width axis
            boxes = target["boxes"].clone()
            # A box [x_min, y_min, x_max, y_max] becomes [W - x_max, y_min, W - x_min, y_max]
            boxes[:, [0, 2]] = width - target["boxes"][:, [2, 0]]
            target = {**target, "boxes": boxes}
        return image, target

    def __repr__(self):
        return f"RandomHorizontalFlip(p={self.p})"


class RandomBrightnessContrast:
    """
    Randomly change brightness and contrast with probability ``p``.

    new_pixel = (pixel - mean) * contrast + mean + brightness, clipped to [0, 1].
    ``brightness`` is drawn from [-brightness_limit, +brightness_limit] and
    ``contrast`` from [1 - contrast_limit, 1 + contrast_limit].
    """

    def __init__(self, brightness_limit: float = 0.1, contrast_limit: float = 0.2, p: float = 0.5):
        self.brightness_limit = brightness_limit
        self.contrast_limit = contrast_limit
        self.p = p

    def __call__(self, image, target):
        if random.random() < self.p:
            brightness = random.uniform(-self.brightness_limit, self.brightness_limit)
            contrast = random.uniform(1 - self.contrast_limit, 1 + self.contrast_limit)
            mean = image.mean()
            image = ((image - mean) * contrast + mean + brightness).clamp(0.0, 1.0)
        return image, target

    def __repr__(self):
        return (
            f"RandomBrightnessContrast(brightness_limit={self.brightness_limit}, "
            f"contrast_limit={self.contrast_limit}, p={self.p})"
        )


class CLAHE:
    """
    Apply CLAHE (via OpenCV) to the image.

    OPGs are greyscale stored as 3 identical channels, so we equalise one channel
    and copy it back to all three. ``clip_limit`` controls how strongly contrast is
    boosted; ``tile_grid_size`` is the number of tiles the image is split into.
    """

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: int = 8):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, image, target):
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=(self.tile_grid_size,) * 2)
        grey = (image[0].numpy() * 255).astype(np.uint8)
        equalised = clahe.apply(grey)
        image = torch.from_numpy(equalised).float().div(255.0).expand(3, -1, -1).contiguous()
        return image, target

    def __repr__(self):
        return f"CLAHE(clip_limit={self.clip_limit}, tile_grid_size={self.tile_grid_size})"


def build_transforms(train: bool, augment: dict | None = None):
    """
    Build the transform pipeline from the ``augment`` section of the config.

    Parameters
    ----------
    train : True for the training set (random augmentations on), False for
        validation/test (only deterministic preprocessing such as CLAHE).
    augment : dict like ``{"hflip_p": 0.5, "brightness_limit": 0.1,
        "contrast_limit": 0.2, "brightness_contrast_p": 0.5, "clahe": False}``.
        Missing keys fall back to the defaults below.

    Returns ``None`` when there is nothing to do, so the dataset skips the call.
    """
    augment = augment or {}
    steps = []

    # Deterministic preprocessing (same for train and eval).
    if augment.get("clahe", False):
        steps.append(CLAHE(clip_limit=augment.get("clahe_clip_limit", 2.0)))

    # Random augmentations (training only).
    if train:
        if augment.get("hflip_p", 0.5) > 0:
            steps.append(RandomHorizontalFlip(p=augment.get("hflip_p", 0.5)))
        if augment.get("brightness_contrast_p", 0.5) > 0:
            steps.append(
                RandomBrightnessContrast(
                    brightness_limit=augment.get("brightness_limit", 0.1),
                    contrast_limit=augment.get("contrast_limit", 0.2),
                    p=augment.get("brightness_contrast_p", 0.5),
                )
            )

    return Compose(steps) if steps else None
