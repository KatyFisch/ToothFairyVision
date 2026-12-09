"""Tests for toothfairyvision.transforms."""

import torch

from toothfairyvision.transforms import CLAHE, RandomBrightnessContrast, RandomHorizontalFlip, build_transforms


def make_sample():
    image = torch.zeros(3, 10, 20)
    image[:, :, :5] = 1.0  # bright stripe on the left
    target = {"boxes": torch.tensor([[2.0, 1.0, 6.0, 4.0]]), "labels": torch.tensor([3])}
    return image, target


def test_flip_moves_pixels_and_boxes_together():
    image, target = make_sample()
    flipped, new_target = RandomHorizontalFlip(p=1.0)(image, target)
    # The bright stripe is now on the right.
    assert flipped[0, 0, -1] == 1.0 and flipped[0, 0, 0] == 0.0
    # Width 20: x from [2, 6] becomes [20 - 6, 20 - 2] = [14, 18]; y unchanged.
    assert new_target["boxes"].tolist() == [[14.0, 1.0, 18.0, 4.0]]
    # The original target must not be modified in place.
    assert target["boxes"].tolist() == [[2.0, 1.0, 6.0, 4.0]]


def test_flip_twice_is_identity():
    image, target = make_sample()
    flip = RandomHorizontalFlip(p=1.0)
    image2, target2 = flip(*flip(image, target))
    assert torch.equal(image2, image)
    assert torch.equal(target2["boxes"], target["boxes"])


def test_brightness_contrast_keeps_range_and_boxes():
    image, target = make_sample()
    out, new_target = RandomBrightnessContrast(brightness_limit=0.5, contrast_limit=0.5, p=1.0)(image, target)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert torch.equal(new_target["boxes"], target["boxes"])


def test_clahe_keeps_shape_and_three_identical_channels():
    image = torch.rand(1, 32, 64).expand(3, -1, -1)
    out, _ = CLAHE()(image, {})
    assert out.shape == image.shape
    assert torch.equal(out[0], out[1]) and torch.equal(out[1], out[2])


def test_eval_pipeline_has_no_random_steps():
    assert build_transforms(train=False, augment={"clahe": False}) is None
    assert build_transforms(train=True) is not None
