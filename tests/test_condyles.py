"""
Tests for the condyle model's data and heatmap code.

Most landmark bugs are coordinate bugs (a flip or resize mapped the wrong way, a
half-pixel shift), and they do not crash: the model just trains on wrong targets.
These tests check that every step is exactly invertible and that a point drawn on
an image ends up where the target says it is.
"""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from toothfairyvision.condyle_data import CondyleDataset, Crop, base_box, crop_resize, make_crop
from toothfairyvision.condyle_model import (
    CondyleSimpleBaseline,
    CondyleUNet,
    build_model,
    decode_heatmaps,
    make_target_heatmaps,
)

AUGMENT = {"shift_x": 0.03, "shift_y": 0.05, "scale": 0.1, "intensity_p": 0.0,
           "brightness": 0.1, "contrast": 0.2, "gamma": 0.2}


@pytest.mark.parametrize("flip", [False, True])
def test_crop_coordinates_roundtrip(flip):
    crop = Crop((100.0, 50.0, 400.0, 350.0), size=64, flip=flip)
    u, v = crop.to_crop(130.0, 200.0)
    assert crop.from_crop(u, v) == pytest.approx((130.0, 200.0))
    # Mirroring: a point near the left edge of the box ends up near the right edge of the crop.
    assert (u > 32) == flip


def test_crop_resize_reaches_outside_with_black():
    image = Image.new("L", (100, 100), 255)
    out = crop_resize(image, (-50.0, 0.0, 50.0, 100.0), (10, 10))
    pixels = np.asarray(out)
    assert pixels[:, :4].max() == 0 and pixels[:, 6:].min() == 255  # left half outside the image


def bright_dot_image(width, height, x, y):
    """A black image with one bright 5x5 dot centred on the pixel containing (x, y)."""
    array = np.zeros((height, width), dtype=np.uint8)
    xi, yi = int(x), int(y)
    array[yi - 2 : yi + 3, xi - 2 : xi + 3] = 255
    return Image.fromarray(array)


@pytest.mark.parametrize("landmark", ["condyle_right", "condyle_left"])
def test_point_lands_on_the_dot_in_the_crop(landmark):
    """Draw a dot at the label, make the crop, and check the dot is where to_crop says."""
    w, h = 1000, 500
    x = 120.5 if landmark == "condyle_right" else 880.5
    y = 150.5
    tensor, crop = make_crop(bright_dot_image(w, h, x, y), landmark, size=256)
    grey = tensor[0]
    v_found, u_found = np.unravel_index(int(grey.argmax()), grey.shape)
    u, v = crop.to_crop(x, y)
    assert abs((u_found + 0.5) - u) <= 2 and abs((v_found + 0.5) - v) <= 2


@pytest.mark.parametrize("stride", [1, 4])  # U-Net and Simple Baseline
def test_heatmap_encode_decode_roundtrip(stride):
    # Points away from the heatmap border (a blob cut off by the border is decoded with a
    # small bias; the crops are chosen so that condyles never sit at their edge).
    points = torch.tensor([[100.3, 57.8], [30.0, 201.9]])
    heatmaps = make_target_heatmaps(points, heatmap_size=256 // stride, sigma_px=8.0, stride=stride)
    assert heatmaps.shape == (2, 256 // stride, 256 // stride)
    decoded, confidence = decode_heatmaps(heatmaps, stride)
    assert torch.allclose(decoded, points, atol=0.5)  # sub-pixel accurate (crop pixels)
    assert torch.all(confidence > 0.8)


@pytest.mark.parametrize("architecture, cls", [("unet", CondyleUNet), ("simple_baseline", CondyleSimpleBaseline)])
def test_network_output_shape(architecture, cls):
    model = build_model({"architecture": architecture}, pretrained=False).eval()
    assert isinstance(model, cls)
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 128, 128))
    size = 128 // model.stride  # U-Net: full size, Simple Baseline: 1/4
    assert out.shape == (2, size, size)


def test_old_checkpoints_are_simple_baselines():
    # Checkpoints saved before the U-Net have no "architecture" entry in their config.
    assert isinstance(build_model({}, pretrained=False), CondyleSimpleBaseline)


def test_dataset_targets_follow_the_augmented_crop(tmp_path):
    """With random shifts/zooms, the returned target must still sit on the drawn dot."""
    w, h = 1000, 500
    labels = [("OPG_0001.jpg", "condyle_right", 120.5, 150.5), ("OPG_0001.jpg", "condyle_left", 880.5, 160.5)]
    dots = [np.asarray(bright_dot_image(w, h, x, y)) for _, _, x, y in labels]
    image = np.maximum(*dots)  # one image with both dots
    Image.fromarray(image).save(tmp_path / "OPG_0001.jpg", quality=100)
    samples = pd.DataFrame(labels, columns=["image", "landmark", "x", "y"])

    dataset = CondyleDataset(samples, tmp_path, size=128, train=True, augment=AUGMENT)
    for _ in range(5):  # several random crops
        for i in range(2):
            tensor, target, _ = dataset[i]
            grey = tensor[0]
            v_found, u_found = np.unravel_index(int(grey.argmax()), grey.shape)
            assert abs((u_found + 0.5) - target[0].item()) <= 2
            assert abs((v_found + 0.5) - target[1].item()) <= 2
    assert base_box("condyle_left", w, h)[0] == pytest.approx(700)


def test_app_condyle_locator(tmp_path):
    # The web app's CondyleLocator loads a checkpoint and returns one point per condyle,
    # inside the matching upper corner of the image. An untrained tiny network is enough
    # to check the plumbing (crop -> heatmap -> point in image pixels).
    pytest.importorskip("fastapi")
    from PIL import Image

    from toothfairyvision.app.server import CondyleLocator
    from toothfairyvision.condyle_model import save_condyle_checkpoint

    config = {"model": {"architecture": "unet", "input_size": 64}}
    path = tmp_path / "condyles.pth"
    save_condyle_checkpoint(path, build_model(config["model"], pretrained=False), config)

    locator = CondyleLocator(path, torch.device("cpu"))
    points = locator.predict(Image.new("RGB", (400, 200)))
    assert [p["side"] for p in points] == ["R", "L"]
    right, left = points
    assert 0 <= right["x"] <= 0.30 * 400 and 0.70 * 400 <= left["x"] <= 400  # each in its own crop
    assert all(0 <= p["y"] <= 0.65 * 200 for p in points)
