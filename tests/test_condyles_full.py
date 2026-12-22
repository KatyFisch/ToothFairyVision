"""
Tests for the full-image condyle model (condyle_full.py) and the upside-down image fix
(landmarks.ROTATED_180). Small synthetic images, no PanoraDent data needed.
"""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from toothfairyvision import landmarks
from toothfairyvision.condyle_full import (
    FullImageDataset,
    box_to_input,
    decode_full,
    input_to_box,
    prepare_full_image,
)
from toothfairyvision.condyle_model import build_model, make_target_heatmaps
from toothfairyvision.condyle_train import heatmap_loss, shared_heatmap_loss

AUGMENT = {"shift_x": 0.03, "shift_y": 0.05, "scale": 0.1, "flip_p": 0.5,
           "intensity_p": 0.0, "brightness": 0.0, "contrast": 0.0, "gamma": 0.0}


def two_dot_image(path, width, height, right, left):
    """Black image with a bright dot at ``right`` (image left) and a dimmer one at ``left``."""
    array = np.zeros((height, width), dtype=np.uint8)
    for (x, y), value in ((right, 255), (left, 160)):
        array[int(y) - 8 : int(y) + 9, int(x) - 8 : int(x) + 9] = value  # 17 px: still visible when shrunk
    Image.fromarray(array).save(path, quality=100)


def test_prediction_input_is_exactly_the_validation_input(tmp_path):
    """The app and the hints (prepare_full_image) see exactly what validation sees."""
    noise = np.random.default_rng(0).integers(0, 256, (500, 1000), dtype=np.uint8)
    Image.fromarray(noise).save(tmp_path / "OPG_0001.png")
    samples = pd.DataFrame([("OPG_0001.png", "condyle_right", 120.5, 150.5)], columns=["image", "landmark", "x", "y"])
    dataset = FullImageDataset(samples, tmp_path, size=(256, 128), train=False, augment=AUGMENT)
    image = Image.open(tmp_path / "OPG_0001.png").convert("L")
    assert torch.equal(prepare_full_image(image, (256, 128)), dataset[0][0])


def test_box_mapping_roundtrip():
    box, size = (-20.0, 10.0, 980.0, 510.0), (256, 128)
    u, v = box_to_input(box, size, 123.4, 321.0)
    assert input_to_box(box, size, u, v) == pytest.approx((123.4, 321.0))


def test_full_dataset_targets_follow_shift_zoom_and_mirror(tmp_path):
    """
    Random shift / zoom / mirror: channel 0 (right condyle) must always sit on a dot in the
    image's LEFT half, channel 1 in the RIGHT half; after a mirror the dots swap roles.
    """
    w, h = 1000, 500
    two_dot_image(tmp_path / "OPG_0001.jpg", w, h, right=(120.5, 150.5), left=(880.5, 160.5))
    samples = pd.DataFrame(
        [("OPG_0001.jpg", "condyle_right", 120.5, 150.5), ("OPG_0001.jpg", "condyle_left", 880.5, 160.5)],
        columns=["image", "landmark", "x", "y"],
    )
    dataset = FullImageDataset(samples, tmp_path, size=(256, 128), train=True, augment=AUGMENT)
    right_is_bright_dot = set()
    for _ in range(20):
        tensor, points, _ = dataset[0]
        grey = tensor[0]
        dot_values = []
        for k, (u, v) in enumerate(points.tolist()):
            assert (u < 128) if k == 0 else (u > 128)  # right condyle always on the image's left
            value = float(grey[int(v), int(u)])
            assert value > 0  # on a dot (black is about -2.1 after normalisation)
            dot_values.append(value)
        right_is_bright_dot.add(dot_values[0] > dot_values[1])
    assert right_is_bright_dot == {True, False}  # both dots played "right": mirroring happened


def test_missing_condyle_is_nan_and_ignored_by_the_loss(tmp_path):
    w, h = 640, 320
    two_dot_image(tmp_path / "OPG_0002.jpg", w, h, right=(60.5, 80.5), left=(580.5, 80.5))
    samples = pd.DataFrame([("OPG_0002.jpg", "condyle_right", 60.5, 80.5)], columns=["image", "landmark", "x", "y"])
    dataset = FullImageDataset(samples, tmp_path, size=(128, 64), train=False, augment=AUGMENT)
    _, points, _ = dataset[0]
    assert not torch.isnan(points[0]).any() and torch.isnan(points[1]).all()

    class FixedOutput(torch.nn.Module):  # stands in for the U-Net: always the same heatmaps
        stride = 1

        def __init__(self, heatmaps):
            super().__init__()
            self.heatmaps = heatmaps

        def forward(self, x):
            return self.heatmaps

    config = {"model": {"sigma_px": 3.0}, "train": {"amp": False}}
    heatmaps = torch.zeros(1, 2, 64, 128)
    loss_a = heatmap_loss(FixedOutput(heatmaps), torch.zeros(1, 3, 64, 128), points[None], config)
    heatmaps[0, 1] = 5.0  # garbage in the channel without a label ...
    loss_b = heatmap_loss(FixedOutput(heatmaps), torch.zeros(1, 3, 64, 128), points[None], config)
    assert loss_a == pytest.approx(loss_b.item())  # ... must not change the loss
    assert torch.isfinite(loss_a)


def test_full_unet_paints_two_heatmaps():
    model = build_model({"architecture": "unet", "input": "full"}, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 64, 128))
    assert out.shape == (1, 2, 64, 128)


def test_rotated_image_and_labels_are_turned(tmp_path, monkeypatch):
    """An image in ROTATED_180 is turned on loading; its points move along and swap names."""
    name = "OPG_9999.jpg"
    monkeypatch.setattr(landmarks, "ROTATED_180", {name})
    array = np.zeros((100, 200), dtype=np.uint8)
    array[90:95, 10:15] = 255  # dot near the bottom-left corner of the stored file
    Image.fromarray(array).save(tmp_path / name, quality=100)

    turned = np.asarray(landmarks.open_xray(tmp_path / name))
    assert turned[5:10, 185:190].mean() > 200  # now near the top-right corner

    df = pd.DataFrame(
        [(name, "condyle_right", 12.0, 92.0), (name, "condyle_left", 190.0, 95.0)],
        columns=["image", "landmark", "x", "y"],
    )
    fixed = landmarks.fix_rotated_labels(df, tmp_path).set_index("landmark")
    # The point clicked as "right" (image left) is now on the image's right: the patient's left.
    assert fixed.loc["condyle_left", ["x", "y"]].tolist() == [188.0, 8.0]
    assert fixed.loc["condyle_right", ["x", "y"]].tolist() == [10.0, 5.0]


# --- One shared heatmap with two blobs (model.heatmaps: shared) ------------------------


def test_shared_unet_paints_one_heatmap():
    config = {"architecture": "unet", "input": "full", "heatmaps": "shared"}
    model = build_model(config, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 64, 128))
    assert out.shape == (1, 64, 128)  # one heatmap per image, no channel axis


def test_shared_heatmap_decodes_left_half_as_right_condyle():
    """Two blobs in one heatmap: the left-half blob is the right condyle, at sub-pixel precision."""
    right, left = (20.3, 15.7), (101.6, 22.2)
    blobs = make_target_heatmaps(torch.tensor([right, left]), (64, 128), sigma_px=4.0, stride=1)
    heatmap = blobs.max(dim=0).values[None]  # (1, 64, 128)
    points, confidence = decode_full(heatmap, stride=1)
    assert points.shape == (1, 2, 2) and confidence.shape == (1, 2)
    assert points[0, 0].tolist() == pytest.approx(right, abs=0.05)
    assert points[0, 1].tolist() == pytest.approx(left, abs=0.05)
    assert confidence.min() > 0.9


def test_shared_loss_target_and_missing_condyle():
    """The perfect two-blob picture costs 0; with a condyle unlabelled, its half is ignored."""
    sigma = 4.0
    points = torch.tensor([[[20.5, 15.5], [100.5, 20.5]]])  # (1, 2, 2): right, left
    perfect = make_target_heatmaps(points[0], (64, 128), sigma, 1).max(dim=0).values[None]
    assert shared_heatmap_loss(perfect, points, sigma, 1) == pytest.approx(0.0, abs=1e-8)

    missing_left = points.clone()
    missing_left[0, 1] = float("nan")
    garbage = perfect.clone()
    garbage[:, :, 64:] = 5.0  # nonsense in the right half, where the unlabelled left condyle is
    assert shared_heatmap_loss(garbage, missing_left, sigma, 1) == pytest.approx(0.0, abs=1e-8)
    garbage[:, :, :64] = 5.0  # nonsense in the labelled half does count
    assert shared_heatmap_loss(garbage, missing_left, sigma, 1) > 1.0


@pytest.mark.parametrize("heatmaps", ["per_condyle", "shared"])
def test_app_condyle_locator_with_full_image_model(tmp_path, heatmaps):
    """The web app also works with full-image checkpoints: two points inside the image."""
    pytest.importorskip("fastapi")
    from toothfairyvision.app.server import CondyleLocator
    from toothfairyvision.condyle_model import save_condyle_checkpoint

    config = {"model": {"architecture": "unet", "input": "full", "input_size": [128, 64], "heatmaps": heatmaps}}
    path = tmp_path / "condyles_full.pth"
    save_condyle_checkpoint(path, build_model(config["model"], pretrained=False), config)

    points = CondyleLocator(path, torch.device("cpu")).predict(Image.new("RGB", (400, 200)))
    assert [p["side"] for p in points] == ["R", "L"]
    assert all(0 <= p["x"] <= 400 and 0 <= p["y"] <= 200 for p in points)
