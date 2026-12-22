"""
Tests for the guided (two-step) condyle model, condyle_guided.py: the hint channel is cut
exactly like the X-ray, the 4-channel U-Net starts out ignoring it, folds are clean.
Small synthetic images, no PanoraDent data needed.
"""

import numpy as np
import pandas as pd
import torch
from PIL import Image

from toothfairyvision.condyle_data import CondyleDataset, load_hint, make_guided_crop
from toothfairyvision.condyle_guided import split_into_folds, write_hints
from toothfairyvision.condyle_model import build_model

AUGMENT = {"shift_x": 0.03, "shift_y": 0.05, "scale": 0.1,
           "intensity_p": 0.0, "brightness": 0.0, "contrast": 0.0, "gamma": 0.0}
POINTS = {"condyle_right": (150.5, 150.5), "condyle_left": (850.5, 140.5)}  # in a 1000 x 500 X-ray


def write_xray_and_hint(tmp_path):
    """A black 1000 x 500 X-ray, and a hint at a DIFFERENT size (400 x 200) with blobs at the labels."""
    Image.new("L", (1000, 500)).save(tmp_path / "OPG_0001.jpg")
    # Smooth Gaussian blobs (sigma 3 hint px), like a real heatmap.
    yy, xx = np.mgrid[0:200, 0:400] + 0.5
    hint = np.zeros((200, 400))
    for x, y in POINTS.values():
        hint = np.maximum(hint, np.exp(-((xx - x * 0.4) ** 2 + (yy - y * 0.4) ** 2) / (2 * 3.0**2)))
    hint = (hint * 255).round().astype(np.uint8)
    (tmp_path / "hints").mkdir()
    Image.fromarray(hint).save(tmp_path / "hints" / "OPG_0001.png")
    return pd.DataFrame([("OPG_0001.jpg", lm, x, y) for lm, (x, y) in POINTS.items()],
                        columns=["image", "landmark", "x", "y"])


def test_hint_is_cut_like_the_xray(tmp_path):
    """Shift, zoom and the mirror of the left crop: the hint's dot stays on the target point."""
    samples = write_xray_and_hint(tmp_path)
    dataset = CondyleDataset(samples, tmp_path, 128, train=True, augment=AUGMENT, hint_dir=tmp_path / "hints")
    for _ in range(10):
        for index in (0, 1):  # right crop, and the mirrored left crop
            tensor, target, _ = dataset[index]
            assert tensor.shape == (4, 128, 128)
            hint = tensor[3]
            peak_v, peak_u = np.unravel_index(int(hint.argmax()), hint.shape)
            assert abs(peak_u + 0.5 - target[0]) < 4 and abs(peak_v + 0.5 - target[1]) < 4


def test_guided_crop_at_prediction_time_matches_the_dataset(tmp_path):
    """The app / evaluation crop (make_guided_crop) is EXACTLY the dataset's validation crop."""
    samples = write_xray_and_hint(tmp_path)
    noise = np.random.default_rng(0).integers(0, 256, (500, 1000), dtype=np.uint8)  # detail everywhere
    Image.fromarray(noise).save(tmp_path / "OPG_0001.png")
    samples["image"] = "OPG_0001.png"
    dataset = CondyleDataset(samples, tmp_path, 128, train=False, augment=AUGMENT, hint_dir=tmp_path / "hints")
    image = Image.open(tmp_path / "OPG_0001.png").convert("L")
    hint = load_hint(tmp_path / "hints", "OPG_0001.png", image.size)
    for index, landmark in enumerate(POINTS):
        tensor, _ = make_guided_crop(image, hint, landmark, 128)
        assert torch.equal(tensor, dataset[index][0])  # same two resize steps, same pixels


def test_guided_unet_starts_by_ignoring_the_hint():
    model = build_model({"architecture": "unet", "hint_dir": "anything"}, pretrained=False).eval()
    crop = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        without = model(torch.cat([crop, torch.zeros(1, 1, 64, 64)], dim=1))
        with_hint = model(torch.cat([crop, torch.rand(1, 1, 64, 64)], dim=1))
    assert without.shape == (1, 64, 64)
    assert torch.allclose(without, with_hint)  # new weights start at 0: the hint changes nothing yet


def test_folds_are_disjoint_complete_and_repeatable():
    images = [f"OPG_{i:04d}.jpg" for i in range(10)]
    folds = split_into_folds(images, 4, seed=42)
    assert sorted(sum(folds, [])) == images            # every image in exactly one fold
    assert [len(f) for f in folds] == [3, 3, 2, 2]
    assert folds == split_into_folds(list(reversed(images)), 4, seed=42)  # same seed, same folds


def test_write_hints_saves_one_png_per_xray(tmp_path):
    Image.new("L", (400, 200)).save(tmp_path / "OPG_0002.jpg")
    model = build_model({"architecture": "unet", "input": "full", "heatmaps": "shared"}, pretrained=False)
    write_hints(model, ["OPG_0002.jpg"], tmp_path, tmp_path / "hints", (128, 64), torch.device("cpu"))
    with Image.open(tmp_path / "hints" / "OPG_0002.png") as hint:
        assert hint.size == (128, 64) and hint.mode == "L"


def save_tiny(path, model_config, extra=None, seed=0):
    """A small untrained model saved as a checkpoint (different seed = different weights)."""
    from toothfairyvision.condyle_model import save_condyle_checkpoint

    torch.manual_seed(seed)
    config = {"model": model_config}
    save_condyle_checkpoint(path, build_model(model_config, pretrained=False), config, extra=extra)
    return path


FULL = {"architecture": "unet", "input": "full", "input_size": [128, 64], "heatmaps": "shared"}
GUIDED = {"architecture": "unet", "input_size": 64, "hint_dir": "outputs/condyle_hints/condyles_full_shared"}


def test_app_condyle_locator_with_guided_ensemble(tmp_path):
    """
    The web app runs both steps with ensembles: 2 full-image models -> averaged hint ->
    4-channel crops -> 2 guided models (averaged) -> two points.
    """
    import pytest

    pytest.importorskip("fastapi")
    from toothfairyvision.app import server

    hint_paths = [save_tiny(tmp_path / f"full{i}.pth", FULL, seed=i) for i in range(2)]
    extra = {"hint_models": [str(p) for p in hint_paths]}  # absolute paths: PROJECT_ROOT / abs = abs
    guided = [save_tiny(tmp_path / f"guided{i}.pth", GUIDED, extra, seed=10 + i) for i in range(2)]

    locator = server.CondyleLocator(guided, torch.device("cpu"))
    assert len(locator.model.members) == 2 and len(locator.hint_model.members) == 2
    assert set(locator.files) == set(guided + hint_paths)  # all four are watched for changes
    points = locator.predict(Image.new("RGB", (400, 200)))
    assert [p["side"] for p in points] == ["R", "L"]
    assert all(0 <= p["x"] <= 400 and 0 <= p["y"] <= 200 for p in points)


def test_hint_model_paths_recorded_or_from_old_hint_dir():
    from toothfairyvision.condyle_guided import hint_model_paths

    old = hint_model_paths({"config": {"model": GUIDED}})  # checkpoint from before the ensemble
    assert [p.parts[-2:] for p in old] == [("models", "condyles_full_shared.pth")]
    new = hint_model_paths({"config": {"model": GUIDED}, "hint_models": ["models/a.pth", "models/b_fold0.pth"]})
    assert [p.name for p in new] == ["a.pth", "b_fold0.pth"]


def test_ensemble_averages_heatmaps():
    from toothfairyvision.condyle_model import HeatmapEnsemble

    torch.manual_seed(0)
    a, b = (build_model({"architecture": "unet"}, pretrained=False).eval() for _ in range(2))
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(HeatmapEnsemble([a, b]).eval()(x), (a(x) + b(x)) / 2, atol=1e-6)


def test_warm_start_copies_crop_model_and_keeps_hint_channel_at_zero(tmp_path):
    """The guided model warm-started from a crop model predicts exactly what the crop model predicts."""
    from toothfairyvision.condyle_model import warm_start

    torch.manual_seed(0)
    crop_model = build_model({"architecture": "unet"}, pretrained=False).eval()
    path = tmp_path / "crop.pth"
    from toothfairyvision.condyle_model import save_condyle_checkpoint

    save_condyle_checkpoint(path, crop_model, {"model": {"architecture": "unet"}})
    guided = warm_start(build_model({"architecture": "unet", "hint_dir": "x"}, pretrained=False), path).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        expected = crop_model(x)
        assert torch.allclose(guided(torch.cat([x, torch.rand(1, 1, 64, 64)], dim=1)), expected, atol=1e-5)


def test_member_configs_differ_only_in_seed_and_name():
    from toothfairyvision.condyle_guided import member_config

    base = {"name": "condyles_guided", "seed": 42, "model": dict(GUIDED)}
    assert member_config(base, 0) == base
    second = member_config(base, 2)
    assert (second["name"], second["seed"]) == ("condyles_guided_seed2", 44)
    assert second["model"] == base["model"]
