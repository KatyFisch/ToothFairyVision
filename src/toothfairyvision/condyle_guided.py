"""
The two-step ("guided") condyle model: the full-image model's heatmap helps the crop model.

The two earlier models have opposite strengths (validation set, 99 points):

* the **crop model** (``condyle_data.py``) is the most precise (median 5.9 px), but it
  only sees a corner of the X-ray. On OPG_0123 it took the lower molars for condyles
  (940 px off);
* the **full-image model** (``condyle_full.py``, one shared heatmap) sees the whole jaw
  and never makes such mistakes (worst 115 px), but at 1280 px wide it sees less detail
  (median 6.2 px).

The guided model combines them in two steps::

    step 1: whole X-ray -> full-image model -> heatmap of the whole X-ray (the "hint")
    step 2: crop of the X-ray  ─┐
            same crop of hint  ─┴─> 4-channel crop -> crop U-Net -> precise heatmap

The hint is cut out with exactly the same box (and the same random shift, zoom and
mirror during training) as the X-ray, so in every crop it shows where the full model
thinks the condyle is (``CondyleDataset`` with ``hint_dir``). The crop model keeps its
full resolution and learns how far to trust the hint.

The catch: hints for the TRAINING images
----------------------------------------
The full-image model was trained on the training images. On them its heatmaps are
much better than on new images: it has seen those labels. If the crop model learned
from such too-good hints, it would learn "the hint is always right, just copy it",
and on new images, where the hint is worse, it would copy the mistakes.

So the training images get **out-of-fold** hints (the standard trick for stacking one
model on top of another; also called cross-fitting):

1. split the training images into ``k`` groups (folds), e.g. 4 x ~62 images;
2. for each fold, train a full-image model on the OTHER folds only (~188 images);
3. that model makes the hints for its own fold: images it has never seen.

Every training image then has a hint as good (or as bad) as a hint on a new image.
The fold models train exactly as long as the main model (60 epochs): shorter training
made the training hints worse than the validation hints (median 9.3 vs 6.2 px), so the
guided model learned to trust its hint less than it deserves.

Validation, test and app images get their hints from an **ensemble**: the average
heatmap of the main full-image model and the k fold models (``HeatmapEnsemble``). These
models exist anyway, and none of them has seen these images. ``hints.json`` in the hint
folder records which models made these hints; the guided checkpoint copies that list, so
the app makes its hints with exactly the same models.

The guided model itself can also be an ensemble: the same configuration trained with
different seeds (``train_guided_ensemble``), heatmaps averaged.

Hints are stored as greyscale PNGs (heatmap value x 255) at the full model's input
size (1280 x 640), one per X-ray, in ``outputs/condyle_hints/<full model name>/``.
"""

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from toothfairyvision import landmarks
from toothfairyvision.condyle_data import load_samples
from toothfairyvision.condyle_full import FullImageDataset, predict_full_dataset, prepare_full_image
from toothfairyvision.condyle_model import load_condyle_models
from toothfairyvision.condyle_train import PROJECT_ROOT, checkpoint_path, fit_or_load, predict_heatmaps
from toothfairyvision.panoradent_data import get_device
from toothfairyvision.train import load_config, resolve


def hint_dir_for(full_config: dict) -> Path:
    """Where the hints of a full-image model are stored."""
    return PROJECT_ROOT / "outputs" / "condyle_hints" / full_config["name"]


def split_into_folds(images: list[str], k: int, seed: int) -> list[list[str]]:
    """``images`` shuffled (always the same way for the same seed) and dealt into ``k`` folds."""
    shuffled = sorted(images)
    random.Random(seed).shuffle(shuffled)
    return [shuffled[i::k] for i in range(k)]


def hint_model_paths(guided_checkpoint: dict) -> list[Path]:
    """
    The full-image model(s) that make the hints of a guided model, as recorded in its
    checkpoint (``hint_models``, copied from ``hints.json`` at training time). Checkpoints
    from before the ensemble have no list: their hints came from the one model named like
    the hint folder (``outputs/condyle_hints/<name>`` -> ``models/<name>.pth``).
    """
    recorded = guided_checkpoint.get("hint_models")
    if recorded:
        return [PROJECT_ROOT / path for path in recorded]
    return [PROJECT_ROOT / "models" / (Path(guided_checkpoint["config"]["model"]["hint_dir"]).name + ".pth")]


def relative(path: Path) -> str:
    """Project-relative path with forward slashes (stored in JSON files; works on every OS)."""
    return path.relative_to(PROJECT_ROOT).as_posix()


@torch.inference_mode()
def make_hint(model, image: Image.Image, input_size, device) -> Image.Image:
    """
    The full-image model's heatmap of one greyscale X-ray, as the greyscale picture that is
    stored as a hint (``input_size``, e.g. 1280 x 640). Used both for the saved hint PNGs
    and by the app, so the app's hints are exactly like the ones the guided model learned from.
    ``model`` may be a ``HeatmapEnsemble`` (averaged heatmap).
    """
    batch = prepare_full_image(image, tuple(input_size)).unsqueeze(0)
    heatmap = predict_heatmaps(model, batch, device)[0]  # shared heatmap: (H, W)
    if heatmap.dim() != 2:
        raise ValueError("Hints need a full-image model with one shared heatmap (model.heatmaps: shared).")
    # 0..1 -> 0..255. Values slightly above 1 or below 0 are clipped; 1/255 steps are
    # far finer than anything the crop model could make use of.
    array = (heatmap.clamp(0, 1) * 255).round().byte().cpu().numpy()
    return Image.fromarray(array)


def write_hints(model, image_names: list[str], image_dir: Path, hint_dir: Path, input_size, device):
    """Run the full-image model on each X-ray and save its heatmap as ``<hint_dir>/<stem>.png``."""
    hint_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for name in image_names:
        image = landmarks.open_xray(image_dir / name)  # greyscale, right way up (as in training)
        make_hint(model, image, input_size, device).save(hint_dir / (Path(name).stem + ".png"))


def split_images(config: dict, split: str) -> list[str]:
    """All images of one split in the labelling queue (no labels needed: for test-set hints)."""
    queue = json.loads(resolve(config["data"]["queue_file"]).read_text(encoding="utf-8"))["queue"]
    return [item["image"] for item in queue if item.get("split") == split]


def make_hints(full_config: dict, folds: int = 4, fold_epochs: int | None = None, retrain: bool = False) -> dict:
    """
    Write the hints for all training images (out-of-fold) and for the validation and test
    images (ensemble of the main full model, ``models/<full name>.pth``, which must exist
    already, and the fold models).

    ``fold_epochs``: training length of each fold model; None = as long as the main model.
    ``retrain``: False = reuse fold checkpoints (``models/<full name>_fold<i>.pth``) that were
    trained with exactly the same settings (``fit_or_load``).

    Test images only get a hint picture here (no labels are read, nothing is evaluated).

    Returns ``{"hint_dir", "folds" (list of image lists), "oof" (fold models' errors on
    their held-out images), "manifest" (the content of hints.json)}``.
    """
    device = get_device()
    data = full_config["data"]
    image_dir = resolve(data["image_dir"])
    hint_dir = hint_dir_for(full_config)
    main_path = checkpoint_path(full_config["name"])
    if not main_path.exists():
        raise FileNotFoundError(f"Train the full-image model first: {main_path}")
    train_samples = load_samples(resolve(data["label_file"]), resolve(data["queue_file"]), "train", image_dir)
    train_images = list(dict.fromkeys(train_samples["image"]))
    fold_images = split_into_folds(train_images, folds, full_config["seed"])
    made_by, oof, fold_paths = {}, [], []

    for i, held_out in enumerate(fold_images):
        config = copy.deepcopy(full_config)
        config["name"] = f"{full_config['name']}_fold{i}"
        config["data"]["exclude_images"] = held_out  # trained WITHOUT these images ...
        if fold_epochs:
            config["train"]["epochs"] = fold_epochs
        print(
            f"\n=== Fold {i + 1}/{folds}: training on {len(train_images) - len(held_out)} images, "
            f"hints for the other {len(held_out)} ==="
        )
        model, _, _, _, _, _ = fit_or_load(config, retrain)
        write_hints(model, held_out, image_dir, hint_dir, config["model"]["input_size"], device)  # ... for these
        made_by.update({name: relative(checkpoint_path(config["name"])) for name in held_out})
        fold_paths.append(checkpoint_path(config["name"]))

        # How good are these hints? The fold model on its held-out images (never seen).
        samples = train_samples[train_samples["image"].isin(held_out)]
        held_out_set = FullImageDataset(
            samples, image_dir, config["model"]["input_size"], train=False, augment=config["augment"]
        )
        oof.append(predict_full_dataset(model, held_out_set, device).assign(fold=i))
        del model
        torch.cuda.empty_cache()

    # Validation and test images: the average of the main model and all fold models.
    prediction_paths = [main_path, *fold_paths]
    ensemble, _ = load_condyle_models(prediction_paths, device)
    new_images = split_images(full_config, "valid") + split_images(full_config, "test")
    print(f"\nHints for {len(new_images)} validation and test images (ensemble of {len(prediction_paths)} models) ...")
    write_hints(ensemble, new_images, image_dir, hint_dir, full_config["model"]["input_size"], device)
    made_by.update({name: "ensemble" for name in new_images})
    del ensemble
    torch.cuda.empty_cache()

    manifest = {
        "prediction_models": [relative(path) for path in prediction_paths],  # for new images (and the app)
        "images": made_by,  # training image -> its fold model; validation / test image -> "ensemble"
    }
    (hint_dir / "hints.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"Wrote {len(made_by)} hints to {hint_dir}")
    return {"hint_dir": hint_dir, "folds": fold_images, "oof": pd.concat(oof, ignore_index=True), "manifest": manifest}


def member_config(guided_config: dict, i: int) -> dict:
    """
    Member ``i`` of the guided ensemble: the same config with seed + i. Member 0 keeps the
    plain name (``condyles_guided``), the others get ``_seed<i>``.
    """
    config = copy.deepcopy(guided_config)
    if i > 0:
        config["name"] = f"{guided_config['name']}_seed{i}"
        config["seed"] = guided_config["seed"] + i
    return config


def train_guided_ensemble(guided_config: dict, members: int, retrain: bool = False) -> list[tuple]:
    """Train (or load) ``members`` guided models that differ only in their seed; returns their ``fit`` results."""
    results = []
    for i in range(members):
        config = member_config(guided_config, i)
        print(f"\n=== Guided model {i + 1}/{members}: {config['name']} (seed {config['seed']}) ===")
        results.append(fit_or_load(config, retrain))
    return results


APP_MANIFEST = PROJECT_ROOT / "models" / "condyles_app.json"


def write_app_manifest(guided_config: dict, members: int) -> Path:
    """
    Tell the web app which condyle model(s) to use: ``models/condyles_app.json`` lists the
    guided ensemble members. (Their hint models are recorded inside each checkpoint.)
    """
    paths = [relative(checkpoint_path(member_config(guided_config, i)["name"])) for i in range(members)]
    APP_MANIFEST.write_text(json.dumps({"condyle_models": paths}, indent=1), encoding="utf-8")
    return APP_MANIFEST


def main(argv=None):
    """``tfv-make-condyle-hints``: the same as the notebook's hint step, from the command line."""
    parser = argparse.ArgumentParser(description="Make the full-image model's heatmap hints for the guided model.")
    parser.add_argument("--config", default="configs/condyles_full_shared.yaml")
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--fold-epochs", type=int, default=None, help="default: as long as the main model")
    parser.add_argument("--retrain", action="store_true", help="retrain fold models even if their checkpoints exist")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    result = make_hints(config, args.folds, args.fold_epochs, args.retrain)
    out = PROJECT_ROOT / "outputs" / f"{config['name']}_oof_predictions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    result["oof"].to_csv(out, index=False)
    print(f"Out-of-fold hint errors: median {np.median(result['oof']['error_px']):.1f} px -> {out}")


if __name__ == "__main__":
    main()
