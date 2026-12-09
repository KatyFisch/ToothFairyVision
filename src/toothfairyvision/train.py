"""
Command-line training script.

Usage (from the project root):

    uv run tfv-train --config configs/faster_rcnn.yaml
    uv run tfv-train --config configs/faster_rcnn.yaml --cv-fold 0        # one CV fold
    uv run tfv-train --config configs/faster_rcnn.yaml --max-images 8 --epochs 1   # smoke test

What it does:
1. builds the train/valid data loaders from the config,
2. trains with ``training.fit`` (best epoch chosen by validation mAP),
3. picks a score threshold on the validation set (best macro-F1),
4. saves the checkpoint (``models/<name>.pth``) and the history (``outputs/<name>_history.csv``).

It deliberately does NOT touch the test set: run ``tfv-evaluate --split test`` once at the end.
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from toothfairyvision.metrics import choose_score_threshold, threshold_sweep
from toothfairyvision.models import build_fasterrcnn, save_checkpoint
from toothfairyvision.panoradent_data import (
    create_dataloader,
    get_device,
    get_target_class_ids,
    load_class_names,
    make_cv_split,
)
from toothfairyvision.training import fit, predict, set_seed
from toothfairyvision.transforms import build_transforms

# src/toothfairyvision/train.py -> project root is two folders up from src/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path) -> dict:
    """Read a YAML config. A relative path is looked up from the project root."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path) -> Path:
    """Turn a config path (relative to the project root) into an absolute path."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def build_loaders(config: dict, splits=("train", "valid", "test"), max_images=None):
    """
    Create one DataLoader per split from the config.

    * Only the training loader gets random augmentation and shuffling.
    * Validation/test always use batch size 1 (simplest, and memory-safe at high resolution).
    * If ``data.cv_fold`` is set, the image lists come from ``splits/folds_5.csv``.
    """
    data_dir = resolve(config["data"]["dir"])
    cv_fold = config["data"].get("cv_fold")
    image_lists = make_cv_split(data_dir, cv_fold) if cv_fold is not None else {}

    loaders = {}
    for split in splits:
        is_train = split == "train"
        loaders[split] = create_dataloader(
            data_dir,
            split=split,
            batch_size=config["train"]["batch_size"] if is_train else 1,
            shuffle=is_train,
            num_workers=config["data"].get("num_workers", 0),
            transform=build_transforms(train=is_train, augment=config.get("augment")),
            image_names=image_lists.get(split),
            max_images=max_images,
            # Only worth it for the training loader, which is iterated every epoch.
            persistent_workers=is_train and config["data"].get("persistent_workers", False),
        )
    return loaders


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train Faster R-CNN on PanoraDent.")
    parser.add_argument("--config", default="configs/faster_rcnn.yaml")
    parser.add_argument("--cv-fold", type=int, default=None, help="override data.cv_fold (0-4)")
    parser.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    parser.add_argument(
        "--max-images", type=int, default=None, help="use only the first N images per split (smoke test)"
    )
    parser.add_argument("--name", default=None, help="override the run name used for output files")
    args = parser.parse_args(argv)

    # ---- config + command-line overrides ---------------------------------
    config = load_config(args.config)
    if args.cv_fold is not None:
        config["data"]["cv_fold"] = args.cv_fold
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    name = args.name or config["name"]
    if config["data"].get("cv_fold") is not None and args.name is None:
        name = f"{name}_fold{config['data']['cv_fold']}"

    set_seed(config["seed"])
    device = get_device()
    data_dir = resolve(config["data"]["dir"])
    class_names = load_class_names(data_dir)  # model IDs 1..11
    target_ids = get_target_class_ids(class_names)
    print(f"Device: {device} | run: {name}")

    # ---- data + model -------------------------------------------------------
    loaders = build_loaders(config, splits=("train", "valid"), max_images=args.max_images)
    print(f"Train images: {len(loaders['train'].dataset)} | valid images: {len(loaders['valid'].dataset)}")

    model = build_fasterrcnn(
        num_classes=len(class_names) + 1,  # + background
        min_size=config["model"]["min_size"],
        max_size=config["model"]["max_size"],
        pretrained=config["model"].get("pretrained", True),
    ).to(device)

    # ---- training -------------------------------------------------------------
    checkpoint_path = PROJECT_ROOT / "models" / f"{name}.pth"
    history, best = fit(
        model, loaders["train"], loaders["valid"], device, class_names, target_ids, config, checkpoint_path
    )

    # ---- choose the score threshold on the validation set ---------------------
    # `model` now holds the best epoch's weights.
    targets, predictions = predict(model, loaders["valid"], device, use_amp=config["train"].get("amp", True))
    sweep = threshold_sweep(targets, predictions, class_names, target_ids)
    score_threshold = choose_score_threshold(sweep)
    print(f"Score threshold chosen on validation (best macro-F1): {score_threshold:.2f}")

    # Re-save the checkpoint with the threshold so tfv-evaluate can reuse it on the test set.
    save_checkpoint(
        checkpoint_path,
        model,
        config,
        class_names,
        extra={"best": best, "history": history, "score_threshold": score_threshold},
    )

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(output_dir / f"{name}_history.csv", index=False)
    sweep.to_csv(output_dir / f"{name}_valid_threshold_sweep.csv", index=False)
    print(f"History written to {output_dir / f'{name}_history.csv'}")


if __name__ == "__main__":
    main()
