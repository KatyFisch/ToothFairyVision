"""
Train and evaluate the condyle landmark model.

Usage (from the project root)::

    uv run tfv-train-condyles                              # train, pick the best epoch on validation
    uv run tfv-train-condyles --epochs 2                   # quick smoke test
    uv run tfv-evaluate-condyles --split valid             # re-evaluate the saved model
    uv run tfv-evaluate-condyles --split test              # ONCE, at the very end

What training does
------------------
1. builds the training crops (200 images x 2 condyles, mirrored, augmented) and the
   validation crops (50 x 2, standard crops) from your labels (``condyle_data.py``),
2. trains the heatmap network chosen in the config (``model.architecture``: a U-Net by
   default, see ``condyle_model.py``) with mean squared error between
   the predicted and the target heatmap,
3. after each epoch, predicts the validation points, maps them back to ORIGINAL image
   pixels and measures the distance to your label (the "radial error"),
4. keeps the epoch with the smallest mean radial error (``models/condyles.pth``),
5. writes the history and the per-point validation errors to ``outputs/`` and prints a
   comparison table: model vs. a "no-AI" baseline vs. your own repeat-round error.

How good is good?
-----------------
Two reference points put the model's error into context:

* **Baseline**: always guess the average position (from the training labels, as a
  fraction of the image size). Any useful model must clearly beat this.
* **Human (you)**: how far apart your own two clicks were on the same 30 images
  (repeat round). A model trained on your labels cannot really be more precise than
  your labels are; reaching this level is about as good as it gets.

Errors are given in original pixels and as % of the image width. PanoraDent has two
resolutions (2048 and 4124 pixels wide), so a pixel is not the same physical size in
both; % of width is comparable across them. The true size in mm is not known (the
dataset has no pixel spacing).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from toothfairyvision import landmarks
from toothfairyvision.condyle_data import CondyleDataset, load_samples
from toothfairyvision.condyle_model import (
    build_model,
    decode_heatmaps,
    load_condyle_checkpoint,
    make_target_heatmaps,
    save_condyle_checkpoint,
)
from toothfairyvision.panoradent_data import get_device
from toothfairyvision.train import load_config, resolve
from toothfairyvision.training import build_optimizer_and_scheduler, limit_gpu_memory, set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Success detection rate thresholds, in original pixels: "what share of points is within X px?"
SDR_THRESHOLDS_PX = (10, 20, 40)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def build_dataset(config: dict, split: str, train: bool) -> CondyleDataset:
    data = config["data"]
    samples = load_samples(resolve(data["label_file"]), resolve(data["queue_file"]), split)
    print(f"Loading {len(samples)} {split} crops into memory ...")
    return CondyleDataset(
        samples, resolve(data["image_dir"]), config["model"]["input_size"], train=train, augment=config["augment"]
    )


# ---------------------------------------------------------------------------
# Prediction and error measures
# ---------------------------------------------------------------------------


@torch.inference_mode()
def predict_heatmaps(model, images: torch.Tensor, device, use_amp: bool = True, flip_test: bool = False):
    """
    Heatmaps for a batch of crops (N, 3, S, S) -> (N, H, W), in float32 on the CPU-or-GPU ``device``.

    ``flip_test`` (from the Simple Baselines paper): also predict the MIRRORED crop, mirror
    that heatmap back and average the two. The network then looks at every crop "from both
    sides"; small random mistakes of each view partly cancel out. Costs a second forward pass.
    """
    with torch.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
        heatmaps = model(images.to(device)).float()
        if flip_test:
            mirrored = model(torch.flip(images, dims=[3]).to(device)).float()  # dims=[3]: the width axis
            heatmaps = (heatmaps + torch.flip(mirrored, dims=[2])) / 2      # heatmap width axis is 2
    return heatmaps


@torch.inference_mode()  # no gradients needed for predicting: faster, less memory
def predict_dataset(
    model, dataset: CondyleDataset, device, use_amp: bool = True, batch_size: int = 16, flip_test: bool = False
):
    """
    Predict every crop of a (non-augmented) dataset and compare with the labels.

    Returns one row per point: image, landmark, labelled and predicted position in
    original pixels, confidence, the radial error in pixels and in % of the image width.
    ``flip_test``: see ``predict_heatmaps``.
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    rows = []
    for images, _, indices in loader:
        heatmaps = predict_heatmaps(model, images, device, use_amp, flip_test)
        points, confidence = decode_heatmaps(heatmaps.float(), model.stride)
        for (u, v), conf, index in zip(points.tolist(), confidence.tolist(), indices.tolist()):
            sample = dataset.samples.iloc[index]
            x, y = dataset.standard_crop(index).from_crop(u, v)  # crop pixels -> original pixels
            rows.append(
                {
                    "image": sample["image"],
                    "landmark": sample["landmark"],
                    "width": dataset.cache[index]["width"],
                    "height": dataset.cache[index]["height"],
                    "x_true": sample["x"],
                    "y_true": sample["y"],
                    "x_pred": x,
                    "y_pred": y,
                    "confidence": conf,
                }
            )
    return add_errors(pd.DataFrame(rows))


def add_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Add the radial error (straight-line distance) in pixels and in % of image width."""
    df = df.copy()
    df["error_px"] = np.hypot(df["x_pred"] - df["x_true"], df["y_pred"] - df["y_true"])
    df["error_pct_width"] = 100 * df["error_px"] / df["width"]
    return df


def summarise_errors(df: pd.DataFrame) -> dict:
    """The usual landmark measures: mean / median / 90th percentile radial error and SDR."""
    summary = {
        "points": len(df),
        "mean_px": df["error_px"].mean(),
        "median_px": df["error_px"].median(),
        "p90_px": df["error_px"].quantile(0.9),
        "max_px": df["error_px"].max(),
        "median_pct_width": df["error_pct_width"].median(),
    }
    for t in SDR_THRESHOLDS_PX:
        summary[f"within_{t}px"] = (df["error_px"] <= t).mean()
    # Plain Python numbers (not NumPy ones), so the checkpoint can be loaded with the safe
    # torch.load(weights_only=True), which only accepts basic types.
    return {key: float(value) for key, value in summary.items()}


def baseline_predictions(train: CondyleDataset, evaluated: pd.DataFrame) -> pd.DataFrame:
    """
    The "no-AI" baseline: for every image, guess the AVERAGE position of that condyle
    in the training set (as a fraction of width and height, so it adapts to the image size).
    """
    s = train.samples.copy()
    sizes = pd.DataFrame([{"w": c["width"], "h": c["height"]} for c in train.cache])
    s["fx"], s["fy"] = s["x"] / sizes["w"], s["y"] / sizes["h"]
    mean_pos = s.groupby("landmark")[["fx", "fy"]].mean()

    df = evaluated[["image", "landmark", "width", "height", "x_true", "y_true"]].copy()
    df["x_pred"] = df["landmark"].map(mean_pos["fx"]) * df["width"]
    df["y_pred"] = df["landmark"].map(mean_pos["fy"]) * df["height"]
    return add_errors(df)


def human_errors(label_file: Path, repeat_file: Path, image_dir: Path) -> pd.DataFrame | None:
    """Your round 1 vs. round 2 clicks on the same images, in the same format as the model errors."""
    if not repeat_file.exists():
        return None
    first, second = landmarks.load_labels(label_file)["images"], landmarks.load_labels(repeat_file)["images"]
    rows = []
    for name, label in second.items():
        with Image.open(image_dir / name) as im:  # only the width is needed (reads the header)
            width = im.width
        for lm in landmarks.LANDMARKS:
            a, b = first[name][lm], label[lm]
            if a["visible"] and b["visible"]:
                rows.append(
                    {"image": name, "landmark": lm, "width": width, "x_true": a["x"], "y_true": a["y"],
                     "x_pred": b["x"], "y_pred": b["y"]}
                )
    return add_errors(pd.DataFrame(rows))


def comparison_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per method (model, baseline, human), columns = the summary measures."""
    table = pd.DataFrame({name: summarise_errors(df) for name, df in results.items() if df is not None}).T
    for col in table.columns:
        if col.startswith("within_"):
            table[col] = (100 * table[col]).round(0).astype(int).astype(str) + " %"
    return table


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def heatmap_loss(model, images, points, config) -> torch.Tensor:
    """
    The training loss for one batch: mean squared error between the predicted heatmaps
    and the Gaussian target heatmaps made from the labelled points.

    "Mean" = averaged over every heatmap pixel of every crop in the batch. Almost all
    target pixels are 0 (the blob covers ~0.1 % of the heatmap), which is why the loss
    values are so small; see the notebook for what the numbers mean.
    """
    heatmap_size = config["model"]["input_size"] // model.stride  # U-Net: stride 1, Simple Baseline: 4
    targets = make_target_heatmaps(points, heatmap_size, config["model"]["sigma_px"], model.stride)
    use_amp = config["train"]["amp"] and images.device.type == "cuda"
    with torch.autocast(device_type="cuda", enabled=use_amp):
        predicted = model(images)
    # Computed in float32 for precision, even when the network ran in float16.
    return torch.nn.functional.mse_loss(predicted.float(), targets)


@torch.inference_mode()
def validation_loss(model, dataset: CondyleDataset, device, config, batch_size: int = 16) -> float:
    """
    The same heatmap loss as in training, on the (not augmented) validation crops.
    Training loss falling while this one rises = the network memorises the training crops.
    """
    model.eval()
    total, count = 0.0, 0
    for images, points, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        loss = heatmap_loss(model, images.to(device), points.to(device), config)
        total += loss.item() * len(images)
        count += len(images)
    return total / count


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, config) -> float:
    """One pass over the training crops; returns the mean loss."""
    model.train()
    total, count = 0.0, 0
    for images, points, _ in loader:
        loss = heatmap_loss(model, images.to(device), points.to(device), config)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()  # the scaler protects small float16 gradients from becoming 0
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()  # the learning rate changes every step (warm-up, then cosine)
        total += loss.item() * len(images)
        count += len(images)
    return total / count


def fit(config: dict, epochs: int | None = None):
    """Train with validation after every epoch; returns (model with the best weights, history, best)."""
    set_seed(config["seed"])
    device = get_device()
    limit_gpu_memory(device, config["train"].get("max_gpu_memory_fraction"))
    epochs = epochs or config["train"]["epochs"]

    train_set = build_dataset(config, "train", train=True)
    valid_set = build_dataset(config, "valid", train=False)
    # num_workers=0: the crops come from the in-memory cache, so extra worker processes
    # would only add start-up time (and copy the cache into each of them on Windows).
    loader = DataLoader(train_set, batch_size=config["train"]["batch_size"], shuffle=True, drop_last=True)

    model = build_model(config["model"]).to(device)  # "unet" or "simple_baseline", see condyle_model.py
    t = config["train"]
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, t["lr"], t["weight_decay"], epochs, len(loader), t["warmup_epochs"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=t["amp"] and device.type == "cuda")

    checkpoint_path = PROJECT_ROOT / "models" / f"{config['name']}.pth"
    # Which validation measure decides the "best" epoch (train.select_best_by in the config).
    # Error measures (mean_px, median_px, p90_px): smaller is better. Shares (within_20px, ...):
    # larger is better, so they are negated to make "smaller is better" hold for all.
    select_by = t.get("select_best_by", "mean_px")
    sign = -1 if select_by.startswith("within_") else 1
    history, best, best_score = [], {"epoch": None}, math.inf
    print(f"Device: {device} | {len(train_set)} train crops, {len(valid_set)} valid crops | {epochs} epochs")
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        loss = train_one_epoch(model, loader, optimizer, scheduler, scaler, device, config)
        val_loss = validation_loss(model, valid_set, device, config)
        errors = predict_dataset(model, valid_set, device, use_amp=t["amp"])
        summary = summarise_errors(errors)
        history.append(
            {
                "epoch": epoch,
                "lr": scheduler.get_last_lr()[0],  # learning rate at the end of the epoch (warm-up, cosine)
                "train_loss": loss,
                "val_loss": val_loss,
                **summary,
                "seconds": time.perf_counter() - start,
            }
        )

        marker = ""
        score = sign * summary[select_by]
        if score < best_score:
            best, best_score = {"epoch": epoch, **summary}, score
            save_condyle_checkpoint(checkpoint_path, model, config, extra={"best": best})
            marker = "  <- best"
        print(
            f"epoch {epoch:3d} | loss train {loss:.6f} valid {val_loss:.6f} | valid mean {summary['mean_px']:6.1f} px, "
            f"median {summary['median_px']:6.1f} px | {history[-1]['seconds']:.0f} s{marker}"
        )

    # Re-save with the full history, and return the best weights (not the last epoch's).
    model, checkpoint = load_condyle_checkpoint(checkpoint_path, device)
    save_condyle_checkpoint(checkpoint_path, model, config, extra={"best": best, "history": history})
    return model, history, best, train_set, valid_set, device


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the condyle landmark model.")
    parser.add_argument("--config", default="configs/condyles.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    model, history, best, train_set, valid_set, device = fit(config, args.epochs)
    print(f"\nBest epoch: {best['epoch']} (mean {best['mean_px']:.1f} px, median {best['median_px']:.1f} px)")

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(output_dir / f"{config['name']}_history.csv", index=False)
    report(config, model, valid_set, device, "valid", train_set)


def report(config, model, dataset, device, split, train_set):
    """Predict a split, save the per-point errors and print model vs. baseline vs. human."""
    errors = predict_dataset(model, dataset, device, use_amp=config["train"]["amp"])
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    errors.to_csv(output_dir / f"{config['name']}_{split}_predictions.csv", index=False)

    data = config["data"]
    results = {
        "model": errors,
        "baseline (average position)": baseline_predictions(train_set, errors),
        "human (your 2 rounds)": human_errors(
            resolve(data["label_file"]), resolve(data["repeat_file"]), resolve(data["image_dir"])
        ),
    }
    pd.set_option("display.width", 160)
    print(f"\n{split} set, errors in original pixels:")
    print(comparison_table(results).round(2).to_string())
    print("\nModel by resolution group (image width):")
    print(errors.groupby("width")[["error_px", "error_pct_width"]].median().round(2).to_string())
    print(f"\nPer-point predictions written to {output_dir / f'{config['name']}_{split}_predictions.csv'}")
    return errors


def evaluate_main(argv=None):
    """Entry point for ``tfv-evaluate-condyles``: evaluate the saved model on one split."""
    parser = argparse.ArgumentParser(description="Evaluate the saved condyle model.")
    parser.add_argument("--checkpoint", default="models/condyles.pth")
    parser.add_argument("--split", default="valid", choices=["valid", "test"])
    args = parser.parse_args(argv)

    device = get_device()
    model, checkpoint = load_condyle_checkpoint(resolve(args.checkpoint), device)
    config = checkpoint["config"]
    # Name the output files after the checkpoint (models/condyles_simple_baseline.pth ->
    # outputs/condyles_simple_baseline_valid_predictions.csv), so evaluating an older model
    # never overwrites the current model's results.
    config["name"] = Path(args.checkpoint).stem
    print(f"Checkpoint from epoch {checkpoint['best']['epoch']}: {json.dumps(checkpoint['best'], default=float)[:120]}")
    train_set = build_dataset(config, "train", train=False)  # only for the baseline's average position
    dataset = build_dataset(config, args.split, train=False)
    report(config, model, dataset, device, args.split, train_set)


if __name__ == "__main__":
    main()
