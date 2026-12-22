"""
Analysis and plots for the condyle landmark model (used by notebooks/04_condyle_landmarks.ipynb).

Every function takes the per-point prediction table made by
``condyle_train.predict_dataset`` (one row per condyle: image, landmark, x/y true and
predicted in ORIGINAL pixels, confidence, error_px, error_pct_width) and either
returns a table or draws a figure. Nothing here changes the model or the labels.

Overview
--------
* ``add_metadata``                hospital / resolution group per image
* ``plot_training_history``       loss, validation error and learning rate per epoch
* ``plot_label_positions``        where the condyles are in the images (why a fixed guess fails)
* ``plot_error_cdf``              share of points within X px, model vs. baseline vs. human
* ``plot_error_by_group``         errors per side, resolution and hospital
* ``plot_error_vectors``          is the model systematically too high / too far back?
* ``plot_confidence``             does a low confidence warn about a bad point?
* ``image_errors`` + ``plot_image_gallery``   the best / worst images with heatmaps
* ``plot_augmentations``          what the network saw during training
* ``asymmetry_table`` / ``plot_asymmetry``    a derived measurement: condyle height difference
* ``difficulty_factors``          which image properties go together with large errors
* ``plot_model_comparison``       two models point by point
* ``plot_full_target``            the full-image model's input and its two-blob target
* ``plot_guided_inputs``          what the guided model sees: crop + the full model's heatmap
* ``plot_predictions_on_image``   several models' predictions on one X-ray
"""

from pathlib import Path
from typing import Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import stats

from toothfairyvision import landmarks
from toothfairyvision.condyle_data import IMAGENET_MEAN, IMAGENET_STD, CondyleDataset
from toothfairyvision.condyle_train import predict_heatmaps

SIDE_NAMES = {"condyle_right": "right condyle", "condyle_left": "left condyle"}
SIDE_COLORS = {"condyle_right": "tab:red", "condyle_left": "tab:green"}
LABEL_COLOR, PRED_COLOR = "lime", "magenta"


def add_metadata(df: pd.DataFrame, data_dir: Union[str, Path]) -> pd.DataFrame:
    """Add hospital and resolution group (from PanoraDent's image_metadata.csv) to each row."""
    meta = pd.read_csv(Path(data_dir) / "metadata" / "image_metadata.csv")
    meta = meta.rename(columns={"Image_ID": "image"})[["image", "hospital", "resolution_group"]]
    return df.merge(meta, on="image", how="left")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def plot_training_history(history: list[dict], best_epoch: int | None = None):
    """
    Four panels: training loss (log scale), validation mean, capped mean and median error,
    share of validation points within 20 px, and the learning rate schedule.
    """
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))

    axes[0].plot(df["epoch"], df["train_loss"], marker=".", label="train")
    if "val_loss" in df:
        axes[0].plot(df["epoch"], df["val_loss"], marker=".", label="validation")
    axes[0].set_yscale("log")  # the loss drops by orders of magnitude
    axes[0].set_title("Heatmap loss (MSE, log scale)")
    axes[0].legend()

    axes[1].plot(df["epoch"], df["mean_px"], marker=".", label="mean")
    if "mean_capped_px" in df:  # histories from before the capped mean do not have it
        axes[1].plot(df["epoch"], df["mean_capped_px"], marker=".", label="capped mean (picks the epoch)")
    axes[1].plot(df["epoch"], df["median_px"], marker=".", label="median")
    axes[1].set_yscale("log")
    axes[1].set_title("Validation radial error (px, log scale)")
    axes[1].legend()

    axes[2].plot(df["epoch"], 100 * df["within_20px"], marker=".", color="tab:purple")
    axes[2].set_ylim(0, 100)
    axes[2].set_title("Validation points within 20 px (%)")

    if "lr" in df:
        axes[3].plot(df["epoch"], df["lr"], marker=".", color="tab:gray")
    axes[3].set_title("Learning rate (warm-up, then cosine)")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        if best_epoch is not None:
            ax.axvline(best_epoch, color="k", ls="--", lw=1)  # the epoch that was kept
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def plot_label_positions(samples: pd.DataFrame, sizes: list[tuple[int, int]], background: Image.Image):
    """
    All labelled condyle positions, as fractions of the image size, drawn on top of
    one example X-ray. Shows how much the position varies between patients, which
    is why "always guess the average position" (the baseline) is far off.
    """
    fx = samples["x"].to_numpy() / np.array([w for w, _ in sizes])
    fy = samples["y"].to_numpy() / np.array([h for _, h in sizes])
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(background, cmap="gray", extent=(0, 1, 1, 0))
    for side, color in SIDE_COLORS.items():
        mask = (samples["landmark"] == side).to_numpy()
        ax.scatter(fx[mask], fy[mask], s=12, c=color, alpha=0.6, label=SIDE_NAMES[side])
    ax.set_title(f"All {len(samples)} labelled condyle positions (fractions of image size)")
    ax.legend(loc="lower center")
    ax.set_xlabel("x / image width")
    ax.set_ylabel("y / image height")
    plt.show()


# ---------------------------------------------------------------------------
# Error distributions
# ---------------------------------------------------------------------------


def plot_error_cdf(results: dict[str, pd.DataFrame], max_px: float = 60):
    """
    Cumulative error curves: for every distance X on the x-axis, the share of points
    whose error is at most X. A curve further up and to the left is better. The
    dotted lines are the usual thresholds 10 / 20 / 40 px.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    xs = np.linspace(0, max_px, 300)
    for name, df in results.items():
        if df is None or df.empty:
            continue
        errors = np.sort(df["error_px"].to_numpy())
        share = np.searchsorted(errors, xs, side="right") / len(errors)
        ax.plot(xs, 100 * share, label=f"{name} (n={len(errors)})", lw=2)
    for t in (10, 20, 40):
        ax.axvline(t, color="gray", ls=":", lw=1)
    ax.set_xlabel("Radial error (original pixels)")
    ax.set_ylabel("Points within this error (%)")
    ax.set_ylim(0, 101)
    ax.set_title("Cumulative error distribution")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.show()


def plot_error_by_group(df: pd.DataFrame):
    """Box plots of the error per side, per resolution group and per hospital (log scale)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    groups = [
        ("landmark", "Side"),
        ("width", "Image width (resolution group)"),
        ("hospital", "Hospital"),
    ]
    for ax, (column, title) in zip(axes, groups):
        names = sorted(df[column].dropna().unique(), key=str)
        data = [df.loc[df[column] == n, "error_px"] for n in names]
        ax.boxplot(data, showfliers=True)
        ax.set_xticks(range(1, len(names) + 1))
        ax.set_xticklabels([f"{str(n)[:28]}\n(n={len(d)}, median {d.median():.1f})" for n, d in zip(names, data)])
        ax.set_yscale("log")
        ax.set_ylabel("Radial error (px, log)")
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.show()


def plot_error_vectors(df: pd.DataFrame, limit_px: float = 40):
    """
    Where the prediction lies relative to the label, for every point.

    A cloud centred on (0, 0) means no systematic error, only scatter. A shifted
    cloud means a bias (e.g. always a bit too low), which could come from how you
    clicked (for example always on the bright edge vs. just above it).

    The left condyle is shown mirrored, so for both sides "+x" means "towards the
    face" and "-x" "towards the back of the head": the same anatomical direction.
    Points outside the plotted range are counted in the title.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    for ax, side in zip(axes, SIDE_COLORS):
        d = df[df["landmark"] == side]
        dx = (d["x_pred"] - d["x_true"]).to_numpy()
        dy = (d["y_pred"] - d["y_true"]).to_numpy()
        # The right condyle sits at the image's LEFT edge, so the face is to its right: +x already
        # means "towards the face". The left condyle sits at the RIGHT edge, the face is to its
        # left, so its x is flipped to put both panels in the same anatomical frame.
        if side == "condyle_left":
            dx = -dx
        outside = (np.abs(dx) > limit_px) | (np.abs(dy) > limit_px)
        ax.scatter(dx, dy, s=18, alpha=0.6, c=SIDE_COLORS[side])
        ax.scatter([np.median(dx)], [np.median(dy)], marker="x", s=150, c="k", label="median offset")
        ax.axhline(0, color="gray", lw=1)
        ax.axvline(0, color="gray", lw=1)
        ax.set_xlim(-limit_px, limit_px)
        ax.set_ylim(limit_px, -limit_px)  # image convention: +y = down
        ax.set_aspect("equal")
        ax.set_title(f"{SIDE_NAMES[side]}: median offset ({np.median(dx):+.1f}, {np.median(dy):+.1f}) px"
                     f"\n{outside.sum()} point(s) outside the plot")
        ax.set_xlabel("<- towards back of head      prediction - label (px)      towards face ->")
        ax.grid(alpha=0.3)
        ax.legend()
    # The y label reads from bottom to top; the axis is flipped (image convention), so the top is "higher".
    axes[0].set_ylabel("<- prediction lower        (px)        prediction higher ->")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------


def selective_prediction_table(df: pd.DataFrame, coverages=(1.0, 0.98, 0.95, 0.9, 0.8)) -> pd.DataFrame:
    """
    "If we only trust the most confident X % of points, how good are those?"
    For a clinic this is the useful question: points below the cut-off would be
    shown to a human for checking instead of being used automatically.
    """
    ordered = df.sort_values("confidence", ascending=False)
    rows = []
    for c in coverages:
        kept = ordered.head(max(1, int(round(c * len(ordered)))))
        rows.append(
            {
                "kept (most confident)": f"{100 * c:.0f} %",
                "points": len(kept),
                "confidence cut-off": kept["confidence"].min(),
                "mean_px": kept["error_px"].mean(),
                "p90_px": kept["error_px"].quantile(0.9),
                "max_px": kept["error_px"].max(),
            }
        )
    return pd.DataFrame(rows).round(2)


def plot_confidence(df: pd.DataFrame):
    """
    Left: confidence vs. error for every point. If confidence is useful, large errors
    sit at low confidence (bottom-right should be empty).
    Right: mean error of the kept points as the least confident ones are dropped one by one.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for side, color in SIDE_COLORS.items():
        d = df[df["landmark"] == side]
        axes[0].scatter(d["confidence"], d["error_px"], s=18, alpha=0.7, c=color, label=SIDE_NAMES[side])
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Confidence (heatmap peak height)")
    axes[0].set_ylabel("Radial error (px, log)")
    rho, p = stats.spearmanr(df["confidence"], df["error_px"])
    axes[0].set_title(f"Confidence vs. error (Spearman rho = {rho:.2f}, p = {p:.3g})")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    ordered = df.sort_values("confidence", ascending=False)["error_px"].to_numpy()
    kept = np.arange(1, len(ordered) + 1)
    axes[1].plot(100 * kept / len(ordered), np.cumsum(ordered) / kept, lw=2)
    axes[1].set_xlabel("Points kept, most confident first (%)")
    axes[1].set_ylabel("Mean error of the kept points (px)")
    axes[1].set_title("Selective prediction: trust only confident points")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Best / worst images
# ---------------------------------------------------------------------------


def image_errors(df: pd.DataFrame) -> pd.DataFrame:
    """One row per image: mean / max error of its condyles and the lowest confidence."""
    return (
        df.groupby("image")
        .agg(points=("error_px", "size"), mean_error_px=("error_px", "mean"),
             max_error_px=("error_px", "max"), min_confidence=("confidence", "min"), width=("width", "first"))
        .reset_index()
        .sort_values("mean_error_px")
    )


def _crop_picture(tensor: torch.Tensor) -> np.ndarray:
    """Undo the ImageNet normalisation of a crop tensor -> greyscale array in [0, 1] for plotting."""
    # [:3]: a guided crop has a 4th channel (the full model's heatmap); the picture is channels 0-2.
    return (tensor[:3] * IMAGENET_STD + IMAGENET_MEAN)[0].clamp(0, 1).numpy()


@torch.inference_mode()
def plot_image_gallery(
    images: list[str], df: pd.DataFrame, dataset: CondyleDataset, model, device, image_dir: Union[str, Path],
    title: str, flip_test: bool = False, zoom_px: int = 110,
):
    """
    One row per image:
    * left: the whole X-ray with label (green) and prediction (magenta) for both condyles,
    * middle / right: what the network saw for each condyle (its 640 x 640 crop, zoomed
      in around the label; the left condyle's crop is mirrored, as in training) with the
      predicted heatmap on top (yellow = high). A tight bright blob = a sure prediction.
    """
    fig, axes = plt.subplots(len(images), 3, figsize=(16, 3.6 * len(images)),
                             gridspec_kw={"width_ratios": [2.2, 1, 1]}, squeeze=False)
    for row_axes, name in zip(axes, images):
        rows = df[df["image"] == name]
        thumb = landmarks.open_xray(Path(image_dir) / name)  # greyscale, right way up
        ax = row_axes[0]
        ax.imshow(thumb, cmap="gray")
        for r in rows.itertuples():
            ax.scatter([r.x_true], [r.y_true], s=60, facecolors="none", edgecolors=LABEL_COLOR, linewidths=2)
            ax.scatter([r.x_pred], [r.y_pred], s=60, marker="+", c=PRED_COLOR, linewidths=2)
        errs = ", ".join(
            f"{'R' if r.landmark == 'condyle_right' else 'L'} {r.error_px:.0f}px" for r in rows.itertuples()
        )
        ax.set_title(f"{name}  (w {thumb.width})  errors: {errs}", fontsize=10)
        ax.axis("off")

        for ax, side in zip(row_axes[1:], ("condyle_right", "condyle_left")):
            ax.axis("off")
            match = dataset.samples.index[(dataset.samples["image"] == name) & (dataset.samples["landmark"] == side)]
            if len(match) == 0:
                ax.set_title(f"{SIDE_NAMES[side]}: not visible", fontsize=10)
                continue
            index = int(match[0])
            tensor, target, _ = dataset[index]
            heatmap = predict_heatmaps(model, tensor.unsqueeze(0), device, flip_test=flip_test)[0].cpu().numpy()
            crop = dataset.standard_crop(index)
            r = rows[rows["landmark"] == side].iloc[0]
            pu, pv = crop.to_crop(r["x_pred"], r["y_pred"])
            tu, tv = target.tolist()

            size = tensor.shape[-1]
            extent = (0, size, size, 0)  # heatmap and crop share crop-pixel coordinates
            ax.imshow(_crop_picture(tensor), cmap="gray", extent=extent)
            ax.imshow(np.clip(heatmap, 0, None), cmap="inferno", alpha=0.45, extent=extent, vmin=0, vmax=1)
            ax.scatter([tu], [tv], s=90, facecolors="none", edgecolors=LABEL_COLOR, linewidths=2)
            ax.scatter([pu], [pv], s=90, marker="+", c=PRED_COLOR, linewidths=2)
            cu, cv = (tu + pu) / 2, (tv + pv) / 2
            half = max(zoom_px, abs(tu - pu) / 2 + 30, abs(tv - pv) / 2 + 30)
            ax.set_xlim(cu - half, cu + half)
            ax.set_ylim(cv + half, cv - half)
            mirrored = " (mirrored)" if crop.flip else ""
            ax.set_title(f"{SIDE_NAMES[side]}{mirrored}: {r['error_px']:.1f} px, conf {r['confidence']:.2f}",
                         fontsize=10)
    fig.suptitle(f"{title}   (green circle = your label, magenta + = prediction)", fontsize=14, y=1.0)
    plt.tight_layout()
    plt.show()


def plot_augmentations(dataset: CondyleDataset, index: int = 0, n: int = 8):
    """``n`` random training versions of the same crop, with the target point: what augmentation does."""
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 3))
    for ax in axes:
        tensor, target, _ = dataset[index]  # every call draws a new random shift / zoom / intensity
        ax.imshow(_crop_picture(tensor), cmap="gray")
        ax.scatter([target[0]], [target[1]], s=60, facecolors="none", edgecolors=LABEL_COLOR, linewidths=2)
        ax.axis("off")
    row = dataset.samples.iloc[index]
    fig.suptitle(f"{n} augmented training crops of {row['image']} ({SIDE_NAMES[row['landmark']]})", y=1.02)
    plt.show()


# ---------------------------------------------------------------------------
# A derived measurement: condyle height difference
# ---------------------------------------------------------------------------


def asymmetry_table(df: pd.DataFrame, heights: dict[str, int]) -> pd.DataFrame:
    """
    For every image with both condyles: how much higher is one condyle than the other,
    as % of the image height (positive = right condyle lower in the image).

    On a panoramic X-ray a clear height difference usually means the head was tilted
    when the image was taken, or (less often) real asymmetry of the jaw. It is an
    example of what a landmark model is *for*: turning points into a measurement.
    Comparing the measurement from your labels with the one from the predictions
    shows how well the model would serve that purpose.
    """
    rows = []
    for name, d in df.groupby("image"):
        if set(d["landmark"]) != {"condyle_right", "condyle_left"}:
            continue
        by_side = d.set_index("landmark")
        right, left = by_side.loc["condyle_right"], by_side.loc["condyle_left"]
        h = heights[name]
        rows.append(
            {
                "image": name,
                "true_pct": 100 * (right["y_true"] - left["y_true"]) / h,
                "pred_pct": 100 * (right["y_pred"] - left["y_pred"]) / h,
            }
        )
    out = pd.DataFrame(rows)
    out["difference"] = out["pred_pct"] - out["true_pct"]
    return out


def plot_asymmetry(table: pd.DataFrame):
    """Predicted vs. labelled condyle height difference; on the diagonal = perfect agreement."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(table["true_pct"], table["pred_pct"], s=25, alpha=0.75)
    lim = max(table[["true_pct", "pred_pct"]].abs().max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=1)
    r, _ = stats.pearsonr(table["true_pct"], table["pred_pct"])
    mae = table["difference"].abs().median()
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("From your labels (% of image height)")
    ax.set_ylabel("From the predictions (% of image height)")
    ax.set_title(f"Condyle height difference (right - left)\nPearson r = {r:.3f}, median |difference| = {mae:.2f} %")
    ax.grid(alpha=0.3)
    plt.show()


# ---------------------------------------------------------------------------
# What makes an image hard?
# ---------------------------------------------------------------------------


def difficulty_factors(df: pd.DataFrame, dataset: CondyleDataset) -> pd.DataFrame:
    """
    Spearman rank correlation between the error and a few properties of each crop.
    A positive rho = "the larger this property, the larger the error tends to be".
    With ~100 points only fairly strong effects (|rho| > ~0.25) are trustworthy.

    * confidence: the heatmap peak (expected strongly negative)
    * crop_contrast: standard deviation of the crop's grey values (flat, washed-out images?)
    * crop_brightness: mean grey value
    * unusual_position: distance of the label from the average position, in % of width
      (are patients positioned unusually harder?)
    """
    pictures = [_crop_picture(dataset[i][0]) for i in range(len(dataset))]
    props = pd.DataFrame(
        {
            "image": dataset.samples["image"],
            "landmark": dataset.samples["landmark"],
            "crop_contrast": [p.std() for p in pictures],
            "crop_brightness": [p.mean() for p in pictures],
        }
    )
    d = df.merge(props, on=["image", "landmark"])
    fx, fy = d["x_true"] / d["width"], d["y_true"] / d["height"]
    centre = d.assign(fx=fx, fy=fy).groupby("landmark")[["fx", "fy"]].transform("mean")
    d["unusual_position"] = 100 * np.hypot(fx - centre["fx"], (fy - centre["fy"]) * d["height"] / d["width"])

    rows = []
    for column in ("confidence", "crop_contrast", "crop_brightness", "unusual_position"):
        rho, p = stats.spearmanr(d[column], d["error_px"])
        rows.append({"property": column, "spearman_rho": rho, "p_value": p})
    return pd.DataFrame(rows).round(3)


# ---------------------------------------------------------------------------
# Comparing two models
# ---------------------------------------------------------------------------


def plot_model_comparison(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str):
    """
    Point-by-point comparison of two models on the same points (log-log scatter).
    Points below the diagonal: model A is better there. The Wilcoxon signed-rank
    test asks whether one model is better *consistently*, not just on average.
    """
    m = a.merge(b, on=["image", "landmark"], suffixes=("_a", "_b"))
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(m["error_px_b"], m["error_px_a"], s=20, alpha=0.7)
    lo, hi = 0.3, max(m["error_px_a"].max(), m["error_px_b"].max()) * 1.3
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"{name_b} error (px)")
    ax.set_ylabel(f"{name_a} error (px)")
    better = (m["error_px_a"] < m["error_px_b"]).mean()
    p = stats.wilcoxon(m["error_px_a"], m["error_px_b"]).pvalue
    ax.set_title(f"{name_a} better on {100 * better:.0f} % of points\nWilcoxon signed-rank p = {p:.3g}")
    ax.grid(alpha=0.3)
    plt.show()


# ---------------------------------------------------------------------------
# How it works: heatmaps, loss and network shapes
# ---------------------------------------------------------------------------


def plot_target_heatmap(dataset: CondyleDataset, index: int, sigma_px: float, stride: int, zoom_px: int = 60):
    """
    The training target for one crop, in four views:
    1. the crop with your label,
    2. the whole target heatmap (black = 0 almost everywhere, one small bright blob),
    3. a zoom on the blob, with the heatmap value written in a few pixels,
    4. a cut through the blob: the bell curve, with sigma and 2 sigma marked.
    """
    from toothfairyvision.condyle_model import make_target_heatmaps

    tensor, target, _ = dataset[index]
    size = tensor.shape[-1]
    heat = make_target_heatmaps(target.unsqueeze(0), size // stride, sigma_px, stride)[0].numpy()
    u, v = target.tolist()
    extent = (0, size, size, 0)  # draw heatmap pixels in crop-pixel coordinates

    fig, axes = plt.subplots(1, 4, figsize=(22, 5.2), gridspec_kw={"width_ratios": [1, 1, 1, 1.3]})
    axes[0].imshow(_crop_picture(tensor), cmap="gray", extent=extent)
    axes[0].scatter([u], [v], s=80, facecolors="none", edgecolors=LABEL_COLOR, linewidths=2)
    axes[0].set_title(f"Network input: crop {size} x {size}\ngreen = your label ({u:.1f}, {v:.1f})")

    axes[1].imshow(heat, cmap="inferno", extent=extent, vmin=0, vmax=1)
    share = (heat > 0.5).mean() * 100
    axes[1].set_title(f"Target heatmap {heat.shape[1]} x {heat.shape[0]}\n"
                      f"only {share:.2f} % of pixels are above 0.5")

    axes[2].imshow(heat, cmap="inferno", extent=extent, vmin=0, vmax=1)
    axes[2].set_xlim(u - zoom_px, u + zoom_px)
    axes[2].set_ylim(v + zoom_px, v - zoom_px)
    step = max(1, int(round(sigma_px / stride)))  # write a value every sigma
    row, col = int(v // stride), int(u // stride)
    for dr in range(-3, 4):
        for dc in range(-3, 4):
            r, c = row + dr * step, col + dc * step
            if 0 <= r < heat.shape[0] and 0 <= c < heat.shape[1]:
                val = heat[r, c]
                axes[2].text((c + 0.5) * stride, (r + 0.5) * stride, f"{val:.2f}", ha="center", va="center",
                             fontsize=7, color="black" if val > 0.5 else "white")
    axes[2].set_title(f"Zoom: value per pixel (one number every sigma = {sigma_px:g} px)")

    xs = (np.arange(heat.shape[1]) + 0.5) * stride
    axes[3].plot(xs, heat[row], marker=".", lw=1)
    for k, ls in ((1, "--"), (2, ":")):
        for sgn in (-1, 1):
            axes[3].axvline(u + sgn * k * sigma_px, color="gray", ls=ls, lw=1)
    axes[3].axvline(u, color=LABEL_COLOR, lw=2)
    axes[3].set_xlim(u - 4 * sigma_px, u + 4 * sigma_px)
    axes[3].set_xlabel("x in the crop (px)")
    axes[3].set_ylabel("target value")
    axes[3].set_title("Cut through the blob: exp(-d² / (2 sigma²))\n"
                      "-- 1 sigma (value 0.61),  ... 2 sigma (value 0.14)")
    axes[3].grid(alpha=0.3)
    for ax in axes[:3]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def loss_examples(size: int, sigma_px: float, stride: int) -> pd.DataFrame:
    """
    The loss (MSE) of some hand-made "predictions" against one target heatmap, to get a
    feeling for the numbers in the training log:

    * the perfect prediction (loss 0),
    * the right blob, shifted by 2 .. 32 px (the loss grows with the distance, then saturates:
      once the blobs no longer overlap, "a bit wrong" and "very wrong" cost the same),
    * an all-black heatmap ("there is no condyle anywhere"): already a SMALL loss, because
      the target is black almost everywhere; a model must get clearly below this number,
    * a blob in the right place but twice as wide (unsure), or half as high.
    """
    from toothfairyvision.condyle_model import make_target_heatmaps

    hs = size // stride
    point = torch.tensor([[size / 2, size / 2]])
    target = make_target_heatmaps(point, hs, sigma_px, stride)

    def mse(pred):
        return torch.mean((pred - target) ** 2).item()

    rows = [("perfect prediction", mse(target))]
    for shift in (2, 4, 8, 16, 32):
        moved = make_target_heatmaps(point + torch.tensor([[shift, 0.0]]), hs, sigma_px, stride)
        rows.append((f"right shape, {shift} px off", mse(moved)))
    rows.append(("all black (predicts nothing)", mse(torch.zeros_like(target))))
    rows.append(("right place, twice as wide", mse(make_target_heatmaps(point, hs, 2 * sigma_px, stride))))
    rows.append(("right place, half as high", mse(0.5 * target)))
    df = pd.DataFrame(rows, columns=["prediction", "loss (MSE)"])
    df["relative to all black"] = df["loss (MSE)"] / mse(torch.zeros_like(target))
    return df


@torch.inference_mode()
def network_shapes(model, size: int) -> pd.DataFrame:
    """
    Push one (blank) crop through the network on the CPU and record, for every block,
    the shape of its output and its number of trainable weights. Read it top to bottom:
    the encoder makes the maps smaller and deeper, the decoder bigger and thinner.
    """
    import copy

    model = copy.deepcopy(model).cpu().eval()  # a copy, so the real model stays on the GPU
    rows, hooks = [], []
    for name, module in model.named_children():
        def hook(_module, _inputs, output, name=name, module=module):
            rows.append({
                "block": name,
                "output (channels x height x width)": " x ".join(str(s) for s in output.shape[1:]),
                "weights": sum(p.numel() for p in module.parameters()),
            })
        hooks.append(module.register_forward_hook(hook))
    model(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    df = pd.DataFrame(rows)
    df["weights"] = df["weights"].map("{:,}".format)
    return df


@torch.inference_mode()
def plot_prediction_vs_target(model, dataset: CondyleDataset, index: int, device, sigma_px: float,
                              zoom_px: int = 60):
    """
    After training: the predicted heatmap next to the target for one validation crop, and
    both cut along the row through your label. A good prediction has the same bell shape;
    its peak height is the confidence.
    """
    from toothfairyvision.condyle_model import decode_heatmaps, make_target_heatmaps

    tensor, target, _ = dataset[index]
    size = tensor.shape[-1]
    stride = model.stride
    pred = predict_heatmaps(model, tensor.unsqueeze(0), device)[0].cpu()
    goal = make_target_heatmaps(target.unsqueeze(0), size // stride, sigma_px, stride)[0]
    (pu, pv), conf = (x[0] for x in decode_heatmaps(pred.unsqueeze(0), stride))
    u, v = target.tolist()
    extent = (0, size, size, 0)

    fig, axes = plt.subplots(1, 4, figsize=(22, 5.2), gridspec_kw={"width_ratios": [1, 1, 1, 1.3]})
    axes[0].imshow(_crop_picture(tensor), cmap="gray", extent=extent)
    axes[0].scatter([u], [v], s=80, facecolors="none", edgecolors=LABEL_COLOR, linewidths=2)
    axes[0].scatter([pu], [pv], s=80, marker="+", c=PRED_COLOR, linewidths=2)
    axes[0].set_xlim(u - 3 * zoom_px, u + 3 * zoom_px)
    axes[0].set_ylim(v + 3 * zoom_px, v - 3 * zoom_px)
    axes[0].set_title("Crop (zoomed): green = label, magenta = prediction")
    for ax, heat, title in ((axes[1], goal, "Target"), (axes[2], pred, "Prediction")):
        ax.imshow(heat.numpy(), cmap="inferno", extent=extent, vmin=0, vmax=1)
        ax.set_xlim(u - zoom_px, u + zoom_px)
        ax.set_ylim(v + zoom_px, v - zoom_px)
        ax.set_title(f"{title} heatmap (zoom)")
    for ax in axes[:3]:
        ax.axis("off")

    row = int(v // stride)
    xs = (np.arange(goal.shape[1]) + 0.5) * stride
    axes[3].plot(xs, goal[row].numpy(), label="target", lw=2)
    axes[3].plot(xs, pred[row].numpy(), label="prediction", lw=2)
    axes[3].axvline(u, color=LABEL_COLOR, lw=1)
    axes[3].axvline(pu.item(), color=PRED_COLOR, lw=1)
    axes[3].set_xlim(u - 4 * sigma_px, u + 4 * sigma_px)
    axes[3].set_xlabel("x in the crop (px)")
    axes[3].set_title(f"Cut along the label's row: peak = confidence {conf.item():.2f}, "
                      f"error {np.hypot(pu.item() - u, pv.item() - v):.1f} crop px")
    axes[3].grid(alpha=0.3)
    axes[3].legend()
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Full-image and guided models (condyle_full.py, condyle_guided.py)
# ---------------------------------------------------------------------------


def plot_full_target(dataset, index: int, sigma_px: float):
    """
    One training X-ray of the full-image model as the network gets it (resized to 1280 x 640),
    and its target: ONE heatmap with a Gaussian blob on each condyle (``heatmaps: shared``).
    """
    from toothfairyvision.condyle_model import make_target_heatmaps

    tensor, points, _ = dataset[index]
    _, h, w = tensor.shape
    labelled = points[~torch.isnan(points).any(dim=1)]
    target = make_target_heatmaps(labelled, (h, w), sigma_px, 1).max(dim=0).values
    fig, axes = plt.subplots(1, 2, figsize=(18, 4.8))
    axes[0].imshow(_crop_picture(tensor), cmap="gray")
    axes[0].set_title(f"Input: {dataset.images[index]}, stretched to {w} x {h}")
    axes[1].imshow(target.numpy(), cmap="inferno", vmin=0, vmax=1)
    axes[1].axvline(w / 2, color="white", ls="--", lw=1)
    axes[1].set_title("Target: one heatmap, two blobs (dashed: left half = right condyle, right half = left)")
    for ax in axes:
        ax.scatter(labelled[:, 0], labelled[:, 1], s=120, facecolors="none", edgecolors=LABEL_COLOR, linewidths=1.5)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def plot_guided_inputs(dataset: CondyleDataset, indices: list[int]):
    """
    What the guided model sees for a few crops: the X-ray crop, the full model's heatmap cut
    out the same way (4th channel), and both on top of each other with your label.
    """
    fig, axes = plt.subplots(len(indices), 3, figsize=(12, 4 * len(indices)), squeeze=False)
    for row_axes, index in zip(axes, indices):
        tensor, target, _ = dataset[index]
        picture, hint = _crop_picture(tensor), tensor[3].numpy()
        row = dataset.samples.iloc[index]
        row_axes[0].imshow(picture, cmap="gray")
        row_axes[0].set_title(f"{row['image']}, {SIDE_NAMES[row['landmark']]}: crop (channels 1-3)", fontsize=10)
        row_axes[1].imshow(hint, cmap="inferno", vmin=0, vmax=1)
        row_axes[1].set_title(f"full model's heatmap (channel 4), peak {hint.max():.2f}", fontsize=10)
        row_axes[2].imshow(picture, cmap="gray")
        row_axes[2].imshow(hint, cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        row_axes[2].scatter([target[0]], [target[1]], s=90, facecolors="none", edgecolors=LABEL_COLOR, linewidths=2)
        row_axes[2].set_title("both + your label (green)", fontsize=10)
        for ax in row_axes:
            ax.axis("off")
    plt.tight_layout()
    plt.show()


def plot_predictions_on_image(name: str, predictions: dict[str, pd.DataFrame], image_dir: Union[str, Path],
                              zoom_px: int = 150):
    """
    Several models' predictions on one X-ray: the whole image, and both condyles zoomed in
    (the zoom grows until every prediction fits). Circle = your label, + = a model.
    """
    image = landmarks.open_xray(Path(image_dir) / name)
    colors = dict(zip(predictions, ["tab:orange", "tab:blue", "magenta", "tab:cyan"]))
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.2), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    for ax in axes:
        ax.imshow(image, cmap="gray")
        ax.axis("off")
    for ax, side in zip(axes[1:], ("condyle_right", "condyle_left")):
        ax.set_title(SIDE_NAMES[side], fontsize=10)
    errors = []
    for model_name, df in predictions.items():
        rows = df[df["image"] == name]
        for r in rows.itertuples():
            for ax in (axes[0], axes[1 if r.landmark == "condyle_right" else 2]):
                ax.scatter([r.x_pred], [r.y_pred], s=140, marker="+", c=colors[model_name], linewidths=2.5,
                           label=model_name)
        errors.append(f"{model_name}: " + ", ".join(
            f"{'R' if r.landmark == 'condyle_right' else 'L'} {r.error_px:.0f}" for r in rows.itertuples()))
    labels = next(iter(predictions.values()))
    labels = labels[labels["image"] == name]
    for r in labels.itertuples():
        side_ax = axes[1 if r.landmark == "condyle_right" else 2]
        for ax in (axes[0], side_ax):
            ax.scatter([r.x_true], [r.y_true], s=160, facecolors="none", edgecolors=LABEL_COLOR, linewidths=2)
        preds = [df[(df["image"] == name) & (df["landmark"] == r.landmark)] for df in predictions.values()]
        xs = [r.x_true] + [p["x_pred"].iloc[0] for p in preds if len(p)]
        ys = [r.y_true] + [p["y_pred"].iloc[0] for p in preds if len(p)]
        half = max(zoom_px, (max(xs) - min(xs)) / 2 + 60, (max(ys) - min(ys)) / 2 + 60)
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        side_ax.set_xlim(cx - half, cx + half)
        side_ax.set_ylim(cy + half, cy - half)
    handles, names = axes[0].get_legend_handles_labels()
    unique = dict(zip(names, handles))
    axes[0].legend(unique.values(), unique.keys(), loc="lower left", fontsize=9)
    axes[0].set_title(f"{name}   errors (px)   " + "   |   ".join(errors), fontsize=10)
    plt.tight_layout()
    plt.show()
