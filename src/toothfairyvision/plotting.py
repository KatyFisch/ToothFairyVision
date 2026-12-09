"""
Plotting and evaluation helpers for the detection notebooks.

* ``plot_objects``: draw ground truth (green) and predictions (red) on images.
* ``evaluate_detector``: COCO metrics, confusion matrix, per-class P/R/F1 + plots.
* ``plot_training_history``: loss and validation-mAP curves from ``training.fit``.
* ``plot_froc`` / ``plot_threshold_sweep``: plots for the metrics in ``metrics.py``.
"""

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from toothfairyvision.metrics import froc


def plot_objects(class_names, labels=None, predictions=None, NUM_IMAGES=1, CONF_THRESHOLD=0.5, image_paths=None):
    """
    Draw ground-truth boxes (green) and predicted boxes (red) on the first NUM_IMAGES images.

    The image is read from disk, so you need either ``labels`` (whose dicts contain
    "image_path") or an explicit list ``image_paths``. Predictions with a score
    below CONF_THRESHOLD are not drawn.
    """
    if image_paths is None:
        if labels is None:
            raise ValueError("Pass `labels` (with 'image_path') or `image_paths` so the images can be loaded.")
        image_paths = [t["image_path"] for t in labels]

    fig, axes = plt.subplots(
        NUM_IMAGES, 1,
        figsize=(12, NUM_IMAGES * 6)
    )

    if NUM_IMAGES == 1:
        axes = [axes]

    for n, ax in enumerate(axes):

        image_path = image_paths[n]

        with Image.open(image_path) as image:
            img = np.array(image.convert("RGB"))

        # Display image
        ax.imshow(img)

        # Ground-truth boxes (green)
        if labels is not None:
            for box, label in zip(labels[n]["boxes"], labels[n]["labels"]):

                x_min, y_min, x_max, y_max = box.tolist()

                rect = patches.Rectangle(
                    (x_min, y_min),
                    x_max - x_min,
                    y_max - y_min,
                    linewidth=1.5,
                    edgecolor="lime",
                    facecolor="none"
                )
                ax.add_patch(rect)
                ax.text(
                    x_min, y_max,
                    f"{class_names.get(label.item(), label.item())}",
                    color="black",
                    fontsize=6,
                    bbox={"facecolor": "lime", "alpha": 0.7, 'mutation_aspect':0.1}
                )

        # Predicted boxes (red)
        if predictions is not None:
            for box, label, score in zip(
                predictions[n]["boxes"], predictions[n]["labels"], predictions[n]["scores"]
            ):

                if score < CONF_THRESHOLD:
                    continue

                x_min, y_min, x_max, y_max = box.tolist()

                rect = patches.Rectangle(
                    (x_min, y_min),
                    x_max - x_min,
                    y_max - y_min,
                    linewidth=1.5,
                    edgecolor="red",
                    facecolor="none"
                )
                ax.add_patch(rect)

                ax.text(
                    x_min, y_min,
                    f"{class_names.get(label.item(), label.item())}: {score:.2f}",
                    color="black",
                    fontsize=6,
                    bbox={"facecolor": "red", "alpha": 0.7, 'mutation_aspect':0.1}
                )

        ax.axis("off")

        ax.set_title("Ground truth: green | Predictions: red")


        
def evaluate_detector(
    all_targets,
    all_predictions,
    class_names=None,
    iou_threshold=0.5,
    score_threshold=0.5,
    class_ids=None,
    show_plots=True,
):
    """
    Evaluate an object detection model.

    Parameters
    ----------
    all_targets : list
        Ground truth dictionaries with 'boxes' and 'labels'.

    all_predictions : list
        Prediction dictionaries with 'boxes', 'labels' and 'scores'.

    class_names : dict, optional
        Mapping from class IDs to class names.
        Example: {1: "caries", 2: "filling"}

    iou_threshold : float
        IoU threshold for matching predictions to ground truth.

    score_threshold : float
        Minimum prediction confidence for the confusion matrix
        and precision/recall/F1 calculations.

    class_ids : list of int, optional
        Only evaluate these classes (e.g. the 7 PanoraDent target classes).
        Boxes and predictions of all other classes are dropped first.

    show_plots : bool
        Set to False to only compute and print the numbers.

    Note: the confusion matrix matches boxes *regardless of class* (so it can show
    which class a box was confused with). Its precision/recall therefore differ
    slightly from the class-aware numbers in ``metrics.threshold_sweep``.

    Returns
    -------
    dict
        Contains COCO metrics, per-class metrics,
        confusion matrix, and plots.
    """

    # --------------------------------------------------
    # 1. Prepare data
    # --------------------------------------------------

    targets = []
    predictions = []

    for target, pred in zip(all_targets, all_predictions):

        # Optionally keep only the classes we want to evaluate.
        if class_ids is not None:
            t_keep = torch.isin(target["labels"].cpu(), torch.tensor(list(class_ids)))
            p_keep = torch.isin(pred["labels"].cpu(), torch.tensor(list(class_ids)))
            target = {k: target[k].cpu()[t_keep] for k in ("boxes", "labels")}
            pred = {k: pred[k].cpu()[p_keep] for k in ("boxes", "labels", "scores")}

        targets.append({
            "boxes": target["boxes"].detach().cpu().float(),
            "labels": target["labels"].detach().cpu().long()
        })

        predictions.append({
            "boxes": pred["boxes"].detach().cpu().float(),
            "labels": pred["labels"].detach().cpu().long(),
            "scores": pred["scores"].detach().cpu().float()
        })

    # Determine classes
    classes = sorted(set(
        torch.cat([t["labels"] for t in targets]).tolist()
        + torch.cat([p["labels"] for p in predictions]).tolist()
    ))

    if class_names is None:
        class_names = {c: f"Class {c}" for c in classes}

    names = [class_names.get(c, f"Class {c}") for c in classes]

    # --------------------------------------------------
    # 2. COCO metrics
    # --------------------------------------------------

    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        class_metrics=True
    )

    metric.update(predictions, targets)

    coco = metric.compute()

    coco_metrics = {
        "mAP": coco["map"].item(),
        "mAP50": coco["map_50"].item(),
        "mAP75": coco["map_75"].item(),
        "mAR@100": coco["mar_100"].item(),
        "mAR@10": coco["mar_10"].item(),
        "mAR@1": coco["mar_1"].item(),
    }

    print("\n========== COCO METRICS ==========")

    for name, value in coco_metrics.items():
        print(f"{name:15s}: {value:.4f}")

    # Per-class AP
    ap_per_class = coco["map_per_class"].cpu().numpy()
    ap_classes = coco["classes"].cpu().numpy()

    # AP = -1 is torchmetrics' code for "no ground-truth box of this class" (undefined),
    # so we store NaN instead; the overall mAP above already ignores those classes.
    ap_dict = {
        class_names.get(int(c), f"Class {c}"): float(ap) if ap >= 0 else np.nan
        for c, ap in zip(np.atleast_1d(ap_classes), np.atleast_1d(ap_per_class))
    }

    ap_df = pd.DataFrame({
        "Class": list(ap_dict.keys()),
        "AP": list(ap_dict.values())
    })

    print("\n========== PER-CLASS AP ==========")
    print(ap_df.to_string(index=False))

    # --------------------------------------------------
    # 3. IoU-based matching for confusion matrix
    # --------------------------------------------------

    def calculate_iou(boxes1, boxes2):

        if len(boxes1) == 0 or len(boxes2) == 0:
            return torch.zeros((len(boxes1), len(boxes2)))

        lt = torch.maximum(
            boxes1[:, None, :2],
            boxes2[None, :, :2]
        )

        rb = torch.minimum(
            boxes1[:, None, 2:],
            boxes2[None, :, 2:]
        )

        wh = (rb - lt).clamp(min=0)

        intersection = wh[..., 0] * wh[..., 1]

        area1 = (
            (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0)
            * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
        )

        area2 = (
            (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0)
            * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
        )

        union = area1[:, None] + area2[None, :] - intersection

        return intersection / union.clamp(min=1e-8)

    # Background is represented by 0
    confusion = np.zeros(
        (len(classes) + 1, len(classes) + 1),
        dtype=int
    )

    class_to_idx = {c: i + 1 for i, c in enumerate(classes)}

    for target, pred in zip(targets, predictions):

        gt_boxes = target["boxes"]
        gt_labels = target["labels"]

        keep = pred["scores"] >= score_threshold

        pred_boxes = pred["boxes"][keep]
        pred_labels = pred["labels"][keep]

        ious = calculate_iou(gt_boxes, pred_boxes)

        # Greedy matching, prioritising highest IoU
        matched_gt = set()
        matched_pred = set()

        if ious.numel() > 0:

            pairs = torch.argsort(
                ious.flatten(),
                descending=True
            )

            for pair in pairs:

                gt_idx = (pair // len(pred_boxes)).item()
                pred_idx = (pair % len(pred_boxes)).item()

                if ious[gt_idx, pred_idx] < iou_threshold:
                    break

                if gt_idx in matched_gt or pred_idx in matched_pred:
                    continue

                matched_gt.add(gt_idx)
                matched_pred.add(pred_idx)

                gt_class = class_to_idx[gt_labels[gt_idx].item()]
                pred_class = class_to_idx[pred_labels[pred_idx].item()]

                confusion[gt_class, pred_class] += 1

        # Unmatched ground truth = false negative
        for i in range(len(gt_labels)):

            if i not in matched_gt:
                gt_class = class_to_idx[gt_labels[i].item()]
                confusion[gt_class, 0] += 1

        # Unmatched prediction = false positive
        for i in range(len(pred_labels)):

            if i not in matched_pred:
                pred_class = class_to_idx[pred_labels[i].item()]
                confusion[0, pred_class] += 1

    # --------------------------------------------------
    # 4. Precision, recall, F1
    # --------------------------------------------------

    tp = np.diag(confusion)[1:]

    fp = confusion[:, 1:].sum(axis=0) - tp
    fn = confusion[1:, :].sum(axis=1) - tp

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)

    f1 = (
        2 * precision * recall
        / np.maximum(precision + recall, 1e-10)
    )

    per_class_df = pd.DataFrame({
        "Class": names,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "AP": [
            ap_dict.get(name, np.nan) for name in names
        ]
    })

    print("\n========== PER-CLASS METRICS ==========")
    print(per_class_df.round(4).to_string(index=False))

    # Macro averages
    macro_metrics = {
        "Precision": precision.mean(),
        "Recall": recall.mean(),
        "F1": f1.mean()
    }

    print("\n========== MACRO AVERAGES ==========")

    for name, value in macro_metrics.items():
        print(f"{name:15s}: {value:.4f}")

    # --------------------------------------------------
    # 5. Graphics
    # --------------------------------------------------

    matrix_labels = ["Background"] + names

    if show_plots:
        _plot_evaluation(confusion, matrix_labels, names, ap_dict, precision, recall, f1, iou_threshold)

    # --------------------------------------------------
    # 6. Return everything
    # --------------------------------------------------

    return {
        "coco_metrics": coco_metrics,
        "per_class": per_class_df,
        "macro_metrics": macro_metrics,
        "confusion_matrix": confusion,
        "class_names": matrix_labels,
        "ap_per_class": ap_dict
    }


def _plot_evaluation(confusion, matrix_labels, names, ap_dict, precision, recall, f1, iou_threshold):
    """The three plots of ``evaluate_detector`` (moved here so they can be switched off)."""

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(confusion, cmap="Blues")

    ax.set_xticks(range(len(matrix_labels)))
    ax.set_yticks(range(len(matrix_labels)))

    ax.set_xticklabels(matrix_labels, rotation=45, ha="right")
    ax.set_yticklabels(matrix_labels)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Detection Confusion Matrix (IoU ≥ {iou_threshold})")

    for i in range(confusion.shape[0]):
        for j in range(confusion.shape[1]):
            ax.text(
                j, i, confusion[i, j],
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()

    # Per-class AP
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(names, [
        ap_dict.get(name, 0) for name in names
    ])

    ax.set_ylabel("Average Precision")
    ax.set_title("Average Precision per Class")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.show()

    # Precision, Recall and F1
    fig, ax = plt.subplots(figsize=(12, 5))

    x = np.arange(len(names))
    width = 0.25

    ax.bar(x - width, precision, width, label="Precision")
    ax.bar(x, recall, width, label="Recall")
    ax.bar(x + width, f1, width, label="F1")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Precision, Recall and F1 per Class")
    ax.legend()

    plt.tight_layout()
    plt.show()


def plot_training_history(history):
    """
    Plot the curves recorded by ``training.fit``.

    ``history`` is a list with one dict per epoch, e.g.
    ``{"epoch": 1, "lr": ..., "train_loss_classifier": ..., "val_loss_classifier": ...,
    "val_map_50": ...}``. Loss components are plotted for train vs. validation;
    the last panel shows the validation mAP that is used to pick the best epoch.
    """
    df = pd.DataFrame(history)
    loss_names = ["total", "loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, name in zip(axes.flat, loss_names):
        ax.plot(df["epoch"], df[f"train_{name}"], marker="o", label="Train")
        if f"val_{name}" in df:
            ax.plot(df["epoch"], df[f"val_{name}"], marker="o", label="Validation")
        ax.set_title(name.replace("_", " ").title())
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)
        ax.legend()

    # Sixth panel: validation mAP (target classes) per epoch.
    ax = axes.flat[5]
    for col, label in [("val_map_50", "mAP@0.5"), ("val_map", "mAP@[.5:.95]")]:
        if col in df:
            ax.plot(df["epoch"], df[col], marker="o", label=label)
    ax.set_title("Validation mAP (target classes)")
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.suptitle("Training history", fontsize=15)
    plt.tight_layout()
    plt.show()


def plot_froc(targets, predictions, class_names, class_ids, iou_threshold=0.5, max_fp_per_image=3):
    """
    FROC curves (sensitivity vs. false positives per image), one line per class.

    Read it like this: "if we accept on average 1 false alarm per radiograph,
    the model finds X% of all caries lesions".
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    for class_id in class_ids:
        fp_per_image, sensitivity, _ = froc(targets, predictions, class_id, iou_threshold)
        keep = fp_per_image <= max_fp_per_image
        ax.plot(fp_per_image[keep], sensitivity[keep], label=class_names.get(class_id, str(class_id)))
    ax.set_xlabel("Average false positives per image")
    ax.set_ylabel("Sensitivity (fraction of boxes found)")
    ax.set_title(f"FROC (IoU >= {iou_threshold})")
    ax.set_xlim(0, max_fp_per_image)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_threshold_sweep(sweep, chosen_threshold=None):
    """
    Plot F1 against the score threshold for each class (output of ``metrics.threshold_sweep``),
    plus the macro-F1 (black) and the chosen threshold (dashed line).
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    for class_name, group in sweep.groupby("Class"):
        ax.plot(group["threshold"], group["f1"], alpha=0.6, label=class_name)
    macro = sweep.groupby("threshold")["f1"].mean()
    ax.plot(macro.index, macro.values, color="black", linewidth=2.5, label="Macro F1")
    if chosen_threshold is not None:
        ax.axvline(chosen_threshold, color="black", linestyle="--", label=f"chosen = {chosen_threshold:.2f}")
    ax.set_xlabel("Score threshold")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1)
    ax.set_title("F1 vs. score threshold (validation set)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.show()
