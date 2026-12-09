"""
Detection metrics beyond plain mAP.

All functions take the same inputs as ``plotting.evaluate_detector``:

* ``targets``: list of dicts with "boxes" [N, 4] (xyxy pixels) and "labels" [N]
* ``predictions``: list of dicts with "boxes", "labels" and "scores"

one entry per image, in the same order.

What is computed and why
------------------------
* ``compute_map``: COCO-style mAP, optionally restricted to a subset of classes
  (we report the 7 PanoraDent target classes as the headline number).
* ``match_detections``: for one class, decides which predictions are true
  positives (TP) at an IoU threshold. Everything below builds on it.
* ``threshold_sweep`` / ``choose_score_threshold``: precision, recall and F1 for
  many confidence thresholds, so the threshold is *chosen on the validation set*
  instead of being fixed at 0.5.
* ``froc``: Free-response ROC, the standard curve in medical lesion detection:
  sensitivity (fraction of findings found) vs. average false positives per image.
  "Sensitivity at 1 FP/image" is easier for a clinician to interpret than AP.
* ``image_level_metrics``: does the image contain the finding at all? Sensitivity,
  specificity and AUROC per class, the way a screening tool would be judged.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.ops import box_iou


def _to_cpu(targets, predictions):
    """Detach everything and move to CPU so metrics never run on the GPU."""
    t = [{"boxes": x["boxes"].detach().cpu().float(), "labels": x["labels"].detach().cpu().long()} for x in targets]
    p = [
        {
            "boxes": x["boxes"].detach().cpu().float(),
            "labels": x["labels"].detach().cpu().long(),
            "scores": x["scores"].detach().cpu().float(),
        }
        for x in predictions
    ]
    return t, p


def filter_classes(targets, predictions, class_ids):
    """Keep only boxes/predictions whose label is in ``class_ids`` (e.g. the 7 target classes)."""
    targets, predictions = _to_cpu(targets, predictions)
    keep_ids = torch.tensor(list(class_ids))

    def keep(d):
        mask = torch.isin(d["labels"], keep_ids)
        return {k: v[mask] for k, v in d.items()}

    return [keep(t) for t in targets], [keep(p) for p in predictions]


def compute_map(targets, predictions, class_names: dict, class_ids=None) -> dict:
    """
    COCO mAP via torchmetrics.

    Because AP is computed per class and then averaged, restricting to
    ``class_ids`` gives exactly the mean AP over those classes.

    Returns a dict with "map", "map_50", "map_75", "mar_100" and "per_class"
    (a dict class name -> AP@[0.5:0.95]).

    A class that has predictions but no ground-truth box in this split (e.g. Cyst
    in the test set) has no defined AP. torchmetrics reports it as -1 and leaves it
    out of the mean; we turn the -1 into NaN so it cannot be mistaken for a score.
    """
    if class_ids is not None:
        targets, predictions = filter_classes(targets, predictions, class_ids)
    else:
        targets, predictions = _to_cpu(targets, predictions)

    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
    metric.update(predictions, targets)
    result = metric.compute()

    per_class = {
        class_names.get(int(c), f"Class {int(c)}"): float(ap) if ap >= 0 else float("nan")
        for c, ap in zip(result["classes"].flatten(), result["map_per_class"].flatten())
    }
    return {
        "map": float(result["map"]),
        "map_50": float(result["map_50"]),
        "map_75": float(result["map_75"]),
        "mar_100": float(result["mar_100"]),
        "per_class": per_class,
    }


def match_detections(targets, predictions, class_id: int, iou_threshold: float = 0.5):
    """
    Match the predictions of one class to the ground truth of that class.

    For every image, predictions are visited from highest to lowest score; each
    one is a TP if it overlaps a not-yet-matched ground-truth box with
    IoU >= ``iou_threshold``, otherwise it is a FP (a duplicate detection of an
    already-found box also counts as FP). This is the usual VOC/COCO rule.

    Returns
    -------
    scores : np.ndarray of all prediction scores of this class (all images)
    is_tp : np.ndarray of bools, same length
    n_gt : total number of ground-truth boxes of this class
    """
    targets, predictions = _to_cpu(targets, predictions)
    all_scores, all_tp, n_gt = [], [], 0

    for target, pred in zip(targets, predictions):
        gt_boxes = target["boxes"][target["labels"] == class_id]
        mask = pred["labels"] == class_id
        p_boxes, p_scores = pred["boxes"][mask], pred["scores"][mask]
        n_gt += len(gt_boxes)

        order = torch.argsort(p_scores, descending=True)
        p_boxes, p_scores = p_boxes[order], p_scores[order]
        tp = np.zeros(len(p_boxes), dtype=bool)

        if len(gt_boxes) > 0 and len(p_boxes) > 0:
            ious = box_iou(p_boxes, gt_boxes)  # [num_pred, num_gt]
            gt_taken = torch.zeros(len(gt_boxes), dtype=torch.bool)
            for i in range(len(p_boxes)):
                candidate_ious = ious[i].clone()
                candidate_ious[gt_taken] = -1  # a GT box can only be found once
                best = int(candidate_ious.argmax())
                if candidate_ious[best] >= iou_threshold:
                    tp[i] = True
                    gt_taken[best] = True

        all_scores.append(p_scores.numpy())
        all_tp.append(tp)

    scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
    is_tp = np.concatenate(all_tp) if all_tp else np.zeros(0, dtype=bool)
    return scores, is_tp, n_gt


def threshold_sweep(targets, predictions, class_names: dict, class_ids, thresholds=None, iou_threshold=0.5):
    """
    Precision / recall / F1 per class for a range of score thresholds.

    Returns a long-format DataFrame with columns
    ``Class, threshold, TP, FP, FN, precision, recall, f1``.
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    rows = []
    for class_id in class_ids:
        scores, is_tp, n_gt = match_detections(targets, predictions, class_id, iou_threshold)
        for t in thresholds:
            kept = scores >= t
            tp = int(is_tp[kept].sum())
            fp = int(kept.sum() - tp)
            fn = n_gt - tp
            precision = tp / max(tp + fp, 1)
            recall = tp / max(n_gt, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-10)
            rows.append(
                {
                    "Class": class_names.get(class_id, f"Class {class_id}"),
                    "threshold": float(t),
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }
            )
    return pd.DataFrame(rows)


def choose_score_threshold(sweep: pd.DataFrame) -> float:
    """
    Pick the single score threshold with the highest macro-F1 (F1 averaged over classes).

    Use this on the *validation* sweep only, then apply the chosen threshold to
    the test set; choosing it on the test set would make the test result optimistic.
    """
    macro_f1 = sweep.groupby("threshold")["f1"].mean()
    return float(macro_f1.idxmax())


def froc(targets, predictions, class_id: int, iou_threshold: float = 0.5):
    """
    Free-response ROC curve for one class.

    Lowering the score threshold step by step, we record
      sensitivity = TP / number of ground-truth boxes
      FP per image = FP / number of images
    Returns ``(fp_per_image, sensitivity, thresholds)`` as numpy arrays.
    """
    scores, is_tp, n_gt = match_detections(targets, predictions, class_id, iou_threshold)
    order = np.argsort(-scores)
    tp_cum = np.cumsum(is_tp[order])
    fp_cum = np.cumsum(~is_tp[order])
    n_images = len(targets)
    return fp_cum / max(n_images, 1), tp_cum / max(n_gt, 1), scores[order]


def sensitivity_at_fp(
    targets, predictions, class_names: dict, class_ids, fp_rates=(0.25, 0.5, 1, 2), iou_threshold=0.5
):
    """
    Table of FROC operating points: the best sensitivity reachable while keeping
    the average number of false positives per image at or below each rate.

    Note: the maximum reachable sensitivity is limited by how many boxes the
    model outputs at all (100 per image by default, minimum score 0.05).
    """
    rows = []
    for class_id in class_ids:
        fp_per_image, sens, _ = froc(targets, predictions, class_id, iou_threshold)
        row = {"Class": class_names.get(class_id, f"Class {class_id}")}
        for rate in fp_rates:
            ok = fp_per_image <= rate
            row[f"sens@{rate}FP"] = float(sens[ok].max()) if ok.any() else 0.0
        rows.append(row)
    df = pd.DataFrame(rows)
    # Add the macro average as the last row.
    mean_row = {"Class": "Mean"} | {c: df[c].mean() for c in df.columns if c != "Class"}
    return pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)


def image_level_metrics(targets, predictions, class_names: dict, class_ids, score_threshold: float):
    """
    Image-level ("does this radiograph show the finding?") metrics per class.

    * An image is *positive* for a class if it has at least one ground-truth box of it.
    * The model says *positive* if it has at least one prediction of that class with
      score >= ``score_threshold``.
    * AUROC uses the highest score of that class in the image (0 if none) and does
      not depend on the threshold.

    Caveat from the dataset README: some findings (e.g. Periodontal Pocket) were
    only labelled in one hospital, so "no box" is not always a true negative.
    That is one reason we restrict this to the 7 target classes.
    """
    targets, predictions = _to_cpu(targets, predictions)
    rows = []
    for class_id in class_ids:
        y_true = np.array([bool((t["labels"] == class_id).any()) for t in targets])
        # Highest score of this class in each image (0 if the class was not predicted at all).
        max_score = np.array(
            [
                float(p["scores"][p["labels"] == class_id].max()) if (p["labels"] == class_id).any() else 0.0
                for p in predictions
            ]
        )
        y_pred = max_score >= score_threshold

        tp = int((y_true & y_pred).sum())
        fn = int((y_true & ~y_pred).sum())
        tn = int((~y_true & ~y_pred).sum())
        fp = int((~y_true & y_pred).sum())
        # AUROC is undefined if all images are positive (or all negative).
        auroc = roc_auc_score(y_true, max_score) if 0 < y_true.sum() < len(y_true) else np.nan
        rows.append(
            {
                "Class": class_names.get(class_id, f"Class {class_id}"),
                "positive images": int(y_true.sum()),
                "sensitivity": tp / max(tp + fn, 1),
                "specificity": tn / max(tn + fp, 1),
                "PPV": tp / max(tp + fp, 1),
                "AUROC": auroc,
            }
        )
    return pd.DataFrame(rows)
