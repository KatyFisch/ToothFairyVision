"""Tests for toothfairyvision.metrics on tiny hand-made examples."""

import numpy as np
import torch

from toothfairyvision.metrics import (
    choose_score_threshold,
    compute_map,
    froc,
    image_level_metrics,
    match_detections,
    threshold_sweep,
)

NAMES = {1: "A", 2: "B"}


def gt(boxes, labels):
    return {"boxes": torch.tensor(boxes, dtype=torch.float32), "labels": torch.tensor(labels)}


def pred(boxes, labels, scores):
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.long),
        "scores": torch.tensor(scores, dtype=torch.float32),
    }


# Image 1: one box of class 1, found exactly (score 0.9) plus a duplicate (0.8) and
#          a false alarm elsewhere (0.3).
# Image 2: one box of class 1 that is missed; no predictions.
TARGETS = [gt([[0, 0, 10, 10]], [1]), gt([[50, 50, 60, 60]], [1])]
PREDS = [
    pred([[0, 0, 10, 10], [1, 1, 10, 10], [80, 80, 90, 90]], [1, 1, 1], [0.9, 0.8, 0.3]),
    pred([], [], []),
]


def test_match_detections_counts_duplicates_as_false_positives():
    scores, is_tp, n_gt = match_detections(TARGETS, PREDS, class_id=1)
    assert n_gt == 2
    # Sorted by score inside the image: 0.9 TP, 0.8 duplicate -> FP, 0.3 FP
    assert np.allclose(scores, [0.9, 0.8, 0.3])
    assert is_tp.tolist() == [True, False, False]


def test_threshold_sweep_and_choice():
    sweep = threshold_sweep(TARGETS, PREDS, NAMES, class_ids=[1], thresholds=[0.5, 0.85])
    at_085 = sweep[sweep["threshold"] == 0.85].iloc[0]
    assert (at_085["TP"], at_085["FP"], at_085["FN"]) == (1, 0, 1)
    assert at_085["precision"] == 1.0 and at_085["recall"] == 0.5
    # 0.85 removes the duplicate, so it has the better F1.
    assert choose_score_threshold(sweep) == 0.85


def test_froc_values():
    fp_per_image, sensitivity, _ = froc(TARGETS, PREDS, class_id=1)
    # After each prediction (highest score first): FP/image = 0, 0.5, 1.0 ; sensitivity stays 0.5
    assert np.allclose(fp_per_image, [0.0, 0.5, 1.0])
    assert np.allclose(sensitivity, [0.5, 0.5, 0.5])


def test_image_level_metrics():
    # Class 2 only exists in image 2's ground truth; the model predicts it in image 1.
    targets = [gt([[0, 0, 10, 10]], [1]), gt([[0, 0, 10, 10]], [2])]
    preds = [pred([[0, 0, 10, 10], [0, 0, 5, 5]], [1, 2], [0.9, 0.7]), pred([], [], [])]
    df = image_level_metrics(targets, preds, NAMES, class_ids=[1, 2], score_threshold=0.5).set_index("Class")
    assert df.loc["A", "sensitivity"] == 1.0 and df.loc["A", "specificity"] == 1.0
    assert df.loc["B", "sensitivity"] == 0.0 and df.loc["B", "specificity"] == 0.0


def test_compute_map_perfect_predictions_and_class_filter():
    targets = [gt([[0, 0, 10, 10], [20, 20, 40, 40]], [1, 2])]
    preds = [pred([[0, 0, 10, 10]], [1], [0.99])]  # class 2 is missed
    all_classes = compute_map(targets, preds, NAMES)
    only_a = compute_map(targets, preds, NAMES, class_ids=[1])
    assert only_a["map_50"] == 1.0
    assert all_classes["map_50"] == 0.5  # mean of AP(A)=1 and AP(B)=0


def test_compute_map_reports_nan_for_class_without_ground_truth():
    # Class 2 is predicted but has no ground truth: its AP is undefined -> NaN, not -1.
    targets = [gt([[0, 0, 10, 10]], [1])]
    preds = [pred([[0, 0, 10, 10], [20, 20, 30, 30]], [1, 2], [0.9, 0.8])]
    result = compute_map(targets, preds, NAMES)
    assert result["per_class"]["A"] == 1.0
    assert np.isnan(result["per_class"]["B"])
    assert result["map"] == 1.0  # the undefined class does not drag the mean down


def test_evaluate_detector_single_class_and_nan_ap():
    from toothfairyvision.plotting import evaluate_detector

    # Only one class left after filtering: torchmetrics then returns 0-d tensors, which used to crash.
    targets = [gt([[0, 0, 10, 10]], [1])]
    preds = [pred([[0, 0, 10, 10]], [1], [0.9])]
    result = evaluate_detector(targets, preds, class_names=NAMES, class_ids=[1], show_plots=False)
    assert result["ap_per_class"]["A"] == 1.0
    assert result["per_class"].loc[0, "TP"] == 1
