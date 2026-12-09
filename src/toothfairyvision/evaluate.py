"""
Command-line evaluation script.

Usage (from the project root):

    uv run tfv-evaluate --checkpoint models/faster_rcnn.pth --split valid
    uv run tfv-evaluate --checkpoint models/faster_rcnn.pth --split test   # once, at the very end

How validation and test are used in this project
------------------------------------------------
* **valid**: used as often as you like, for choosing the best epoch, the score
  threshold and for comparing ideas.
* **test**: used ONCE for the final number in the README. Every decision that
  looks at the test set (another epoch, another threshold, another augmentation)
  makes the test result a bit optimistic, because the test set is then no longer
  "unseen". The score threshold is therefore taken from the checkpoint, where
  ``tfv-train`` stored the value chosen on the validation set.

The script prints and saves (``outputs/<name>_<split>_*.csv``):
* COCO mAP for the 7 target classes (headline) and for all 11 classes,
* per-class AP,
* FROC sensitivity at 0.25/0.5/1/2 false positives per image,
* image-level sensitivity / specificity / AUROC at the chosen threshold.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from toothfairyvision.metrics import compute_map, image_level_metrics, sensitivity_at_fp
from toothfairyvision.models import load_checkpoint
from toothfairyvision.panoradent_data import get_device, get_target_class_ids
from toothfairyvision.train import PROJECT_ROOT, build_loaders, resolve
from toothfairyvision.training import predict


def summarise(targets, predictions, class_names, score_threshold):
    """Compute all metrics for one split; returns a dict of numbers and DataFrames."""
    target_ids = get_target_class_ids(class_names)
    map_target = compute_map(targets, predictions, class_names, class_ids=target_ids)
    map_all = compute_map(targets, predictions, class_names)
    return {
        "map_target": map_target,
        "map_all": map_all,
        "per_class_ap": pd.DataFrame(
            {"Class": list(map_all["per_class"]), "AP": list(map_all["per_class"].values())}
        ),
        "froc": sensitivity_at_fp(targets, predictions, class_names, target_ids),
        "image_level": image_level_metrics(targets, predictions, class_names, target_ids, score_threshold),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a trained PanoraDent detector.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument(
        "--score-threshold", type=float, default=None, help="default: the value stored in the checkpoint"
    )
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args(argv)

    device = get_device()
    model, checkpoint = load_checkpoint(resolve(args.checkpoint), device)
    config, class_names = checkpoint["config"], checkpoint["class_names"]
    # `is None` (not `or`), so that an explicit --score-threshold 0 is respected.
    score_threshold = (
        args.score_threshold if args.score_threshold is not None else checkpoint.get("score_threshold", 0.5)
    )
    name = Path(args.checkpoint).stem

    loader = build_loaders(config, splits=(args.split,), max_images=args.max_images)[args.split]
    targets, predictions = predict(model, loader, device, use_amp=config["train"].get("amp", True))
    results = summarise(targets, predictions, class_names, score_threshold)

    print(f"\n=== {name} on {args.split} ({len(targets)} images, score threshold {score_threshold:.2f}) ===")
    for label, key in [("7 target classes", "map_target"), ("all 11 classes", "map_all")]:
        m = results[key]
        print(f"{label:>17}: mAP50 {m['map_50']:.4f} | mAP {m['map']:.4f} | mAR@100 {m['mar_100']:.4f}")
    print("\nPer-class AP@[.5:.95]:\n" + results["per_class_ap"].round(4).to_string(index=False))
    print("\nFROC sensitivity at N false positives per image:\n" + results["froc"].round(3).to_string(index=False))
    print("\nImage-level metrics:\n" + results["image_level"].round(3).to_string(index=False))

    out = PROJECT_ROOT / "outputs"
    out.mkdir(exist_ok=True)
    for key in ("per_class_ap", "froc", "image_level"):
        results[key].to_csv(out / f"{name}_{args.split}_{key}.csv", index=False)
    summary = {
        "split": args.split,
        "score_threshold": score_threshold,
        **{f"target_{k}": v for k, v in results["map_target"].items() if k != "per_class"},
        **{f"all_{k}": v for k, v in results["map_all"].items() if k != "per_class"},
    }
    (out / f"{name}_{args.split}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    main()
