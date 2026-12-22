"""
Active learning for the condyle model: pick the images worth labelling next.

Labelling costs your time, so it should go where the model learns most. On a random
image the model is usually already right (median error 6 px); a new label there
teaches it little. The images that teach most are the ones it gets *wrong*. We
cannot measure "wrong" on unlabelled images, but we can measure two warning signs:

1. **Low confidence.** The peak height of the heatmap (0 to about 1). A low peak
   means the network did not find a clear condyle in the crop. On the validation
   set the big misses (like OPG_0123, ~700 px off) all had low confidence.
2. **Implausible anatomy.** Both condyles sit at almost the same height in a
   panoramic X-ray (the head is positioned straight in the machine). If the two
   predicted tops are far apart in height, at least one of them is probably wrong,
   even if the network was confident.

How a round works (``uv run tfv-pick-condyles --count 50``):

* candidates = PanoraDent **training** images that are not in the queue yet, minus
  near-duplicates (the same rule as ``landmarks.build_queue``). Validation and test
  images are never added, so the validation numbers before and after the round stay
  comparable and the test set stays untouched.
* the current model (``models/condyles.pth``) predicts both condyles on every candidate,
* the most suspicious images are appended to ``annotations/condyles/queue.json``,
  tagged with the round (``"round": "active_1"``), so you see them in the labelling
  tool and we can later tell which labels came from which round,
* all scores are saved to ``outputs/condyle_active_<round>.csv`` for inspection.

Caveat: the model only flags what *it* finds hard. Images it is confidently wrong
about (and that look anatomically fine) are not found this way.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from toothfairyvision import landmarks
from toothfairyvision.condyle_data import make_crop
from toothfairyvision.condyle_model import decode_heatmaps, load_condyle_checkpoint
from toothfairyvision.condyle_train import predict_heatmaps
from toothfairyvision.panoradent_data import get_device

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "PanoraDent"
QUEUE_FILE = PROJECT_ROOT / "annotations" / "condyles" / "queue.json"
CHECKPOINT = PROJECT_ROOT / "models" / "condyles.pth"

# Height difference of the two predicted condyle tops (in % of the image height) above
# which we call the pair implausible. Calibrated on your 300 labelled images
# (``height_difference_of_labels``, printed by ``main``): median 1.9 %, 95th percentile
# 6.0 %. 10 % is well outside normal anatomy and positioning; in round 1 it flagged 14
# of 672 candidates, 10 of which also had a low confidence (both signs agree).
DEFAULT_MAX_HEIGHT_DIFF_PCT = 10.0


def candidate_images(data_dir: Path, queue: list[dict]) -> list[str]:
    """Training images that are not in the queue yet and have no near-duplicate partner."""
    metadata = pd.read_csv(data_dir / "metadata" / "image_metadata.csv")
    excluded = {item["image"] for item in queue}  # already queued (labelled or not)
    duplicates_file = data_dir / "splits" / "near_duplicates.csv"
    if duplicates_file.exists():
        pairs = pd.read_csv(duplicates_file)
        excluded |= set(pairs["Image_A"]) | set(pairs["Image_B"])
    names = metadata.loc[metadata["split"] == "train", "Image_ID"]
    return sorted(n for n in names if n not in excluded)


@torch.inference_mode()
def score_images(model, input_size: int, names: list[str], image_dir: Path, device) -> pd.DataFrame:
    """
    Predict both condyles on every image (exactly like the app, without flip test).

    One row per image: predicted positions, both confidences, the lower of the two
    (``min_confidence``) and the height difference of the two tops in % of the
    image height (``height_diff_pct``).
    """
    rows = []
    for i, name in enumerate(names):
        grey = landmarks.open_xray(image_dir / name)  # greyscale, right way up
        crops = [make_crop(grey, landmark, input_size) for landmark in landmarks.LANDMARKS]
        batch = torch.stack([tensor for tensor, _ in crops])
        points, confidences = decode_heatmaps(predict_heatmaps(model, batch, device), model.stride)
        row = {"image": name, "width": grey.width, "height": grey.height}
        for landmark, (_, crop), (u, v), confidence in zip(
            landmarks.LANDMARKS, crops, points.tolist(), confidences.tolist()
        ):
            x, y = crop.from_crop(u, v)  # crop pixels -> image pixels
            row[f"x_{landmark}"], row[f"y_{landmark}"], row[f"conf_{landmark}"] = x, y, confidence
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1} / {len(names)} images")
    df = pd.DataFrame(rows)
    df["min_confidence"] = df[[f"conf_{n}" for n in landmarks.LANDMARKS]].min(axis=1)
    y_right, y_left = df["y_condyle_right"], df["y_condyle_left"]
    df["height_diff_pct"] = (y_right - y_left).abs() / df["height"] * 100
    return df


def height_difference_of_labels(label_file: Path, image_dir: Path) -> pd.Series:
    """Height difference of the two labelled condyle tops, in % of the image height (for calibration)."""
    df = landmarks.labels_to_dataframe(landmarks.load_labels(label_file))
    df = df[df["visible"] & ~df["unusable"]]
    wide = df.pivot(index="image", columns="landmark", values="y").dropna()
    heights = {}
    for name in wide.index:
        with Image.open(image_dir / name) as image:  # reads only the header
            heights[name] = image.height
    return ((wide["condyle_right"] - wide["condyle_left"]).abs() / pd.Series(heights) * 100).rename(
        "height_diff_pct"
    )


def pick_hard(scores: pd.DataFrame, count: int, max_height_diff_pct: float) -> pd.DataFrame:
    """
    The ``count`` most suspicious images.

    First every image whose two tops are implausibly far apart in height (worst
    first), then the remaining places go to the lowest ``min_confidence``. The
    ``reason`` column says why each image was picked.
    """
    implausible = scores[scores["height_diff_pct"] > max_height_diff_pct]
    implausible = implausible.sort_values("height_diff_pct", ascending=False).head(count)
    rest = scores.drop(implausible.index).sort_values("min_confidence")
    low_confidence = rest.head(count - len(implausible))
    picked = pd.concat(
        [implausible.assign(reason="height difference"), low_confidence.assign(reason="low confidence")]
    )
    return picked.reset_index(drop=True)


def add_to_queue(queue_file: Path, picked: pd.DataFrame, round_name: str, rule: str) -> int:
    """
    Append the picked images (split "train") to the end of the labelling queue and
    note the round in the file. Returns how many images were added (already queued
    ones are skipped, so running it twice does no harm).
    """
    data = json.loads(queue_file.read_text(encoding="utf-8"))
    queued = {item["image"] for item in data["queue"]}
    new = [name for name in picked["image"] if name not in queued]
    data["queue"] += [{"image": name, "split": "train", "round": round_name} for name in new]
    data.setdefault("rounds", []).append(
        {"round": round_name, "date": date.today().isoformat(), "added": len(new), "rule": rule}
    )
    landmarks.write_json_atomically(queue_file, data)
    return len(new)


def main(argv=None):
    """Entry point for ``uv run tfv-pick-condyles``."""
    parser = argparse.ArgumentParser(description="Queue the training images the condyle model finds hardest.")
    parser.add_argument("--count", type=int, default=50, help="how many images to add")
    parser.add_argument("--round", default="active_1", help="name of this round (stored in the queue)")
    parser.add_argument("--max-height-diff", type=float, default=DEFAULT_MAX_HEIGHT_DIFF_PCT,
                        help="height difference (%% of image height) above which a pair counts as implausible")
    parser.add_argument("--dry-run", action="store_true", help="only score and save the CSV, do not change the queue")
    args = parser.parse_args(argv)

    image_dir = DATA_DIR / "images"
    queue = json.loads(QUEUE_FILE.read_text(encoding="utf-8"))["queue"]
    names = candidate_images(DATA_DIR, queue)
    print(f"{len(names)} unlabelled training images are candidates.")

    labelled = height_difference_of_labels(QUEUE_FILE.parent / "labels.json", image_dir)
    print("Height difference of your labelled pairs (% of image height): "
          f"median {labelled.median():.1f}, 95th percentile {np.percentile(labelled, 95):.1f}, "
          f"max {labelled.max():.1f}")

    device = get_device()
    model, checkpoint = load_condyle_checkpoint(CHECKPOINT, device)
    scores = score_images(model, checkpoint["config"]["model"]["input_size"], names, image_dir, device)
    picked = pick_hard(scores, args.count, args.max_height_diff)

    out = PROJECT_ROOT / "outputs" / f"condyle_active_{args.round}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.assign(picked=scores["image"].isin(picked["image"])).to_csv(out, index=False)
    print(f"Scores of all candidates: {out}")
    print(picked["reason"].value_counts().to_string())
    print(f"Picked images: min confidence {picked['min_confidence'].min():.2f} to "
          f"{picked['min_confidence'].max():.2f} (all candidates: median {scores['min_confidence'].median():.2f})")

    if args.dry_run:
        print("Dry run: the queue was not changed.")
        return
    rule = (f"height difference > {args.max_height_diff}% of image height, "
            "then lowest min confidence; current models/condyles.pth")
    added = add_to_queue(QUEUE_FILE, picked, args.round, rule)
    print(f"Added {added} images to {QUEUE_FILE} (round '{args.round}').")


if __name__ == "__main__":
    main()
