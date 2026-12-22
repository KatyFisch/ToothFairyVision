"""
Landmark labels for PanoraDent: which images to label, and how the labels are stored.

This module has no web or GUI code, so it can be used from notebooks, from the
training code later, and from the labelling tool (``toothfairyvision.labeler``).

The landmarks
-------------
Two points per image, the top of each condyle (the rounded "knob" of the lower jaw
that sits in the jaw joint, just in front of the ear):

* ``condyle_right``: the PATIENT's right condyle. On a panoramic X-ray the patient
  faces you, so this one is on the LEFT side of the image (PanoraDent images have
  an "R" marker in the bottom-left corner).
* ``condyle_left``: the patient's left condyle, on the RIGHT side of the image.

Patient sides are used (not image sides) because that is how radiology names
anatomy. The labelling tool shows both, so there is no need to remember this.

The labelling queue
-------------------
Not all 1,295 images are labelled, only a fixed random sample. ``build_queue``
draws it from each official PanoraDent split (train / valid / test) so the
landmark model later uses the same splits as the detector: test images stay
untouched until the final evaluation.

The order is *interleaved* (4 train, 1 valid, 1 test, 4 train, ...). If you stop
labelling early, every split still has its fair share of labels, and you can
already train on the first 100 images and check how the model improves with more.

Images in ``splits/near_duplicates.csv`` are left out: labelling two almost
identical X-rays costs time and teaches the model nothing new, and a duplicate
across splits would leak test images into training.

The label file
--------------
A JSON file, readable by eye and easy to load with ``json`` or pandas::

    {
      "landmarks": ["condyle_right", "condyle_left"],
      "images": {
        "OPG_0012.jpg": {
          "condyle_right": {"x": 412.5, "y": 803.0, "visible": true},
          "condyle_left":  {"x": null,  "y": null,  "visible": false},
          "unusable": false,
          "seconds": 18.4,
          "labeled_at": "2026-12-12T15:04:11"
        },
        ...
      }
    }

* ``x``, ``y`` are pixel coordinates in the ORIGINAL image (0, 0 = top-left
  corner), whatever zoom was used while clicking.
* ``visible: false`` means "I cannot see this point" (cut off, hidden by other
  bone, too blurry). The model must learn that this happens.
* ``unusable: true`` marks an image that should not be used at all (for example
  not a panoramic X-ray, or badly cropped). Its points are ignored.
* ``seconds`` is how long the image took to label, useful to plan the remaining work.
"""

import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Union

import pandas as pd

# Order matters: the labelling tool asks for the points in this order.
LANDMARKS = ("condyle_right", "condyle_left")

# Shown in the labelling tool. "image left/right" is added so you never have to
# think about patient vs. image sides while clicking.
LANDMARK_TITLES = {
    "condyle_right": "Right condyle (image LEFT)",
    "condyle_left": "Left condyle (image RIGHT)",
}

# How many images to put in the queue per split, and the interleaving pattern.
# 200 / 50 / 50 = 300 images; see the project notes for why this is a good start.
DEFAULT_COUNTS = {"train": 200, "valid": 50, "test": 50}
INTERLEAVE_PATTERN = ("train", "train", "train", "train", "valid", "test")

# Fixed seed: the same queue is drawn on every computer, every time.
DEFAULT_SEED = 42

# Number of images labelled a second time to measure your own consistency.
DEFAULT_REPEAT_COUNT = 30


# ---------------------------------------------------------------------------
# The queue: which images to label, in which order
# ---------------------------------------------------------------------------


def build_queue(
    data_dir: Union[str, Path],
    counts: dict[str, int] | None = None,
    seed: int = DEFAULT_SEED,
) -> list[dict]:
    """
    Draw the images to label from PanoraDent, interleaved across the splits.

    Parameters
    ----------
    data_dir : the PanoraDent folder (with ``metadata/image_metadata.csv`` and
        ``splits/near_duplicates.csv``).
    counts : how many images to take from each split (default: ``DEFAULT_COUNTS``).
    seed : random seed, so the sample is reproducible.

    Returns
    -------
    A list like ``[{"image": "OPG_0012.jpg", "split": "train"}, ...]`` in labelling order.
    """
    data_dir = Path(data_dir)
    counts = DEFAULT_COUNTS if counts is None else counts
    metadata = pd.read_csv(data_dir / "metadata" / "image_metadata.csv")

    # Leave out every image that has a near-duplicate partner (both images of each pair).
    duplicates_file = data_dir / "splits" / "near_duplicates.csv"
    excluded = set()
    if duplicates_file.exists():
        pairs = pd.read_csv(duplicates_file)
        excluded = set(pairs["Image_A"]) | set(pairs["Image_B"])

    # One shuffled list per split. random.Random(seed) is a private random number
    # generator, so the result does not depend on any other code that uses random.
    rng = random.Random(seed)
    per_split = {}
    for split, count in counts.items():
        names = sorted(n for n in metadata.loc[metadata["split"] == split, "Image_ID"] if n not in excluded)
        if count > len(names):
            raise ValueError(f"Asked for {count} {split} images, but only {len(names)} are available.")
        per_split[split] = rng.sample(names, count)  # sample() returns them in random order

    # Interleave: walk through the pattern again and again, taking the next image of
    # that split, until every split is used up (a used-up split is simply skipped).
    queue = []
    while any(per_split.values()):
        for split in INTERLEAVE_PATTERN:
            if per_split.get(split):
                queue.append({"image": per_split[split].pop(0), "split": split})
    return queue


def load_or_create_queue(queue_file: Union[str, Path], data_dir: Union[str, Path]) -> list[dict]:
    """
    Read the queue from ``queue_file``; if it does not exist yet, build it and save it.

    Saving the queue once (instead of rebuilding it each time) keeps the order fixed
    even if ``build_queue`` or the dataset files change later.
    """
    queue_file = Path(queue_file)
    if queue_file.exists():
        return json.loads(queue_file.read_text(encoding="utf-8"))["queue"]
    queue = build_queue(data_dir, counts=DEFAULT_COUNTS)
    write_json_atomically(queue_file, {"seed": DEFAULT_SEED, "counts": DEFAULT_COUNTS, "queue": queue})
    return queue


def repeat_queue(queue: list[dict], labels: dict, count: int = DEFAULT_REPEAT_COUNT) -> list[dict]:
    """
    The images to label a second time: the first ``count`` usable labelled images
    of the queue. Comparing both rounds shows how precisely you click (your own
    error is the lower limit for what any model trained on your labels can reach).
    """
    images = labels["images"]
    done = [item for item in queue if item["image"] in images and not images[item["image"]].get("unusable")]
    return done[:count]


# ---------------------------------------------------------------------------
# Reading and writing labels
# ---------------------------------------------------------------------------


def empty_labels() -> dict:
    return {"landmarks": list(LANDMARKS), "images": {}}


def load_labels(label_file: Union[str, Path]) -> dict:
    """Read a label file, or return an empty one if it does not exist yet."""
    label_file = Path(label_file)
    if not label_file.exists():
        return empty_labels()
    return json.loads(label_file.read_text(encoding="utf-8"))


def write_json_atomically(path: Union[str, Path], data: dict) -> None:
    """
    Write JSON so that a crash can never leave a half-written file behind.

    The data first goes into a temporary file next to the real one; ``os.replace``
    then swaps it in a single step. Either the old or the new file exists, never a
    broken mix, so hours of labelling cannot be lost by closing the window mid-save.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def clean_label(raw: dict, width: int, height: int) -> dict:
    """
    Check one image's label as sent by the labelling page, and return a tidy copy.

    Raises ``ValueError`` with a readable message if something is wrong, for example
    a visible point outside the image or a missing landmark.
    """
    unusable = bool(raw.get("unusable", False))
    label = {"unusable": unusable}

    for name in LANDMARKS:
        point = raw.get(name)
        if point is None:
            raise ValueError(f"'{name}' is missing.")
        visible = bool(point.get("visible"))
        if visible:
            x, y = float(point["x"]), float(point["y"])
            if not (0 <= x <= width and 0 <= y <= height):
                raise ValueError(f"'{name}' at ({x:.0f}, {y:.0f}) is outside the {width}x{height} image.")
            label[name] = {"x": round(x, 1), "y": round(y, 1), "visible": True}
        else:
            label[name] = {"x": None, "y": None, "visible": False}

    label["seconds"] = round(float(raw.get("seconds", 0.0)), 1)
    label["labeled_at"] = datetime.now().isoformat(timespec="seconds")
    return label


# ---------------------------------------------------------------------------
# Images stored the wrong way round
# ---------------------------------------------------------------------------

# PanoraDent images that are stored rotated by 180 degrees (upside down AND left/right
# swapped). Found during active-learning round 1: in OPG_0489 the teeth point the wrong
# way and the side marker in the top-left corner is an upside-down "L" (it normally
# sits in the bottom-right corner).
#
# The labelling tool shows the file as it is, so the labels in labels.json are in the
# coordinates of the stored (rotated) file. Training code fixes both when loading:
# ``open_xray`` turns the image, ``fix_rotated_labels`` turns the points the same way.
ROTATED_180 = {"OPG_0489.jpg"}


def open_xray(path: Union[str, Path]):
    """
    Open an X-ray as a greyscale PIL image, turned the right way up if it is in
    ``ROTATED_180``. Use this (not ``Image.open``) everywhere the model sees images.
    """
    from PIL import Image  # imported here so this module stays usable without Pillow

    path = Path(path)
    with Image.open(path) as image:
        grey = image.convert("L")  # X-rays are grey; one channel saves memory
    if path.name in ROTATED_180:
        grey = grey.transpose(Image.ROTATE_180)
    return grey


def fix_rotated_labels(df: pd.DataFrame, image_dir: Union[str, Path]) -> pd.DataFrame:
    """
    Turn the labelled points of ``ROTATED_180`` images by 180 degrees, to match ``open_xray``.

    A point (x, y) moves to (width - x, height - y). Because a 180-degree turn also
    swaps left and right, the point you clicked as "right condyle (image left)" ends
    up on the image's right side, where the patient's LEFT condyle belongs: so the
    two landmark names are swapped as well.
    """
    from PIL import Image

    df = df.copy()
    for name in ROTATED_180 & set(df["image"]):
        with Image.open(Path(image_dir) / name) as image:  # reads only the header
            width, height = image.size
        rows = df["image"] == name
        df.loc[rows, "x"] = width - df.loc[rows, "x"]
        df.loc[rows, "y"] = height - df.loc[rows, "y"]
        df.loc[rows, "landmark"] = df.loc[rows, "landmark"].map(
            {"condyle_right": "condyle_left", "condyle_left": "condyle_right"}
        )
    return df


def labels_to_dataframe(labels: dict) -> pd.DataFrame:
    """
    One row per image and landmark, handy for analysis in a notebook::

        image         landmark       x      y      visible  unusable
        OPG_0012.jpg  condyle_right  412.5  803.0  True     False
    """
    rows = []
    for image, label in labels["images"].items():
        for name in labels.get("landmarks", LANDMARKS):
            point = label[name]
            rows.append(
                {
                    "image": image,
                    "landmark": name,
                    "x": point["x"],
                    "y": point["y"],
                    "visible": point["visible"],
                    "unusable": label.get("unusable", False),
                }
            )
    return pd.DataFrame(rows, columns=["image", "landmark", "x", "y", "visible", "unusable"])
