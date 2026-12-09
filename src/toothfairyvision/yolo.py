"""
Helpers for comparing against Ultralytics YOLO (notebook 03_yolo.ipynb).

Ultralytics is an optional dependency (``uv sync --group yolo``) because it is
licensed under AGPL-3.0; see the README. Nothing in the core package imports it.

The goal is an apples-to-apples comparison: YOLO is trained with its own
pipeline, but its predictions are converted to the same dict format as
Faster R-CNN's and scored with exactly the same metric code.
"""

from pathlib import Path
from typing import Sequence, Union

import torch
import yaml
from PIL import Image

from toothfairyvision.panoradent_data import LABEL_OFFSET, load_yolo_labels, read_split_file, yolo_to_xyxy


def write_yolo_dataset_yaml(
    data_dir: Union[str, Path], out_dir: Union[str, Path], image_lists: dict | None = None
) -> Path:
    """
    Write a ``data.yaml`` for Ultralytics with absolute image paths.

    The PanoraDent ``data.yaml`` uses split files with paths like
    ``./../images/OPG_0001.jpg``; writing our own lists with absolute paths avoids
    any ambiguity about what they are relative to. Ultralytics finds each label
    file by replacing ``/images/`` with ``/labels/`` in the image path, which
    matches the PanoraDent layout.

    ``image_lists`` can be the output of ``make_cv_split`` to train on a CV fold;
    by default the fixed train/valid/test split is used.
    """
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "data.yaml", "r", encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]

    split_paths = {}
    for split in ("train", "valid", "test"):
        names_in_split = image_lists[split] if image_lists else read_split_file(data_dir, split)
        list_file = out_dir / f"{split}.txt"
        list_file.write_text("\n".join(str(data_dir / "images" / n) for n in names_in_split) + "\n", encoding="utf-8")
        split_paths[split] = str(list_file)

    config = {
        "path": str(out_dir),
        "train": split_paths["train"],
        "val": split_paths["valid"],
        "test": split_paths["test"],
        "nc": len(names),
        "names": names,
    }
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return yaml_path


def load_targets(data_dir: Union[str, Path], image_names: Sequence[str]) -> list[dict]:
    """
    Ground truth in the same format as ``PanoraDentDataset`` (pixel xyxy, model IDs),
    without decoding the images (PIL only reads the header to get the size).
    """
    data_dir = Path(data_dir)
    targets = []
    for name in image_names:
        image_path = data_dir / "images" / name
        with Image.open(image_path) as im:
            width, height = im.size
        yolo = load_yolo_labels(data_dir / "labels" / f"{Path(name).stem}.txt")
        targets.append(
            {
                "boxes": yolo_to_xyxy(yolo[:, 1:5], width, height),
                "labels": yolo[:, 0].long() + LABEL_OFFSET,
                "image_path": str(image_path),
            }
        )
    return targets


def ultralytics_to_predictions(results) -> list[dict]:
    """
    Convert Ultralytics ``Results`` objects to our prediction dicts.

    Ultralytics boxes are already in pixel xyxy of the original image; its class
    IDs are the file IDs (0-10), so we add ``LABEL_OFFSET`` to match Faster R-CNN.
    """
    predictions = []
    for r in results:
        boxes = r.boxes
        predictions.append(
            {
                "boxes": boxes.xyxy.detach().cpu().float(),
                "labels": boxes.cls.detach().cpu().long() + LABEL_OFFSET,
                "scores": boxes.conf.detach().cpu().float(),
            }
        )
    return predictions


def predict_yolo(
    model, image_paths: Sequence[Union[str, Path]], imgsz: int, conf: float = 0.001, max_det: int = 100
) -> list[dict]:
    """
    Run a YOLO model over a list of images (one at a time to keep memory low).

    ``conf=0.001`` keeps low-confidence boxes as well, which mAP and FROC need
    (they sweep over all thresholds). Faster R-CNN's equivalent default is 0.05.
    """
    predictions = []
    with torch.no_grad():
        for path in image_paths:
            results = model.predict(source=str(path), imgsz=imgsz, conf=conf, max_det=max_det, verbose=False)
            predictions.extend(ultralytics_to_predictions(results))
    return predictions
