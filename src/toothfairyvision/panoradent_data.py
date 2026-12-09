"""
PanoraDent loading utilities.

Expected dataset layout (as downloaded from Mendeley Data):

    PanoraDent/
        images/OPG_NNNN.jpg
        labels/OPG_NNNN.txt
        splits/train.txt, valid.txt, test.txt, folds_5.csv
        data.yaml

YOLO label format: ``class_id x_center y_center width height`` (normalised 0-1).

Two different class-ID conventions are in play, so keep them apart:

* **file IDs** (0-10): what is written in ``labels/*.txt`` and ``data.yaml``.
* **model IDs** (1-11): what the dataset returns and what Faster R-CNN predicts.
  torchvision detection models reserve ID 0 for "background", so every file ID
  is shifted by +1 (``LABEL_OFFSET``).
"""

from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# Faster R-CNN uses label 0 for background, so file class k becomes model class k + 1.
LABEL_OFFSET = 1

# The 7 "target" classes from the dataset documentation (file IDs, i.e. data.yaml order).
# The other 4 (Attrition, Cyst, Periapical Abnormality, Periodontal Pocket) have too
# few boxes to evaluate reliably, so headline metrics are reported on these 7 only.
TARGET_CLASS_NAMES = (
    "Dental Caries",
    "Endodontically Treated Tooth",
    "Impacted Third Molar",
    "Missing Tooth",
    "Periapical Lesion",
    "Retained Root",
    "Tooth Fracture",
)


def get_device() -> torch.device:
    """Return CUDA when available, then Apple MPS, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_class_names(data_dir: Union[str, Path], model_ids: bool = True) -> dict[int, str]:
    """
    Read the class names from ``data.yaml``.

    Parameters
    ----------
    data_dir : path to the PanoraDent folder.
    model_ids : if True (default) the keys are shifted by ``LABEL_OFFSET`` so they
        match what ``PanoraDentDataset`` and the model use (1 = Attrition, ...).
        If False the keys are the raw file IDs (0 = Attrition, ...), which is what
        you want when reading the ``labels/*.txt`` files directly.

    Returns
    -------
    dict mapping class ID -> class name, e.g. ``{1: "Attrition", 2: "Cyst", ...}``.
    """
    with open(Path(data_dir) / "data.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    names = config["names"]
    # data.yaml may store names as a list (["Attrition", ...]) or a dict ({0: "Attrition"}).
    if isinstance(names, list):
        names = dict(enumerate(names))
    offset = LABEL_OFFSET if model_ids else 0
    return {int(k) + offset: v for k, v in names.items()}


def get_target_class_ids(class_names: dict[int, str]) -> list[int]:
    """Return the IDs (in whatever convention ``class_names`` uses) of the 7 target classes."""
    return [cid for cid, name in class_names.items() if name in TARGET_CLASS_NAMES]


def load_yolo_labels(label_path: Union[str, Path]) -> torch.Tensor:
    """
    Read one YOLO label file.

    Returns a float32 tensor of shape [N, 5]:
    [class_id, x_center, y_center, width, height].
    Empty/missing files return a tensor with shape [0, 5].
    """
    label_path = Path(label_path)
    rows = []
    if not label_path.exists():
        return torch.zeros((0, 5), dtype=torch.float32)

    with label_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            values = line.split()
            if len(values) != 5:
                raise ValueError(
                    f"{label_path}:{line_number}: expected 5 values, got {len(values)}"
                )
            rows.append([float(value) for value in values])

    if not rows:
        return torch.zeros((0, 5), dtype=torch.float32)

    labels = torch.tensor(rows, dtype=torch.float32)
    if not torch.isfinite(labels).all():
        raise ValueError(f"Non-finite values found in {label_path}")
    if (labels[:, 1:] < 0).any() or (labels[:, 1:] > 1).any():
        raise ValueError(f"Normalised box coordinates outside [0, 1] in {label_path}")
    return labels


def yolo_to_xyxy(boxes_xywh: torch.Tensor, image_width: int, image_height: int) -> torch.Tensor:
    """
    Convert normalised YOLO boxes [x_center, y_center, w, h] (0-1) to
    absolute pixel corners [x_min, y_min, x_max, y_max], the format Faster R-CNN expects.
    """
    x_center, y_center, width, height = boxes_xywh.unbind(dim=1)
    return torch.stack(
        [
            (x_center - width / 2) * image_width,
            (y_center - height / 2) * image_height,
            (x_center + width / 2) * image_width,
            (y_center + height / 2) * image_height,
        ],
        dim=1,
    )


def read_split_file(data_dir: Union[str, Path], split: str) -> list[str]:
    """Return the image file names (e.g. ``OPG_0001.jpg``) listed in ``splits/<split>.txt``."""
    path = Path(data_dir) / "splits" / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Image list not found: {path}")
    # Entries look like "./../images/OPG_0001.jpg"; we only need the file name.
    return [Path(line.strip()).name for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_cv_split(data_dir: Union[str, Path], test_fold: int, n_folds: int = 5) -> dict[str, list[str]]:
    """
    Build a train/valid/test split from the 5 cross-validation folds in ``splits/folds_5.csv``.

    This is the protocol used for the benchmark in the PanoraDent article: each fold
    is the test set once. We also need a validation set (for choosing the best epoch
    and the score threshold) that is *not* the test fold, so we use the next fold
    ``(test_fold + 1) % n_folds`` for validation and the remaining 3 folds for training.

    Returns a dict ``{"train": [...], "valid": [...], "test": [...]}`` of image file names.
    """
    folds = pd.read_csv(Path(data_dir) / "splits" / f"folds_{n_folds}.csv")
    fold_ids = sorted(folds["fold"].unique())
    if test_fold not in fold_ids:
        raise ValueError(f"test_fold must be one of {fold_ids}, got {test_fold}")
    valid_fold = fold_ids[(fold_ids.index(test_fold) + 1) % len(fold_ids)]

    def names(mask):
        return folds.loc[mask, "Image_ID"].tolist()

    return {
        "train": names(~folds["fold"].isin([test_fold, valid_fold])),
        "valid": names(folds["fold"] == valid_fold),
        "test": names(folds["fold"] == test_fold),
    }


class PanoraDentDataset(Dataset):
    """
    PyTorch dataset for PanoraDent YOLO-format detection annotations.

    Images are returned as float tensors [C, H, W] in [0, 1].
    Targets are dictionaries containing:
      - boxes: [N, 4] in absolute pixel ``xyxy`` format
      - labels: [N] integer **model** class IDs (file ID + 1, 0 is background)
      - image_id: dataset index
      - image_path: image path (string)

    No resizing is done here: the model's own transform resizes images (see
    ``toothfairyvision.models``), so the dataset keeps the original geometry.

    Parameters
    ----------
    root : path to the PanoraDent folder.
    split : "train", "valid" or "test" (reads ``splits/<split>.txt``).
    transform : optional callable ``(image_tensor, target) -> (image_tensor, target)``,
        e.g. ``toothfairyvision.transforms.build_transforms(train=True)``. It receives
        the target too, because geometric augmentations (flips) must move the boxes.
    image_names : optional explicit list of file names (e.g. from ``make_cv_split``);
        overrides ``split``.
    max_images : optional cap on the number of images (handy for quick smoke tests).
    """

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable] = None,
        image_names: Optional[Sequence[str]] = None,
        max_images: Optional[int] = None,
    ):
        self.root = Path(root)
        self.image_dir = self.root / "images"
        self.label_dir = self.root / "labels"
        self.split = split
        self.transform = transform

        if image_names is None:
            if split not in {"train", "valid", "test"}:
                raise ValueError("split must be 'train', 'valid', or 'test'")
            image_names = read_split_file(self.root, split)

        self.image_paths = []
        for name in image_names:
            candidate = self.image_dir / Path(name).name
            if not candidate.exists():
                raise FileNotFoundError(f"Image from split list not found: {candidate}")
            self.image_paths.append(candidate)

        if max_images is not None:
            self.image_paths = self.image_paths[:max_images]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        width, height = image.size

        # PIL (H, W, C) uint8 -> torch (C, H, W) float in [0, 1]
        image_tensor = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255.0

        yolo = load_yolo_labels(self.label_dir / f"{image_path.stem}.txt")
        target = {
            "boxes": yolo_to_xyxy(yolo[:, 1:5], width, height),
            "labels": yolo[:, 0].long() + LABEL_OFFSET,
            "image_id": torch.tensor(index, dtype=torch.int64),
            "image_path": str(image_path),
        }

        if self.transform is not None:
            image_tensor, target = self.transform(image_tensor, target)
        return image_tensor, target


def detection_collate_fn(batch):
    """
    Collate detection samples with potentially different image dimensions.

    Returns a list of images and a list of target dictionaries. This is
    compatible with common object-detection training APIs.
    """
    images, targets = zip(*batch)
    return list(images), list(targets)


def create_dataloader(
    root: Union[str, Path],
    split: str = "train",
    batch_size: int = 1,
    shuffle: Optional[bool] = None,
    num_workers: int = 0,
    transform: Optional[Callable] = None,
    pin_memory: Optional[bool] = None,
    image_names: Optional[Sequence[str]] = None,
    max_images: Optional[int] = None,
    persistent_workers: bool = False,
):
    """
    Create a DataLoader for one split.

    ``num_workers > 0`` loads images in background processes, which matters here
    because decoding a 4124x2020 JPEG is slow enough to keep the GPU waiting.

    ``persistent_workers=True`` keeps those processes alive between epochs, which
    saves a few seconds of start-up per epoch. The catch, on Windows especially: every
    worker is a full Python process with its own copy of PyTorch and reserves several GB
    of RAM, and the workers stay alive as long as the loader exists, so in a notebook
    they keep holding that memory after training has finished. That is why it is off
    by default.
    """
    device = get_device()
    dataset = PanoraDentDataset(
        root=root, split=split, transform=transform, image_names=image_names, max_images=max_images
    )
    if shuffle is None:
        shuffle = split == "train"
    if pin_memory is None:
        pin_memory = device.type == "cuda"

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=detection_collate_fn,
        persistent_workers=persistent_workers and num_workers > 0,
    )
