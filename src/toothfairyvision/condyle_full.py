"""
Full-image input for the condyle model: the whole X-ray in, one heatmap per condyle out.

The crop model (``condyle_data.py``) cuts out each upper corner and shows the network
one condyle at a time. This module is the alternative, switched on with
``model.input: full`` in the config (``configs/condyles_full.yaml``)::

    whole X-ray (resized to 1280 x 640) -> U-Net -> 2 heatmaps (1280 x 640)
                                                    channel 0: right condyle (image LEFT)
                                                    channel 1: left condyle  (image RIGHT)

Why try it?

* **Context.** The network sees the whole jaw: the teeth, the ramus running up to the
  joint, the other side. Where the condyle is can be inferred from the rest of the
  jaw, even when the joint itself is faint.
* **No fixed crop boxes.** The crop model can only find a condyle inside its crop
  box. Several hard cases of active-learning round 1 (tilted or low heads) had the
  condyle near or outside that box.
* **Both sides learn from each other.** During training the X-ray is randomly
  mirrored left/right, and then the two labels are swapped (a mirrored right condyle
  looks like a left one). So every image teaches what a condyle looks like on both
  sides. (The crop model shares knowledge too, in another way: it mirrors the left
  crop so that one network handles both sides.)

One shared heatmap instead of two (``model.heatmaps: shared``, configs/condyles_full_shared.yaml)::

    whole X-ray -> U-Net -> 1 heatmap with TWO blobs, one on each condyle
                            blob in the image's left half  = right condyle
                            blob in the image's right half = left condyle

The network then only learns "what does the top of a condyle look like"; nothing in it
is specific to one side. Which condyle a blob is follows from where it is. (With two
channels, the last 1x1 layer must also learn which side it is looking at.)

The price: less detail. A 4124-px-wide X-ray shrinks to 1280 px (3.2 original px per
input px), the crops only to about 1.9. Sub-pixel decoding of the heatmap peak makes
up for part of that.

Images have slightly different shapes (4124 x 2020, 2048 x 1100, ...). Each is simply
resized to 1280 x 640, i.e. stretched a little in one direction; the mapping back to
original pixels undoes that exactly (x and y are scaled separately).
"""

import random
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from toothfairyvision import landmarks
from toothfairyvision.condyle_data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    cache_area,
    cut_from_cache,
    jitter_box,
    outer_box,
    standard_view,
    to_tensor,
)
from toothfairyvision.condyle_model import decode_heatmaps

SWAP = [1, 0]  # channel order after mirroring: right <-> left


def box_to_input(box, size: tuple[int, int], x: float, y: float) -> tuple[float, float]:
    """Original pixel (x, y) -> input pixel (u, v), for the part ``box`` of the image shown at ``size`` = (W, H)."""
    x0, y0, x1, y1 = box
    return (x - x0) / (x1 - x0) * size[0], (y - y0) / (y1 - y0) * size[1]


def input_to_box(box, size: tuple[int, int], u: float, v: float) -> tuple[float, float]:
    """Input pixel (u, v) -> original pixel (x, y). The exact inverse of ``box_to_input``."""
    x0, y0, x1, y1 = box
    return x0 + u / size[0] * (x1 - x0), y0 + v / size[1] * (y1 - y0)


def prepare_full_image(image: Image.Image, size: tuple[int, int]) -> torch.Tensor:
    """
    A whole greyscale X-ray -> the network input (3, H, W), as at prediction time (the app,
    the hints). Resized in the same two steps as ``FullImageDataset`` (see ``standard_view``).
    """
    return to_tensor(standard_view(image, (0, 0, image.width, image.height), tuple(size)))


class FullImageDataset(Dataset):
    """
    One item = one whole X-ray: ``(image_tensor, points, index)``.

    * ``image_tensor``: (3, H, W), normalised for the ImageNet backbone.
    * ``points``: (2, 2) = for [right, left] condyle the labelled (u, v) in input pixels.
      A condyle without a usable label (marked "not visible") is NaN; the loss then
      ignores that heatmap channel (``condyle_train.heatmap_loss``), or for a shared
      heatmap that half of the image (``condyle_train.shared_heatmap_loss``).
    * ``index``: the image's position in ``self.images``.

    ``self.samples`` keeps the per-point table (one row per labelled condyle, exactly
    like the crop dataset), so the validation set has the same 99 points for both.

    With ``train=True``: random shift / zoom of the whole image (the same settings as
    for the crops), random brightness / contrast / gamma, and with probability
    ``augment["flip_p"]`` a left/right mirror with swapped labels.
    """

    def __init__(
        self, samples: pd.DataFrame, image_dir: Union[str, Path], size: tuple[int, int], train: bool, augment: dict
    ):
        self.samples = samples.reset_index(drop=True)
        self.size = tuple(size)  # (width, height) of the network input
        self.train = train
        self.augment = augment
        self.images = list(dict.fromkeys(self.samples["image"]))  # unique, in order

        a = augment if train else {"shift_x": 0.0, "shift_y": 0.0, "scale": 0.0}
        self.cache, self.points = [], []
        for name in self.images:
            image = landmarks.open_xray(Path(image_dir) / name)  # greyscale, right way up
            w, h = image.size
            # Cache the area every random shift/zoom can reach, at 1.15x the input size
            # (as for the crops: zooming in during augmentation then never upscales).
            box = (0, 0, w, h)
            outer = outer_box(box, w, h, a["shift_x"], a["shift_y"], a["scale"])
            cached = cache_area(image, outer, box, self.size[0])
            self.cache.append({"image": cached, "outer": outer, "width": w, "height": h})

            # Labelled points of this image in original pixels, NaN where there is none.
            rows = self.samples[self.samples["image"] == name].set_index("landmark")
            self.points.append(
                [[rows.at[lm, "x"], rows.at[lm, "y"]] if lm in rows.index else [np.nan, np.nan]
                 for lm in landmarks.LANDMARKS]
            )

    def __len__(self):
        return len(self.images)

    def sample_sizes(self) -> list[dict]:
        """Width and height of the image of every row in ``self.samples`` (for the baseline)."""
        size_of = {name: (c["width"], c["height"]) for name, c in zip(self.images, self.cache)}
        return [{"w": size_of[n][0], "h": size_of[n][1]} for n in self.samples["image"]]

    def standard_box(self, index) -> tuple[float, float, float, float]:
        """The not-augmented view: the whole image."""
        return 0.0, 0.0, float(self.cache[index]["width"]), float(self.cache[index]["height"])

    def __getitem__(self, index):
        cached = self.cache[index]
        w, h = cached["width"], cached["height"]
        box = self.standard_box(index)
        if self.train:
            a = self.augment
            box = jitter_box(box, w, h, a["shift_x"], a["shift_y"], a["scale"])

        # Cut the (jittered) box out of the cached area (converted to cache pixels).
        picture = cut_from_cache(cached["image"], cached["outer"], box, self.size)

        points = torch.tensor(
            [box_to_input(box, self.size, x, y) for x, y in self.points[index]], dtype=torch.float32
        )  # (2, 2), NaN stays NaN

        if self.train and random.random() < self.augment.get("flip_p", 0.0):
            picture = picture.transpose(Image.FLIP_LEFT_RIGHT)
            points[:, 0] = self.size[0] - points[:, 0]  # mirror the x coordinate ...
            points = points[SWAP]                       # ... and the right condyle becomes the left one

        tensor = self._intensity_augment(picture) if self.train else to_tensor(picture)
        return tensor, points, index

    def _intensity_augment(self, picture: Image.Image) -> torch.Tensor:
        """Random brightness, contrast and gamma; the same as for the crops (``CondyleDataset``)."""
        a = self.augment
        array = np.asarray(picture, dtype=np.float32) / 255.0
        if random.random() < a["intensity_p"]:
            array = array ** random.uniform(1 - a["gamma"], 1 + a["gamma"])
            contrast = random.uniform(1 - a["contrast"], 1 + a["contrast"])
            brightness = random.uniform(-a["brightness"], a["brightness"])
            array = np.clip((array - array.mean()) * contrast + array.mean() + brightness, 0.0, 1.0)
        tensor = torch.from_numpy(np.ascontiguousarray(array)).unsqueeze(0).expand(3, -1, -1)
        return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def decode_full(heatmaps: torch.Tensor, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Heatmaps -> points (N, 2, 2) in input pixels and confidences (N, 2), for [right, left].

    * (N, 2, H, W), one channel per condyle: decode each channel on its own.
    * (N, H, W), one shared heatmap with two blobs (``heatmaps: shared``): decode the
      image's LEFT half and RIGHT half separately. The left half holds the patient's
      right condyle (PanoraDent shows the patient's right on the image's left), the
      right half the left condyle. Splitting in the middle is safe: the condyles sit in
      the outer quarters of an OPG, far from the middle.
    """
    if heatmaps.dim() == 3:
        half = heatmaps.shape[2] // 2
        right_points, right_conf = decode_heatmaps(heatmaps[:, :, :half], stride)
        left_points, left_conf = decode_heatmaps(heatmaps[:, :, half:], stride)
        left_points[:, 0] += half * stride  # x was counted from the middle: shift back
        return torch.stack([right_points, left_points], dim=1), torch.stack([right_conf, left_conf], dim=1)

    n, k, h, w = heatmaps.shape
    points, confidence = decode_heatmaps(heatmaps.reshape(n * k, h, w), stride)  # one heatmap at a time
    return points.reshape(n, k, 2), confidence.reshape(n, k)


@torch.inference_mode()
def predict_full_dataset(model, dataset: FullImageDataset, device, use_amp: bool = True, batch_size: int = 4):
    """
    Predict every image and return one row per LABELLED point (the same table as
    ``condyle_train.predict_dataset`` for crops, so all metrics and plots work for both).
    """
    from toothfairyvision.condyle_train import add_errors, predict_heatmaps  # avoids a circular import

    model.eval()
    rows = []
    for images, _, indices in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        heatmaps = predict_heatmaps(model, images, device, use_amp)
        points, confidence = decode_full(heatmaps, model.stride)
        for pts, conf, index in zip(points.tolist(), confidence.tolist(), indices.tolist()):
            name, box = dataset.images[index], dataset.standard_box(index)
            labelled = dataset.samples[dataset.samples["image"] == name].set_index("landmark")
            for k, lm in enumerate(landmarks.LANDMARKS):
                if lm not in labelled.index:
                    continue  # no usable label for this condyle: nothing to compare with
                x, y = input_to_box(box, dataset.size, *pts[k])
                rows.append(
                    {
                        "image": name,
                        "landmark": lm,
                        "width": dataset.cache[index]["width"],
                        "height": dataset.cache[index]["height"],
                        "x_true": labelled.at[lm, "x"],
                        "y_true": labelled.at[lm, "y"],
                        "x_pred": x,
                        "y_pred": y,
                        "confidence": conf[k],
                    }
                )
    return add_errors(pd.DataFrame(rows))
