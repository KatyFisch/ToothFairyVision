"""
Data for the condyle landmark model: crops around each condyle, ready for a CNN.

The idea in one picture
-----------------------
A condyle always sits in an upper corner of a panoramic X-ray. So instead of
feeding the whole (huge, 4124 x 2020) image to the network, we cut out the two
upper corners and give the network one corner at a time::

    +---------+-----------------------+---------+
    |  crop   |                       |  crop   |
    |  RIGHT  |       (not used)      |  LEFT   |   <- top 65 % of the image
    | condyle |                       | condyle |
    +---------+                       +---------+
    |                                           |
    +-------------------------------------------+
      30 % of width                   30 % of width

The left-condyle crop is then **mirrored** (flipped horizontally). After that,
both crops look alike: a jaw joint with the face towards the right. One network
can learn "find the condyle top" from BOTH sides, which doubles the training data
(250 images -> 500 crops), and it only ever has to predict ONE point per crop.

Each crop is resized to a fixed square (``input_size``, e.g. 640 x 640 pixels),
because a CNN trains on batches of equal-sized images.

Coordinates
-----------
Labels are stored in ORIGINAL image pixels (see ``landmarks.py``). The functions
here convert them into crop pixels for training (``to_crop``) and back
(``from_crop``) for evaluation, so all reported errors are in original pixels.
Coordinates are "continuous": pixel i covers the range [i, i + 1), so the centre
of the top-left pixel is (0.5, 0.5). Using this convention everywhere keeps the
crop / resize / flip steps exactly invertible.

Speed: the image cache
----------------------
Decoding a 4124 x 2020 JPEG takes ~50 ms. Training reads every crop ~60 times
(once per epoch), so ``CondyleDataset`` decodes each image only ONCE, cuts out a
slightly bigger area around each corner (big enough for any random shift used
in augmentation) at a moderate resolution, and keeps that small image in memory
(~300 MB for 600 crops). Each training step then crops from that cache, which
takes about 2 ms.

So every crop is resized TWICE: original -> cache (``cache_area``) -> network input
(``cut_from_cache``). Prediction must do exactly the same (``standard_view``), not one
direct resize: the two ways give slightly different (differently blurred) pictures,
and with one direct resize the app's validation error was 0.4 px (median) worse than
the notebook's. ``standard_view`` is used by evaluation, the app, active learning and
the full-image model alike, so all of them see exactly what training saw.
"""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from toothfairyvision import landmarks

# Where the crop for each condyle lies, as fractions of the image size: (x0, y0, x1, y1).
# From the 300 labelled images: the right condyle lies at 0-18 % of the width and
# 4-51 % of the height; the left one at 79-99 % of the width. These boxes contain
# all of them with a margin.
CROP_BOXES = {
    "condyle_right": (0.00, 0.00, 0.30, 0.65),  # image LEFT side
    "condyle_left": (0.70, 0.00, 1.00, 0.65),   # image RIGHT side, mirrored afterwards
}
FLIPPED = {"condyle_right": False, "condyle_left": True}

# condyle_data.py lives in src/toothfairyvision/, so the project root is 2 levels up.
DEFAULT_IMAGE_DIR = Path(__file__).resolve().parents[2] / "data" / "PanoraDent" / "images"

# ImageNet mean / std: the pretrained backbone expects images normalised like this.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# The cache stores an area at 1.15 x the network's resolution, so zooming in by up to
# 10 % during augmentation (scale 0.1) still only shrinks, never enlarges the picture.
CACHE_ZOOM = 1.15


# ---------------------------------------------------------------------------
# Crop geometry
# ---------------------------------------------------------------------------


@dataclass
class Crop:
    """
    One crop: which part of the original image (``box``, in original pixels) is
    shown, at which output size, and whether it is mirrored.
    """

    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in original pixels
    size: int                                # output is size x size pixels
    flip: bool

    def to_crop(self, x: float, y: float) -> tuple[float, float]:
        """Original pixel (x, y) -> crop pixel (u, v)."""
        x0, y0, x1, y1 = self.box
        u = (x - x0) / (x1 - x0) * self.size
        v = (y - y0) / (y1 - y0) * self.size
        if self.flip:
            u = self.size - u  # mirroring: left edge <-> right edge
        return u, v

    def from_crop(self, u: float, v: float) -> tuple[float, float]:
        """Crop pixel (u, v) -> original pixel (x, y). The exact inverse of ``to_crop``."""
        if self.flip:
            u = self.size - u
        x0, y0, x1, y1 = self.box
        return x0 + u / self.size * (x1 - x0), y0 + v / self.size * (y1 - y0)


def base_box(landmark: str, width: int, height: int) -> tuple[float, float, float, float]:
    """The standard crop box (``CROP_BOXES``) for one landmark, in original pixels."""
    fx0, fy0, fx1, fy1 = CROP_BOXES[landmark]
    return fx0 * width, fy0 * height, fx1 * width, fy1 * height


def jitter_box(box, width: int, height: int, shift_x: float, shift_y: float, scale: float):
    """
    A randomly moved and resized version of ``box`` (data augmentation).

    The network should not learn "the condyle is always at exactly this spot in
    the crop"; on new images, patients are positioned a little differently.
    ``shift_x`` / ``shift_y`` are the largest shifts as a fraction of the image
    width / height, ``scale`` the largest zoom change (0.1 = 90 % to 110 %).
    """
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2 + random.uniform(-shift_x, shift_x) * width, (y0 + y1) / 2 + random.uniform(
        -shift_y, shift_y
    ) * height
    s = random.uniform(1 - scale, 1 + scale)
    half_w, half_h = (x1 - x0) / 2 * s, (y1 - y0) / 2 * s
    return cx - half_w, cy - half_h, cx + half_w, cy + half_h


def outer_box(box, width: int, height: int, shift_x: float, shift_y: float, scale: float):
    """The smallest box that contains every possible ``jitter_box`` (used for the cache)."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half_w = (x1 - x0) / 2 * (1 + scale) + shift_x * width
    half_h = (y1 - y0) / 2 * (1 + scale) + shift_y * height
    return cx - half_w, cy - half_h, cx + half_w, cy + half_h


def crop_resize(image: Image.Image, box, size: tuple[int, int]) -> Image.Image:
    """
    Cut ``box`` (float coordinates, may reach outside the image) out of ``image``
    and resize it to ``size`` = (width, height).

    Two steps, because PIL's resize can work with sub-pixel boxes but only inside
    the image, while ``crop`` can reach outside (it fills with black) but only
    with whole pixels:
    1. ``crop`` a whole-pixel area that contains the box (black where outside),
    2. ``resize`` exactly the (float) box out of that area.
    """
    x0, y0, x1, y1 = box
    ix0, iy0, ix1, iy1 = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
    patch = image.crop((ix0, iy0, ix1, iy1))
    return patch.resize(size, Image.BILINEAR, box=(x0 - ix0, y0 - iy0, x1 - ix0, y1 - iy0))


def cache_area(image: Image.Image, outer, box, output_width: int) -> Image.Image:
    """
    Step 1 of 2: the area ``outer`` of ``image``, at ``CACHE_ZOOM`` x the resolution the
    network will get for ``box`` (``box`` shown ``output_width`` pixels wide).
    ``outer`` = ``box`` plus room for every random shift / zoom (training), or just ``box``.
    """
    factor = output_width * CACHE_ZOOM / (box[2] - box[0])  # cache pixels per original pixel
    size = (round((outer[2] - outer[0]) * factor), round((outer[3] - outer[1]) * factor))
    return crop_resize(image, outer, size)


def cut_from_cache(cached: Image.Image, outer, box, size: tuple[int, int]) -> Image.Image:
    """Step 2 of 2: ``box`` (original pixels) out of the cached area ``outer``, at ``size`` = (W, H)."""
    ox0, oy0, ox1, oy1 = outer
    sx, sy = cached.width / (ox1 - ox0), cached.height / (oy1 - oy0)  # cache pixels per original pixel
    cache_box = ((box[0] - ox0) * sx, (box[1] - oy0) * sy, (box[2] - ox0) * sx, (box[3] - oy0) * sy)
    return crop_resize(cached, cache_box, size)


def standard_view(image: Image.Image, box, size: tuple[int, int]) -> Image.Image:
    """
    ``box`` of ``image`` at ``size`` = (W, H), resized in the same two steps as in training
    (cache, then cut), but without random shift or zoom. Used for every prediction.
    """
    return cut_from_cache(cache_area(image, box, box, size[0]), box, box, size)


def to_tensor(crop_image: Image.Image) -> torch.Tensor:
    """Greyscale PIL crop -> normalised float tensor (3, H, W) for the ImageNet backbone."""
    array = np.asarray(crop_image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).unsqueeze(0).expand(3, -1, -1)  # grey -> 3 equal channels
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def make_crop(image: Image.Image, landmark: str, size: int) -> tuple[torch.Tensor, Crop]:
    """
    The standard (not augmented) crop of a full greyscale image, as used at
    prediction time. Returns the network input and the ``Crop`` to map back.
    """
    crop = Crop(base_box(landmark, image.width, image.height), size, FLIPPED[landmark])
    picture = standard_view(image, crop.box, (size, size))  # exactly as CondyleDataset(train=False)
    if crop.flip:
        picture = picture.transpose(Image.FLIP_LEFT_RIGHT)
    return to_tensor(picture), crop


def load_hint(hint_dir: Union[str, Path], image_name: str, size: tuple[int, int]) -> Image.Image:
    """
    The full model's heatmap for one X-ray (greyscale PNG, 255 = 1.0), stretched to the
    X-ray's ``size`` = (width, height), so it can be cut with the X-ray's crop boxes.
    """
    path = Path(hint_dir) / (Path(image_name).stem + ".png")
    if not path.exists():
        raise FileNotFoundError(f"No heatmap hint for {image_name} in {hint_dir} (see condyle_guided.py)")
    with Image.open(path) as hint:
        return hint.convert("L").resize(size, Image.BILINEAR)


def make_guided_crop(image: Image.Image, hint: Image.Image, landmark: str, size: int) -> tuple[torch.Tensor, Crop]:
    """``make_crop`` for the guided model: ``hint`` must already have the size of ``image``."""
    tensor, crop = make_crop(image, landmark, size)
    picture = standard_view(hint, crop.box, (size, size))
    if crop.flip:
        picture = picture.transpose(Image.FLIP_LEFT_RIGHT)
    hint_tensor = torch.from_numpy(np.asarray(picture, dtype=np.float32) / 255.0).unsqueeze(0)
    return torch.cat([tensor, hint_tensor], dim=0), crop


# ---------------------------------------------------------------------------
# Which crops belong to which split
# ---------------------------------------------------------------------------


def load_samples(
    label_file: Union[str, Path], queue_file: Union[str, Path], split: str, image_dir: Union[str, Path, None] = None
) -> pd.DataFrame:
    """
    All usable (image, landmark, x, y) rows of one split.

    The split of each image comes from the labelling queue (which copied it from
    PanoraDent's official split). Points marked "not visible" and unusable images
    are left out: there is nothing to learn from them for the position.

    Points of images stored upside down (``landmarks.ROTATED_180``) are turned to
    match ``landmarks.open_xray``; ``image_dir`` is needed for their size (default:
    ``data/PanoraDent/images`` in the project).
    """
    queue = pd.DataFrame(json.loads(Path(queue_file).read_text(encoding="utf-8"))["queue"])
    df = landmarks.labels_to_dataframe(landmarks.load_labels(label_file))
    df = landmarks.fix_rotated_labels(df, image_dir or DEFAULT_IMAGE_DIR)
    df = df.merge(queue, on="image")
    df = df[(df["split"] == split) & df["visible"] & ~df["unusable"]]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# The dataset
# ---------------------------------------------------------------------------


class CondyleDataset(Dataset):
    """
    One item = one condyle crop: ``(image_tensor, target_uv, index)``.

    * ``image_tensor``: (3, size, size), normalised for the ImageNet backbone.
    * ``target_uv``: the labelled point in crop pixels, shape (2,).
    * ``index``: the row in ``self.samples``, to look up image / landmark later.

    With ``train=True`` every access gives a new random crop (shifted, zoomed,
    brightness / contrast / gamma changed). With ``train=False`` the crop is
    always the standard one (``standard_crop``), so validation numbers are
    comparable between epochs and predictions can be mapped back to the image.

    ``hint_dir`` (the guided crop model, see ``condyle_guided.py``): a folder with one
    heatmap picture per X-ray (``<image stem>.png``, made by the full-image model). The
    heatmap is stretched to the X-ray's size and then cut out with exactly the same
    box, shift, zoom and mirror as the X-ray, and added as a 4th channel (0 to 1):
    ``image_tensor`` is then (4, size, size). Brightness / contrast changes are applied
    to the X-ray channels only.
    """

    def __init__(
        self, samples: pd.DataFrame, image_dir: Union[str, Path], size: int, train: bool, augment: dict,
        hint_dir: Union[str, Path, None] = None,
    ):
        self.samples = samples
        self.size = size
        self.train = train
        self.augment = augment
        self.hint_dir = Path(hint_dir) if hint_dir else None

        # Build the cache (see the module docstring): one small greyscale image per crop.
        self.cache = []
        a = augment if train else {"shift_x": 0.0, "shift_y": 0.0, "scale": 0.0}
        image_dir = Path(image_dir)
        current_name, current_image = None, None
        for row in samples.itertuples():
            if row.image != current_name:  # the two crops of an image are next to each other
                current_name = row.image
                current_image = landmarks.open_xray(image_dir / row.image)  # greyscale, right way up
                if self.hint_dir:
                    current_hint = load_hint(self.hint_dir, row.image, current_image.size)
            w, h = current_image.size
            box = base_box(row.landmark, w, h)
            outer = outer_box(box, w, h, a["shift_x"], a["shift_y"], a["scale"])  # = box without augmentation
            entry = {"image": cache_area(current_image, outer, box, size), "outer": outer, "width": w, "height": h}
            if self.hint_dir:  # the same area of the heatmap, at the same cache size
                entry["hint"] = cache_area(current_hint, outer, box, size)
            self.cache.append(entry)

    def __len__(self):
        return len(self.samples)

    def sample_sizes(self) -> list[dict]:
        """Width and height of the image of every row in ``self.samples`` (for the baseline)."""
        return [{"w": c["width"], "h": c["height"]} for c in self.cache]

    def standard_crop(self, index) -> Crop:
        """The not-augmented crop of item ``index`` (what evaluation uses)."""
        row, cached = self.samples.iloc[index], self.cache[index]
        box = base_box(row["landmark"], cached["width"], cached["height"])
        return Crop(box, self.size, FLIPPED[row["landmark"]])

    def __getitem__(self, index):
        row = self.samples.iloc[index]
        cached = self.cache[index]
        w, h = cached["width"], cached["height"]

        crop = self.standard_crop(index)
        if self.train:
            a = self.augment
            crop.box = jitter_box(crop.box, w, h, a["shift_x"], a["shift_y"], a["scale"])
        box = crop.box

        # Cut the crop out of the cached area (the box is converted to cache pixels).
        picture = cut_from_cache(cached["image"], cached["outer"], box, (self.size, self.size))
        if crop.flip:
            picture = picture.transpose(Image.FLIP_LEFT_RIGHT)

        tensor = self._intensity_augment(picture) if self.train else to_tensor(picture)

        if self.hint_dir:  # the heatmap: exactly the same cut and mirror as the X-ray
            hint = cut_from_cache(cached["hint"], cached["outer"], box, (self.size, self.size))
            if crop.flip:
                hint = hint.transpose(Image.FLIP_LEFT_RIGHT)
            hint = torch.from_numpy(np.asarray(hint, dtype=np.float32) / 255.0).unsqueeze(0)  # (1, S, S), 0..1
            tensor = torch.cat([tensor, hint], dim=0)  # (4, S, S)

        u, v = crop.to_crop(row["x"], row["y"])
        return tensor, torch.tensor([u, v], dtype=torch.float32), index

    def _intensity_augment(self, picture: Image.Image) -> torch.Tensor:
        """
        Random brightness, contrast and gamma, so the model copes with X-ray machines
        that produce brighter / darker / flatter images. Gamma (pixel ** gamma) changes
        mid-greys more than black and white, like different exposure settings.
        """
        a = self.augment
        array = np.asarray(picture, dtype=np.float32) / 255.0
        if random.random() < a["intensity_p"]:
            array = array ** random.uniform(1 - a["gamma"], 1 + a["gamma"])
            contrast = random.uniform(1 - a["contrast"], 1 + a["contrast"])
            brightness = random.uniform(-a["brightness"], a["brightness"])
            array = np.clip((array - array.mean()) * contrast + array.mean() + brightness, 0.0, 1.0)
        tensor = torch.from_numpy(np.ascontiguousarray(array)).unsqueeze(0).expand(3, -1, -1)
        return (tensor - IMAGENET_MEAN) / IMAGENET_STD
