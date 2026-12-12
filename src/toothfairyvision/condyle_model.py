"""
The condyle landmark networks: heatmap models.

How heatmap landmark detection works
------------------------------------
Instead of asking the network for two numbers (x, y) directly, we ask it to paint
a **heatmap**: a greyscale image in which every pixel says "how close is the
landmark to here?". For training, the target heatmap is a soft Gaussian blob
centred on the labelled point (``make_target_heatmaps``). At prediction time the
brightest spot of the predicted heatmap is the answer (``decode_heatmaps``).

Why not just regress (x, y)? A CNN is built from local filters, so it is good at
saying "this patch looks like the top of a condyle" for every location at once,
which is exactly what a heatmap is. Turning a whole image into two numbers forces
the network to also learn *where* things are in absolute terms, which needs more
data. Heatmaps are the standard for human pose, faces and cephalometric landmarks.

Two architectures
-----------------
``model.architecture`` in the config picks one (``build_model``):

**"unet"** (the default, ``CondyleUNet``)::

    encoder (ResNet-50, pretrained)          decoder
    crop 640 x 640 ── input conv ───────────────────────────── skip ──→ 640  -> 1x1 conv -> heatmap 640 x 640
      320 (stem, 64 ch) ─────────────────────────────── skip ──→ 320
        160 (layer1, 256 ch) ─────────────────── skip ──→ 160
          80 (layer2, 512 ch) ─────────── skip ──→ 80
            40 (layer3, 1024 ch) ─── skip ──→ 40
               20 (layer4, 2048 ch) ──┘ bottom

  The encoder shrinks the crop step by step into ever more abstract features.
  The decoder enlarges them again, and at every size it receives a copy of the
  encoder's features of that size (the **skip connections**, the horizontal
  arrows). Early encoder layers still "see" exact edges, so the decoder can put the
  point back precisely, while the deep layers say *which* edge is the condyle.
  The heatmap has the full crop size (stride 1).

**"simple_baseline"** (``CondyleSimpleBaseline``, Xiao et al. 2018; the first model)::

    crop 640 -> ResNet-50 -> 20 x 20 -> 3 x [transposed conv x2] -> 160 x 160 heatmap (stride 4)

  Straight down and straight back up, no skip connections. Kept so both can be
  compared and the first checkpoint can still be loaded.

Both start from ImageNet weights for ResNet-50: with only 400 training crops,
learning to see edges and shapes from scratch would be hopeless.
"""

from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def pretrained_resnet50(pretrained: bool) -> torchvision.models.ResNet:
    # IMAGENET1K_V1 = the weights torchvision downloads for resnet50 by default (already cached here).
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    return torchvision.models.resnet50(weights=weights)


# ---------------------------------------------------------------------------
# U-Net
# ---------------------------------------------------------------------------


def conv_bn_relu(in_channels: int, out_channels: int) -> nn.Sequential:
    """3x3 convolution (keeps the size) + BatchNorm + ReLU: the basic U-Net building block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class DecoderBlock(nn.Module):
    """
    One decoder step: double the size, glue the encoder's skip features to it
    (``torch.cat`` along the channel axis), then two 3x3 convolutions that mix the
    coarse "what" (from below) with the fine "where" (from the skip).
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.convs = nn.Sequential(
            conv_bn_relu(in_channels + skip_channels, out_channels),
            conv_bn_relu(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # Bilinear upsampling (smooth enlarging, no learned weights) to exactly the skip's size.
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.convs(torch.cat([x, skip], dim=1))


class CondyleUNet(nn.Module):
    """U-Net with a pretrained ResNet-50 encoder; heatmap at full crop resolution."""

    stride = 1  # heatmap size = crop size / stride

    def __init__(self, pretrained: bool = True):
        super().__init__()
        resnet = pretrained_resnet50(pretrained)
        # Encoder: the ResNet-50 stages, kept separate so their outputs can be used as skips.
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # 1/2,  64 channels
        self.pool = resnet.maxpool                                         # 1/4
        self.layer1, self.layer2 = resnet.layer1, resnet.layer2            # 1/4: 256, 1/8: 512
        self.layer3, self.layer4 = resnet.layer3, resnet.layer4            # 1/16: 1024, 1/32: 2048
        # ResNet has no full-resolution features, so a small convolution on the input
        # provides the skip for the last decoder step (fine edges at the original size).
        self.input_conv = conv_bn_relu(3, 16)

        # Decoder: channel numbers shrink as the maps grow (keeps memory in check).
        self.up4 = DecoderBlock(2048, 1024, 256)  # 1/32 -> 1/16
        self.up3 = DecoderBlock(256, 512, 128)    # -> 1/8
        self.up2 = DecoderBlock(128, 256, 64)     # -> 1/4
        self.up1 = DecoderBlock(64, 64, 32)       # -> 1/2
        self.up0 = DecoderBlock(32, 16, 16)       # -> full size
        self.head = nn.Conv2d(16, 1, kernel_size=1)  # 1 landmark -> 1 heatmap channel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(N, 3, S, S) crops -> (N, S, S) heatmaps."""
        full = self.input_conv(x)
        s1 = self.stem(x)
        s2 = self.layer1(self.pool(s1))
        s3 = self.layer2(s2)
        s4 = self.layer3(s3)
        bottom = self.layer4(s4)
        y = self.up4(bottom, s4)
        y = self.up3(y, s3)
        y = self.up2(y, s2)
        y = self.up1(y, s1)
        y = self.up0(y, full)
        return self.head(y).squeeze(1)


# ---------------------------------------------------------------------------
# Simple Baseline (the first model)
# ---------------------------------------------------------------------------


class CondyleSimpleBaseline(nn.Module):
    """ResNet-50 + 3 transposed convolutions (Xiao et al. 2018); heatmap at 1/4 of the crop."""

    stride = 4

    def __init__(self, pretrained: bool = True, deconv_channels: int = 256):
        super().__init__()
        resnet = pretrained_resnet50(pretrained)
        # Keep everything up to the last residual block; drop the average pooling and the
        # 1000-class ImageNet classifier at the end (we need maps, not a class).
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        layers, in_channels = [], 2048
        for _ in range(3):  # 3 x doubling: stride 32 -> 4
            layers += [
                # kernel 4, stride 2, padding 1 = exactly doubles height and width
                nn.ConvTranspose2d(in_channels, deconv_channels, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(deconv_channels),
                nn.ReLU(inplace=True),
            ]
            in_channels = deconv_channels
        self.upsample = nn.Sequential(*layers)
        self.head = nn.Conv2d(deconv_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(N, 3, S, S) crops -> (N, S/4, S/4) heatmaps."""
        return self.head(self.upsample(self.backbone(x))).squeeze(1)


ARCHITECTURES = {"unet": CondyleUNet, "simple_baseline": CondyleSimpleBaseline}


def build_model(model_config: dict, pretrained: bool | None = None) -> nn.Module:
    """
    The network named in ``model_config["architecture"]``.

    Checkpoints from before the U-Net have no "architecture" entry; they are Simple Baselines.
    """
    architecture = model_config.get("architecture", "simple_baseline")
    if pretrained is None:
        pretrained = model_config.get("pretrained", True)
    return ARCHITECTURES[architecture](pretrained=pretrained)


# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------


def make_target_heatmaps(points_uv: torch.Tensor, heatmap_size: int, sigma_px: float, stride: int) -> torch.Tensor:
    """
    Gaussian target heatmaps for a batch of points.

    points_uv : (N, 2) labelled points in CROP pixels (continuous coordinates).
    heatmap_size : side length of the heatmap (crop size / stride).
    sigma_px : width of the blob in CROP pixels (the same for every architecture).
    stride : crop pixels per heatmap pixel (1 for the U-Net, 4 for the Simple Baseline).

    Value at heatmap pixel (i, j) = exp(-distance² / (2 sigma²)), with the distance
    measured from the pixel CENTRE (j + 0.5, i + 0.5) to the point; so the peak is 1
    right at the label and fades to ~0 a few sigma away.
    """
    centres = torch.arange(heatmap_size, device=points_uv.device, dtype=torch.float32) + 0.5
    hu = points_uv[:, 0] / stride  # point in heatmap pixels
    hv = points_uv[:, 1] / stride
    sigma = sigma_px / stride      # blob width in heatmap pixels
    dx2 = (centres.view(1, 1, -1) - hu.view(-1, 1, 1)) ** 2  # (N, 1, W)
    dy2 = (centres.view(1, -1, 1) - hv.view(-1, 1, 1)) ** 2  # (N, H, 1)
    return torch.exp(-(dx2 + dy2) / (2 * sigma**2))  # broadcasts to (N, H, W)


def decode_heatmaps(heatmaps: torch.Tensor, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Predicted heatmaps (N, H, W) -> points in CROP pixels (N, 2) and confidences (N,).

    1. Find the brightest heatmap pixel (argmax). On its own this is only accurate
       to one heatmap pixel (= ``stride`` crop pixels).
    2. Refine to sub-pixel precision. The logarithm of a Gaussian blob is a parabola,
       so we fit a parabola through log(value) at the peak and its two neighbours, per
       axis, and take the parabola's top. For a perfect Gaussian this is exact
       (the idea of "DARK", Zhang et al. 2020). Real predictions are a bit noisy, so the
       heatmap is first smoothed with a small Gaussian, and the shift is limited to
       one heatmap pixel.
    3. Convert from heatmap pixels to crop pixels (x stride).

    The confidence is the peak value: ~1 = a clear, target-like blob; low values
    mean the network did not find a convincing condyle.
    """
    n, h, w = heatmaps.shape
    flat = heatmaps.reshape(n, -1)
    peak, index = flat.max(dim=1)
    row, col = index // w, index % w

    # Smooth (5x5 Gaussian kernel, sigma 1), then take the log of the (positive) values.
    k = torch.arange(-2, 3, device=heatmaps.device, dtype=torch.float32)
    kernel_1d = torch.exp(-(k**2) / 2)
    kernel = (kernel_1d.view(-1, 1) * kernel_1d.view(1, -1)) / kernel_1d.sum() ** 2
    smooth = F.conv2d(heatmaps.unsqueeze(1).float(), kernel.view(1, 1, 5, 5), padding=2).squeeze(1)
    logs = torch.log(smooth.clamp(min=1e-10))

    def parabola_offset(left, centre, right):
        # Top of the parabola through (-1, left), (0, centre), (1, right).
        curvature = left - 2 * centre + right
        offset = 0.5 * (left - right) / torch.where(curvature < 0, curvature, torch.full_like(curvature, -1e10))
        return offset.clamp(-1.0, 1.0)

    batch = torch.arange(n, device=heatmaps.device)
    inside_x = (col > 0) & (col < w - 1)  # at the border there is no neighbour on one side
    inside_y = (row > 0) & (row < h - 1)
    cl, cr = (col - 1).clamp(min=0), (col + 1).clamp(max=w - 1)
    ru, rd = (row - 1).clamp(min=0), (row + 1).clamp(max=h - 1)
    dx = parabola_offset(logs[batch, row, cl], logs[batch, row, col], logs[batch, row, cr]) * inside_x
    dy = parabola_offset(logs[batch, ru, col], logs[batch, row, col], logs[batch, rd, col]) * inside_y

    # Pixel index i has its centre at i + 0.5 (continuous coordinates, see condyle_data.py).
    hu = col.float() + 0.5 + dx
    hv = row.float() + 0.5 + dy
    return torch.stack([hu, hv], dim=1) * stride, peak


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------


def save_condyle_checkpoint(path: Union[str, Path], model: nn.Module, config: dict, extra: dict | None = None):
    """Weights + the config (architecture, crop size, sigma, ...) needed to use them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file first and then swap it in with one rename. The app
    # reloads this file when it changes; this way it never reads a half-written file.
    temporary = path.with_name(path.name + ".tmp")
    torch.save({"model_state": model.state_dict(), "config": config, **(extra or {})}, temporary)
    temporary.replace(path)


def load_condyle_checkpoint(path: Union[str, Path], device: torch.device):
    """Returns ``(model in eval mode on device, checkpoint dict)``; the architecture comes from the checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint["config"]["model"], pretrained=False)  # weights come from the checkpoint
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint
