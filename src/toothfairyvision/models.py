"""
Model construction and checkpoint loading.

Resolution matters a lot for OPGs
---------------------------------
torchvision's Faster R-CNN resizes every image inside the model
(``model.transform``, a ``GeneralizedRCNNTransform``): the short side is scaled to
``min_size`` unless that would make the long side exceed ``max_size``. The default
(800 / 1333) shrinks a 4124x2020 PanoraDent image to about 1333x653, i.e. ~3x
smaller, so a 40-pixel caries lesion ends up ~13 pixels wide. Raising
``min_size``/``max_size`` keeps much more detail at the cost of GPU memory and speed.

If ``min_size`` is a *tuple*, the model picks one value at random for every
training image (multi-scale training, a cheap scale augmentation) and always
uses the *last* value at evaluation time.
"""

from pathlib import Path
from typing import Sequence, Union

import torch
from torchvision.models.detection import FasterRCNN, fasterrcnn_resnet50_fpn
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops.misc import FrozenBatchNorm2d


def build_fasterrcnn(
    num_classes: int,
    min_size: Union[int, Sequence[int]] = 800,
    max_size: int = 1333,
    pretrained: bool = True,
) -> torch.nn.Module:
    """
    Faster R-CNN (ResNet-50 + FPN) with a new classification head.

    Parameters
    ----------
    num_classes : number of classes *including* background (11 findings + 1 = 12).
    min_size, max_size : resize settings, see the module docstring.
    pretrained : True (for training) starts from COCO-pretrained weights, which is
        strongly recommended with only ~900 training images.
        False builds the *same architecture without downloading any weights*. Use it
        when the weights come from a checkpoint anyway (``load_checkpoint`` does this).
        It is not meant for training from scratch: the BatchNorm layers are frozen.

    Note: no ImageNet normalisation is done in the dataset because the model's
    own transform already normalises with the ImageNet mean/std.
    """
    min_size = tuple(min_size) if isinstance(min_size, (list, tuple)) else (min_size,)

    if pretrained:
        model = fasterrcnn_resnet50_fpn(weights="DEFAULT", min_size=min_size, max_size=max_size)
    else:
        # Why not simply fasterrcnn_resnet50_fpn(weights=None)? Two surprises in torchvision:
        #  1. it still downloads ImageNet weights for the backbone (weights_backbone defaults to ImageNet);
        #  2. the COCO-pretrained model sets the epsilon of its frozen BatchNorm layers to 0.0, while a
        #     freshly built one uses 1e-5, so a reloaded model would compute slightly different outputs.
        # So we assemble the identical architecture ourselves, with no weights to download:
        backbone = resnet_fpn_backbone(
            backbone_name="resnet50",
            weights=None,
            norm_layer=FrozenBatchNorm2d,  # BatchNorm with fixed statistics, as in the pretrained model
            trainable_layers=3,            # same as the pretrained model (only matters for training)
        )
        model = FasterRCNN(backbone, num_classes=91, min_size=min_size, max_size=max_size)
        for module in model.modules():
            if isinstance(module, FrozenBatchNorm2d):
                module.eps = 0.0           # match the COCO-pretrained model exactly

    # Replace the COCO head (91 classes) with one for our classes.
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def save_checkpoint(path: Union[str, Path], model, config: dict, class_names: dict, extra: dict | None = None):
    """
    Save model weights together with everything needed to rebuild the model.

    Storing the config and class names in the checkpoint means a notebook can
    load a model trained by ``tfv-train`` without knowing the settings.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "class_names": class_names,
            **(extra or {}),
        },
        path,
    )


def load_checkpoint(path: Union[str, Path], device: torch.device):
    """
    Rebuild a Faster R-CNN from a checkpoint written by ``save_checkpoint``.

    Returns ``(model, checkpoint_dict)``; the model is on ``device`` in eval mode.
    """
    # weights_only=True refuses to unpickle arbitrary Python objects, which is the
    # safe default. It works because we only store tensors, dicts, lists, numbers and strings.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model_cfg = checkpoint["config"]["model"]
    model = build_fasterrcnn(
        num_classes=len(checkpoint["class_names"]) + 1,
        min_size=model_cfg["min_size"],
        max_size=model_cfg["max_size"],
        pretrained=False,  # the weights come from the checkpoint
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint
