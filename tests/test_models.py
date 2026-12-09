"""Tests for toothfairyvision.models (no pretrained download, CPU only)."""

import torch

from toothfairyvision.models import build_fasterrcnn, load_checkpoint, save_checkpoint


def test_build_sets_head_and_resolution():
    model = build_fasterrcnn(num_classes=12, min_size=[600, 700], max_size=1000, pretrained=False)
    assert model.roi_heads.box_predictor.cls_score.out_features == 12
    assert model.transform.min_size == (600, 700)
    assert model.transform.max_size == 1000


def test_checkpoint_round_trip(tmp_path):
    config = {"model": {"min_size": 320, "max_size": 512}}
    class_names = {1: "A", 2: "B"}
    model = build_fasterrcnn(num_classes=3, min_size=320, max_size=512, pretrained=False)
    path = tmp_path / "model.pth"
    save_checkpoint(path, model, config, class_names, extra={"score_threshold": 0.4})

    loaded, checkpoint = load_checkpoint(path, torch.device("cpu"))
    assert checkpoint["score_threshold"] == 0.4
    assert checkpoint["class_names"] == class_names
    for (k1, v1), (k2, v2) in zip(model.state_dict().items(), loaded.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
    # The rebuilt model runs a forward pass in eval mode.
    with torch.no_grad():
        out = loaded([torch.rand(3, 64, 128)])
    assert set(out[0]) == {"boxes", "labels", "scores"}


def test_untrained_build_matches_pretrained_architecture():
    # pretrained=False must give FrozenBatchNorm with eps=0.0 (like the COCO model),
    # so that a model rebuilt from a checkpoint computes exactly what was trained.
    from torchvision.ops.misc import FrozenBatchNorm2d

    model = build_fasterrcnn(num_classes=12, pretrained=False)
    frozen = [m for m in model.modules() if isinstance(m, FrozenBatchNorm2d)]
    assert frozen and all(m.eps == 0.0 for m in frozen)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())


def test_predict_on_cpu_ignores_amp(tiny_dataset):
    # use_amp=True must be harmless on a CPU (mixed precision is only used on CUDA).
    from toothfairyvision.panoradent_data import create_dataloader
    from toothfairyvision.training import predict

    model = build_fasterrcnn(num_classes=12, min_size=64, max_size=128, pretrained=False)
    loader = create_dataloader(tiny_dataset, split="train", batch_size=1)
    targets, predictions = predict(model, loader, torch.device("cpu"), use_amp=True)
    assert len(targets) == len(predictions) == 2
    assert predictions[0]["scores"].dtype == torch.float32
