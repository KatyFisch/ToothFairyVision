"""Tests for toothfairyvision.panoradent_data."""

import pytest
import torch

from toothfairyvision.panoradent_data import (
    LABEL_OFFSET,
    PanoraDentDataset,
    create_dataloader,
    get_target_class_ids,
    load_class_names,
    load_yolo_labels,
    make_cv_split,
    yolo_to_xyxy,
)


def test_yolo_to_xyxy_converts_centre_format_to_pixel_corners():
    # A box centred in a 200x100 image, 20% wide and 40% high.
    boxes = yolo_to_xyxy(torch.tensor([[0.5, 0.5, 0.2, 0.4]]), image_width=200, image_height=100)
    assert torch.allclose(boxes, torch.tensor([[80.0, 30.0, 120.0, 70.0]]))


def test_yolo_to_xyxy_round_trip():
    # Converting back (xyxy -> normalised centre/size) must give the original values.
    original = torch.tensor([[0.3, 0.6, 0.1, 0.2], [0.9, 0.1, 0.05, 0.05]])
    xyxy = yolo_to_xyxy(original, 4124, 2020)
    back = torch.stack(
        [
            (xyxy[:, 0] + xyxy[:, 2]) / 2 / 4124,
            (xyxy[:, 1] + xyxy[:, 3]) / 2 / 2020,
            (xyxy[:, 2] - xyxy[:, 0]) / 4124,
            (xyxy[:, 3] - xyxy[:, 1]) / 2020,
        ],
        dim=1,
    )
    assert torch.allclose(back, original, atol=1e-6)


def test_load_yolo_labels_rejects_bad_rows(tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_text("1 0.5 0.5 0.2\n")  # only 4 values
    with pytest.raises(ValueError, match="expected 5 values"):
        load_yolo_labels(bad)

    out_of_range = tmp_path / "range.txt"
    out_of_range.write_text("1 1.5 0.5 0.2 0.2\n")
    with pytest.raises(ValueError, match="outside"):
        load_yolo_labels(out_of_range)


def test_load_yolo_labels_missing_file_gives_empty_tensor(tmp_path):
    assert load_yolo_labels(tmp_path / "nope.txt").shape == (0, 5)


def test_class_names_offset(tiny_dataset):
    model_ids = load_class_names(tiny_dataset)
    file_ids = load_class_names(tiny_dataset, model_ids=False)
    assert model_ids[1] == file_ids[0] == "Attrition"
    assert 0 not in model_ids  # 0 is reserved for background
    assert len(get_target_class_ids(model_ids)) == 7


def test_dataset_returns_pixel_boxes_and_shifted_labels(tiny_dataset):
    dataset = PanoraDentDataset(tiny_dataset, split="train")
    assert len(dataset) == 2
    image, target = dataset[0]
    assert image.shape == (3, 100, 200)
    assert 0.0 <= image.min() and image.max() <= 1.0
    # First row of OPG_0000: class 2, centre (0.5, 0.5), size (0.2, 0.4)
    assert target["labels"].tolist() == [2 + LABEL_OFFSET, 5 + LABEL_OFFSET]
    assert torch.allclose(target["boxes"][0], torch.tensor([80.0, 30.0, 120.0, 70.0]))


def test_dataset_handles_image_without_boxes(tiny_dataset):
    _, target = PanoraDentDataset(tiny_dataset, split="test")[0]
    assert target["boxes"].shape == (0, 4)
    assert target["labels"].shape == (0,)


def test_dataloader_batches_lists(tiny_dataset):
    loader = create_dataloader(tiny_dataset, split="train", batch_size=2)
    images, targets = next(iter(loader))
    assert len(images) == len(targets) == 2


def test_cv_split_has_no_overlap(tiny_dataset):
    split = make_cv_split(tiny_dataset, test_fold=0)
    assert split["test"] == ["OPG_0000.jpg"]
    assert split["valid"] == ["OPG_0001.jpg"]  # the next fold
    assert set(split["train"]).isdisjoint(split["test"] + split["valid"])


def test_workers_are_not_persistent_by_default(tiny_dataset):
    # Persistent workers kept several GB of RAM per process alive after training (see create_dataloader).
    loader = create_dataloader(tiny_dataset, split="train", num_workers=2)
    assert loader.persistent_workers is False
