"""
Tests for the landmark labels (toothfairyvision/landmarks.py) and the labelling server.

The server tests need FastAPI (the "app" group) and are skipped without it, e.g. on
the CI runner, which only installs the core and dev groups.
"""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from toothfairyvision import landmarks


@pytest.fixture
def landmark_dataset(tmp_path):
    """A fake PanoraDent with metadata for 30 train, 10 valid, 10 test images and one duplicate pair."""
    root = tmp_path / "PanoraDent"
    (root / "metadata").mkdir(parents=True)
    (root / "splits").mkdir()
    (root / "images").mkdir()
    rows = []
    for i in range(50):
        split = "train" if i < 30 else "valid" if i < 40 else "test"
        rows.append({"Image_ID": f"OPG_{i:04d}.jpg", "split": split})
    pd.DataFrame(rows).to_csv(root / "metadata" / "image_metadata.csv", index=False)
    # OPG_0000 (train) and OPG_0045 (test) are near-duplicates: both must be left out.
    pd.DataFrame([{"Image_A": "OPG_0000.jpg", "Image_B": "OPG_0045.jpg"}]).to_csv(
        root / "splits" / "near_duplicates.csv", index=False
    )
    return root


COUNTS = {"train": 8, "valid": 2, "test": 2}


def test_queue_sizes_splits_and_duplicates(landmark_dataset):
    queue = landmarks.build_queue(landmark_dataset, counts=COUNTS, seed=1)
    names = [item["image"] for item in queue]
    assert len(names) == 12 and len(set(names)) == 12  # right size, no image twice
    assert {s: sum(i["split"] == s for i in queue) for s in COUNTS} == COUNTS
    assert "OPG_0000.jpg" not in names and "OPG_0045.jpg" not in names


def test_queue_is_reproducible_and_interleaved(landmark_dataset):
    a = landmarks.build_queue(landmark_dataset, counts=COUNTS, seed=1)
    b = landmarks.build_queue(landmark_dataset, counts=COUNTS, seed=1)
    assert a == b
    # The first 6 follow the pattern 4 train, 1 valid, 1 test.
    assert [i["split"] for i in a[:6]] == list(landmarks.INTERLEAVE_PATTERN)


def test_queue_refuses_too_many(landmark_dataset):
    with pytest.raises(ValueError):
        landmarks.build_queue(landmark_dataset, counts={"valid": 99})


def test_queue_file_is_written_once(landmark_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(landmarks, "DEFAULT_COUNTS", COUNTS)  # the fake dataset is too small for 200/50/50
    queue_file = tmp_path / "annotations" / "queue.json"
    first = landmarks.load_or_create_queue(queue_file, landmark_dataset)
    # Changing the stored file must win over rebuilding: the order stays fixed.
    stored = json.loads(queue_file.read_text())
    stored["queue"] = stored["queue"][:3]
    queue_file.write_text(json.dumps(stored))
    assert landmarks.load_or_create_queue(queue_file, landmark_dataset) == first[:3]


def test_clean_label_accepts_points_and_not_visible():
    raw = {
        "condyle_right": {"x": 10.04, "y": 20, "visible": True},
        "condyle_left": {"x": None, "y": None, "visible": False},
        "seconds": 12.345,
    }
    label = landmarks.clean_label(raw, width=100, height=50)
    assert label["condyle_right"] == {"x": 10.0, "y": 20.0, "visible": True}
    assert label["condyle_left"] == {"x": None, "y": None, "visible": False}
    assert label["unusable"] is False and label["seconds"] == 12.3


@pytest.mark.parametrize(
    "raw",
    [
        {"condyle_right": {"x": 10, "y": 20, "visible": True}},  # left condyle missing
        {
            "condyle_right": {"x": 500, "y": 20, "visible": True},  # outside the image
            "condyle_left": {"visible": False},
        },
    ],
)
def test_clean_label_rejects_bad_input(raw):
    with pytest.raises(ValueError):
        landmarks.clean_label(raw, width=100, height=50)


def test_save_load_roundtrip_and_dataframe(tmp_path):
    labels = landmarks.empty_labels()
    labels["images"]["OPG_0001.jpg"] = landmarks.clean_label(
        {"condyle_right": {"x": 1, "y": 2, "visible": True}, "condyle_left": {"visible": False}}, 10, 10
    )
    path = tmp_path / "labels.json"
    landmarks.write_json_atomically(path, labels)
    assert landmarks.load_labels(path) == labels
    assert not path.with_suffix(".json.tmp").exists()  # the temporary file is gone

    df = landmarks.labels_to_dataframe(labels)
    assert list(df["landmark"]) == ["condyle_right", "condyle_left"]
    assert list(df["visible"]) == [True, False]


def test_repeat_queue_skips_unlabelled_and_unusable():
    queue = [{"image": f"OPG_{i}.jpg", "split": "train"} for i in range(5)]
    labels = {"images": {"OPG_0.jpg": {}, "OPG_1.jpg": {"unusable": True}, "OPG_3.jpg": {}, "OPG_4.jpg": {}}}
    assert [i["image"] for i in landmarks.repeat_queue(queue, labels, count=2)] == ["OPG_0.jpg", "OPG_3.jpg"]


# ---------------------------------------------------------------------------
# Server (skipped without the "app" group)
# ---------------------------------------------------------------------------


@pytest.fixture
def client(landmark_dataset, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")  # TestClient needs it
    from fastapi.testclient import TestClient

    from toothfairyvision.labeler import server

    monkeypatch.setattr(landmarks, "DEFAULT_COUNTS", COUNTS)
    for i in range(50):  # 200x100 images
        Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8)).save(landmark_dataset / "images" / f"OPG_{i:04d}.jpg")
    store = server.LabelStore(landmark_dataset, tmp_path / "annotations", repeat=False)
    return TestClient(server.create_app(store)), store


def test_server_saves_and_deletes(client):
    client, store = client
    name = store.queue[0]["image"]
    body = {"condyle_right": {"x": 20, "y": 30, "visible": True}, "condyle_left": {"visible": False}}
    assert client.put(f"/api/labels/{name}", json=body).status_code == 200
    on_disk = json.loads(store.label_file.read_text())
    assert on_disk["images"][name]["condyle_right"]["x"] == 20.0
    assert client.get("/api/state").json()["labels"][name]["condyle_left"]["visible"] is False

    assert client.delete(f"/api/labels/{name}").status_code == 200
    assert name not in json.loads(store.label_file.read_text())["images"]


def test_server_rejects_bad_points_and_unknown_images(client):
    client, store = client
    name = store.queue[0]["image"]
    outside = {"condyle_right": {"x": 999, "y": 30, "visible": True}, "condyle_left": {"visible": False}}
    assert client.put(f"/api/labels/{name}", json=outside).status_code == 400
    assert client.get("/api/image/..%2F..%2Fsecret.txt").status_code == 404
    assert client.get(f"/api/image/{name}").status_code == 200
