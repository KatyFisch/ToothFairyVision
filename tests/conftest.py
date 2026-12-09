"""
Shared test fixtures.

The real PanoraDent data is not in the repository (and not available on the CI
runner), so ``tiny_dataset`` builds a miniature dataset with the same folder
layout in a temporary directory: 4 small images, YOLO labels, split files,
folds_5.csv and data.yaml.
"""

import numpy as np
import pytest
import yaml
from PIL import Image

CLASS_NAMES = [
    "Attrition", "Cyst", "Dental Caries", "Endodontically Treated Tooth", "Impacted Third Molar",
    "Missing Tooth", "Periapical Abnormality", "Periapical Lesion", "Periodontal Pocket",
    "Retained Root", "Tooth Fracture",
]


@pytest.fixture
def tiny_dataset(tmp_path):
    root = tmp_path / "PanoraDent"
    for folder in ("images", "labels", "splits"):
        (root / folder).mkdir(parents=True)

    # Image i is 200x100 pixels. Image 0 has two boxes, image 3 has none.
    labels = {
        0: ["2 0.5 0.5 0.2 0.4", "5 0.25 0.5 0.1 0.2"],
        1: ["3 0.1 0.2 0.1 0.2"],
        2: ["10 0.9 0.9 0.1 0.1"],
        3: [],
    }
    names = []
    for i, rows in labels.items():
        name = f"OPG_{i:04d}.jpg"
        names.append(name)
        Image.fromarray(np.full((100, 200, 3), 50 * i, dtype=np.uint8)).save(root / "images" / name)
        (root / "labels" / f"OPG_{i:04d}.txt").write_text("\n".join(rows))

    # Split files use the same "./../images/..." style as the real dataset.
    (root / "splits" / "train.txt").write_text("\n".join(f"./../images/{n}" for n in names[:2]))
    (root / "splits" / "valid.txt").write_text(f"./../images/{names[2]}\n")
    (root / "splits" / "test.txt").write_text(f"./../images/{names[3]}\n")
    # 5 folds, but only 4 images: fold 4 is empty, which is fine for these tests.
    (root / "splits" / "folds_5.csv").write_text(
        "Image_ID,fold\n" + "\n".join(f"{n},{i}" for i, n in enumerate(names)) + "\n"
    )
    (root / "data.yaml").write_text(yaml.safe_dump({"nc": 11, "names": CLASS_NAMES}))
    return root
