"""
Landmark labelling tool: a small local website for clicking the two condyle tops.

Start it with::

    uv sync --group app                 # once: installs FastAPI + uvicorn
    uv run --group app tfv-label        # then open http://127.0.0.1:8001

    uv run --group app tfv-label --repeat   # second round on 30 images (consistency check)

How the pieces fit together
---------------------------
* **This file** is the web server (FastAPI, like the detector app in ``app/``).
  It serves the page (``static/``), sends the X-ray images, and saves the labels.
  All rules about *which* images and *how* labels are stored live in
  ``toothfairyvision/landmarks.py``.
* **The page** (``static/index.html``, ``labeler.js``, ``labeler.css``) shows one
  X-ray at a time with zoom, pan and contrast controls. Clicking sets a point; the
  page sends the finished label here when you go to the next image.

Files (in ``annotations/condyles/`` in the project, NOT in ``data/``, so they are
tracked by git and backed up when you push; they contain only coordinates, no images):

* ``queue.json``          the 300 images to label and their order (made on first start)
* ``labels.json``         your labels
* ``labels_repeat.json``  the second-round labels (``--repeat``)

The API the page uses:

* ``GET  /api/state``             landmarks, queue and labels so far
* ``GET  /api/image/{name}``      one X-ray (only names that are in the queue)
* ``PUT  /api/labels/{name}``     save one image's label
* ``DELETE /api/labels/{name}``   remove one image's label

Only listens on 127.0.0.1 (this computer), never on the network.
"""

import argparse
import threading
from pathlib import Path
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from toothfairyvision import landmarks

# server.py lives in src/toothfairyvision/labeler/, so the project root is 3 levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DATA_DIR = PROJECT_ROOT / "data" / "PanoraDent"
ANNOTATION_DIR = PROJECT_ROOT / "annotations" / "condyles"


class LabelStore:
    """
    Holds the queue and the labels in memory and writes every change to disk at once.

    A lock makes sure two saves never write the file at the same time (the page
    normally sends one at a time, but a double click could send two).
    """

    def __init__(self, data_dir: Path, annotation_dir: Path, repeat: bool):
        self.data_dir = data_dir
        self.repeat = repeat
        self.main_file = annotation_dir / "labels.json"
        self.label_file = annotation_dir / ("labels_repeat.json" if repeat else "labels.json")

        full_queue = landmarks.load_or_create_queue(annotation_dir / "queue.json", data_dir)
        if repeat:
            # Round 2: the first 30 labelled images, labelled again WITHOUT seeing round 1.
            self.queue = landmarks.repeat_queue(full_queue, landmarks.load_labels(self.main_file))
        else:
            self.queue = full_queue
        self.names = {item["image"] for item in self.queue}

        self.labels = landmarks.load_labels(self.label_file)
        self._lock = threading.Lock()

    def image_path(self, name: str) -> Path:
        # Only names from the queue are allowed. This also stops requests such as
        # "../../secret.txt" from reading files outside the image folder.
        if name not in self.names:
            raise HTTPException(status_code=404, detail="This image is not in the labelling queue.")
        return self.data_dir / "images" / name

    def save(self, name: str, raw: dict) -> dict:
        path = self.image_path(name)
        with Image.open(path) as image:  # only reads the file header, fast
            width, height = image.size
        try:
            label = landmarks.clean_label(raw, width, height)
        except (ValueError, KeyError, TypeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        with self._lock:
            self.labels["images"][name] = label
            landmarks.write_json_atomically(self.label_file, self.labels)
        return label

    def delete(self, name: str) -> None:
        self.image_path(name)  # checks the name
        with self._lock:
            self.labels["images"].pop(name, None)
            landmarks.write_json_atomically(self.label_file, self.labels)


def create_app(store: LabelStore) -> FastAPI:
    """Build the web app around a LabelStore (a function, so tests can pass a temporary store)."""
    app = FastAPI(title="ToothFairyVision landmark labeller")

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/state")
    def state():
        return {
            "landmarks": [{"id": n, "title": landmarks.LANDMARK_TITLES[n]} for n in landmarks.LANDMARKS],
            "queue": store.queue,
            "labels": store.labels["images"],
            "repeat": store.repeat,
            "label_file": str(store.label_file.relative_to(PROJECT_ROOT))
            if store.label_file.is_relative_to(PROJECT_ROOT)
            else str(store.label_file),
        }

    @app.get("/api/image/{name}")
    def image(name: str):
        return FileResponse(store.image_path(name), media_type="image/jpeg")

    # Annotated[dict, Body()] = the JSON the page sends,
    # e.g. {"condyle_right": {"x": 1, "y": 2, "visible": true}, "condyle_left": {...}, ...}
    @app.put("/api/labels/{name}")
    def save_label(name: str, raw: Annotated[dict, Body()]):
        return {"saved": store.save(name, raw)}

    @app.delete("/api/labels/{name}")
    def delete_label(name: str):
        store.delete(name)
        return {"deleted": name}

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def main():
    """Entry point for ``uv run --group app tfv-label``."""
    import uvicorn

    parser = argparse.ArgumentParser(description="Label the condyle tops on PanoraDent X-rays.")
    parser.add_argument("--port", type=int, default=8001)  # 8000 is the detector app
    parser.add_argument("--repeat", action="store_true", help="second round on 30 images, saved separately")
    args = parser.parse_args()

    if not (DATA_DIR / "images").exists():
        raise SystemExit(f"PanoraDent not found in {DATA_DIR} (see the README).")

    store = LabelStore(DATA_DIR, ANNOTATION_DIR, repeat=args.repeat)
    if args.repeat and not store.queue:
        raise SystemExit("Label some images first: the repeat round re-labels the first 30 labelled images.")

    done = sum(item["image"] in store.labels["images"] for item in store.queue)
    print(f"{done} of {len(store.queue)} images labelled. Labels go to {store.label_file}")
    print(f"Open http://127.0.0.1:{args.port} in your browser (Ctrl+C to stop).")
    uvicorn.run(create_app(store), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
