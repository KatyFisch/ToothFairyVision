"""
ToothFairyVision web app: a small local website around the trained detectors.

Start it with::

    uv sync --group app            # once: installs FastAPI + uvicorn
    uv run --group app tfv-app     # then open http://127.0.0.1:8000

How the pieces fit together
---------------------------
* **FastAPI** (this file) is the web server. It serves the web page (``static/``)
  and offers a small JSON API that the page calls with JavaScript:

  - ``GET  /api/models``   which detectors can be used (Faster R-CNN, YOLO if installed)
  - ``GET  /api/samples``  the example X-rays shown in the gallery (``static/samples/samples.json``)
  - ``POST /api/analyze``  run a detector on an uploaded image or on a sample; if the
    condyle model exists, the answer also holds the two condyle tops (landmarks)

* **The browser** (``static/index.html``, ``app.js``, ``style.css``) draws the boxes,
  the legend, the confidence slider and the tooth fairy animation. The server only
  sends numbers (boxes, classes, scores); all the drawing happens in the page.

* The server returns every box above a low score (``MIN_SCORE``). The page then
  filters them with the confidence slider, so moving the slider does not need a
  new model run. The slider starts at the model's own threshold (0.60 for
  Faster R-CNN, chosen on the validation set for the best macro-F1).

Only listens on 127.0.0.1 (this computer), never on the network.
"""

import io
import json
import threading
import time
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from toothfairyvision.condyle_data import FLIPPED, make_crop, make_guided_crop
from toothfairyvision.condyle_full import decode_full, input_to_box, prepare_full_image
from toothfairyvision.condyle_guided import APP_MANIFEST, hint_model_paths, make_hint
from toothfairyvision.condyle_model import decode_heatmaps, load_condyle_models
from toothfairyvision.condyle_train import predict_heatmaps
from toothfairyvision.landmarks import LANDMARKS
from toothfairyvision.models import load_checkpoint
from toothfairyvision.panoradent_data import get_device

# ---------------------------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------------------------

# server.py lives in src/toothfairyvision/app/, so the project root is 3 levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLES_DIR = STATIC_DIR / "samples"

FASTER_RCNN_CHECKPOINT = PROJECT_ROOT / "models" / "faster_rcnn.pth"
YOLO_WEIGHTS = PROJECT_ROOT / "runs" / "yolo11m_1280" / "weights" / "best.pt"
YOLO_IMGSZ = 1280  # the image size YOLO was trained with (runs/yolo11m_1280/args.yaml)
# The condyle landmark model(s). The notebook (04_condyle_landmarks.ipynb) writes
# models/condyles_app.json (APP_MANIFEST) with the guided models to use; several = an ensemble
# whose heatmaps are averaged. Each guided checkpoint names the full-image model(s) that make
# its hint. Without that file the app uses CONDYLE_CHECKPOINT alone. Any other condyle
# checkpoint (crop model: models/condyles.pth, full-image model) works here too.
CONDYLE_CHECKPOINT = PROJECT_ROOT / "models" / "condyles_guided.pth"
# Condyle points below this confidence (heatmap peak) are drawn as "unsure". On the validation
# set the clear failures had confidences around 0.02, normal points around 0.9.
CONDYLE_UNSURE_BELOW = 0.3

# Boxes below this score are not even sent to the page. It is also the lowest
# value of the confidence slider.
MIN_SCORE = 0.20

# Classes that earn a silver coin from the tooth fairy. A retained root is a tooth
# whose crown is gone (only the root is left in the jaw), so for the tooth fairy
# the tooth counts as lost too.
COIN_CLASSES = ("Missing Tooth", "Retained Root")

# Uploads bigger than this are refused (a PanoraDent OPG is about 1-2 MB).
MAX_UPLOAD_BYTES = 40 * 1024 * 1024


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------
# Both detectors have the same small interface: ``predict(pil_image)`` returns a
# list of ``{"label": str, "score": float, "box": [x1, y1, x2, y2]}`` in pixel
# coordinates of the image that was passed in.


class FasterRCNNDetector:
    """The project's main model, loaded from ``models/faster_rcnn.pth`` (written by tfv-train)."""

    id = "faster_rcnn"
    name = "Faster R-CNN (ResNet-50 FPN)"

    def __init__(self, checkpoint_path: Path, device: torch.device):
        self.device = device
        # load_checkpoint rebuilds the model with the resize settings stored in the
        # checkpoint (short side 1600 at evaluation) and puts it in eval mode.
        self.model, checkpoint = load_checkpoint(checkpoint_path, device)
        self.class_names = checkpoint["class_names"]  # {1: "Attrition", ...}; 0 is background
        # The threshold tuned on the validation set (see evaluate.py); 0.5 if missing.
        self.default_threshold = float(checkpoint.get("score_threshold", 0.5))
        # Faster R-CNN normally drops boxes below 0.05; we want everything down to MIN_SCORE.
        self.model.roi_heads.score_thresh = min(self.model.roi_heads.score_thresh, MIN_SCORE)

    @torch.inference_mode()  # like torch.no_grad(), slightly faster, no gradients are stored
    def predict(self, image: Image.Image) -> list[dict]:
        # Same preprocessing as PanoraDentDataset: RGB, float in [0, 1], shape (3, H, W).
        # The model's own transform does the ImageNet normalisation and the resize.
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).to(self.device)

        # Mixed precision on the GPU, like in training (faster, less memory).
        with torch.autocast(device_type="cuda", enabled=self.device.type == "cuda"):
            output = self.model([tensor])[0]

        detections = []
        for box, label, score in zip(output["boxes"].tolist(), output["labels"].tolist(), output["scores"].tolist()):
            if score >= MIN_SCORE:
                detections.append({"label": self.class_names[label], "score": score, "box": box})
        return detections


class YoloDetector:
    """
    The YOLO11m baseline from notebooks/03_yolo.ipynb.

    Optional: only offered when Ultralytics is installed (``uv sync --group yolo``,
    AGPL-3.0, see the README) and the trained weights exist.
    """

    id = "yolo"
    name = "YOLO11m (baseline)"
    # No threshold was tuned for YOLO yet; 0.25 is Ultralytics' own default.
    default_threshold = 0.25

    def __init__(self, weights_path: Path):
        from ultralytics import YOLO  # imported here so the app also runs without Ultralytics

        self.model = YOLO(str(weights_path))

    def predict(self, image: Image.Image) -> list[dict]:
        # Ultralytics boxes are already in pixel coordinates of the original image,
        # and result.names maps its class IDs (0-10) to the class names.
        result = self.model.predict(
            source=image.convert("RGB"), imgsz=YOLO_IMGSZ, conf=MIN_SCORE, max_det=300, verbose=False
        )[0]
        boxes = result.boxes
        return [
            {"label": result.names[int(c)], "score": float(s), "box": b}
            for b, c, s in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist())
        ]


def yolo_available() -> bool:
    """True if the YOLO weights exist and Ultralytics can be imported."""
    if not YOLO_WEIGHTS.exists():
        return False
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return False
    return True


class CondyleLocator:
    """
    Finds the top of both condyles (the jaw joints) with the heatmap model from
    ``condyle_model.py``, exactly as in the notebook:

    1. cut the standard crop around each upper corner of the image (the image-left crop is
       mirrored, as in training, so both look like the same side),
    2. let the network paint a heatmap for each crop (without the flip test, see ``predict``),
    3. take the peak of each heatmap (sub-pixel), map it back to image pixels; the peak
       height is the confidence.

    A full-image model (``model.input: full``, see ``condyle_full.py``) instead gets the
    whole X-ray and paints both heatmaps at once; the checkpoint says which kind it is.

    A guided model (``model.hint_dir``, see ``condyle_guided.py``) works in two steps:
    first the full-image model paints its heatmap of the whole X-ray (the "hint"), then
    each crop gets the same cut of the hint as a 4th channel, exactly as in training.

    Several checkpoints (same kind, e.g. guided models trained with different seeds) are
    used as an ensemble: their heatmaps are averaged (``HeatmapEnsemble``). The hint
    models can be an ensemble too (recorded in the guided checkpoint).

    Works on any image, but it was only trained on PanoraDent OPGs: on other images
    expect low confidences (shown as "unsure" in the page).
    """

    def __init__(self, checkpoint_paths: list[Path] | Path, device: torch.device):
        self.device = device
        if isinstance(checkpoint_paths, (str, Path)):
            checkpoint_paths = [Path(checkpoint_paths)]  # one model
        self.model, checkpoints = load_condyle_models(checkpoint_paths, device)
        model_config = checkpoints[0]["config"]["model"]
        if any(c["config"]["model"] != model_config for c in checkpoints[1:]):
            raise ValueError("All condyle models of an ensemble need the same model settings.")
        self.input_size = model_config["input_size"]
        self.full_image = model_config.get("input", "crops") == "full"
        self.files = list(checkpoint_paths)  # every file this locator depends on (for reloading)
        # Guided model: load the full-image model(s) that make the hints as well.
        self.hint_model, self.hint_input_size = None, None
        if model_config.get("hint_dir"):
            hint_paths = hint_model_paths(checkpoints[0])
            if any(hint_model_paths(c) != hint_paths for c in checkpoints[1:]):
                raise ValueError("All guided models of an ensemble need hints from the same models.")
            missing = [str(path) for path in hint_paths if not path.exists()]
            if missing:
                raise FileNotFoundError(f"The guided condyle model needs its full-image model(s): {missing}")
            self.hint_model, hint_checkpoints = load_condyle_models(hint_paths, device)
            self.hint_input_size = hint_checkpoints[0]["config"]["model"]["input_size"]
            self.files += hint_paths

    def predict(self, image: Image.Image) -> list[dict]:
        grey = image.convert("L")  # the model was trained on greyscale images
        if self.full_image:
            return self._predict_full(grey)
        if self.hint_model is not None:
            # Step 1: the full-image model's heatmap (1280 x 640), stretched back to the
            # X-ray's size so it can be cut with the X-ray's crop boxes (as load_hint does).
            hint = make_hint(self.hint_model, grey, self.hint_input_size, self.device)
            hint = hint.resize(grey.size, Image.BILINEAR)
            # Step 2: X-ray crop + same cut of the hint = 4 channels.
            crops = [make_guided_crop(grey, hint, landmark, self.input_size) for landmark in LANDMARKS]
        else:
            crops = [make_crop(grey, landmark, self.input_size) for landmark in LANDMARKS]
        batch = torch.stack([tensor for tensor, _ in crops])
        # No flip test: on the validation set it made the U-Net slightly worse (median 6.7
        # instead of 6.0 px). The network never saw mirrored crops in training, see the notebook.
        heatmaps = predict_heatmaps(self.model, batch, self.device, flip_test=False)
        points, confidences = decode_heatmaps(heatmaps, self.model.stride)
        results = []
        for landmark, (_, crop), (u, v), confidence in zip(LANDMARKS, crops, points.tolist(), confidences.tolist()):
            x, y = crop.from_crop(u, v)  # crop pixels -> image pixels (undoes resize and mirroring)
            results.append({
                "landmark": landmark,
                # PanoraDent images show the patient's right on the image's left (the mirrored crop).
                "side": "R" if not FLIPPED[landmark] else "L",
                "x": x,
                "y": y,
                "confidence": confidence,
            })
        return results

    def _predict_full(self, grey: Image.Image) -> list[dict]:
        """Whole X-ray in; two heatmaps (one per condyle) or one shared heatmap with two blobs out."""
        size = tuple(self.input_size)  # (width, height)
        batch = prepare_full_image(grey, size).unsqueeze(0)  # (1, 3, H, W)
        heatmaps = predict_heatmaps(self.model, batch, self.device)  # (1, 2, H, W) or shared: (1, H, W)
        points, confidences = decode_full(heatmaps, self.model.stride)  # both: [right, left]
        box = (0, 0, grey.width, grey.height)
        results = []
        for k, landmark in enumerate(LANDMARKS):
            x, y = input_to_box(box, size, *points[0, k].tolist())  # input pixels -> image pixels
            results.append({
                "landmark": landmark,
                "side": "R" if not FLIPPED[landmark] else "L",
                "x": x,
                "y": y,
                "confidence": confidences[0, k].item(),
            })
        return results


class DetectorRegistry:
    """
    Loads each detector the first time it is needed and keeps it in memory.

    A lock makes sure only one image is analysed at a time: two requests at once
    would otherwise both put a model on the GPU and could run out of memory.
    """

    def __init__(self):
        self.device = get_device()
        self._detectors = {}
        self._condyles = None  # CondyleLocator, loaded on first use
        self._condyles_modified = None  # modification time of the checkpoint we loaded
        self._lock = threading.Lock()

    @staticmethod
    def condyle_checkpoints() -> list[Path]:
        """The condyle model(s) to use: the list in models/condyles_app.json, else CONDYLE_CHECKPOINT."""
        if APP_MANIFEST.exists():
            return [PROJECT_ROOT / path for path in json.loads(APP_MANIFEST.read_text())["condyle_models"]]
        return [CONDYLE_CHECKPOINT]

    def condyles_available(self) -> bool:
        return all(path.exists() for path in self.condyle_checkpoints())

    def _condyle_file_times(self) -> tuple:
        """Modification times of the manifest and of every checkpoint the loaded locator uses."""
        files = [APP_MANIFEST] + (self._condyles.files if self._condyles is not None else [])
        return tuple(path.stat().st_mtime if path.exists() else None for path in files)

    def condyle_locator(self) -> "CondyleLocator":
        # Reload whenever a file has changed since we loaded it (its modification time is
        # different). Training writes a new best epoch into a checkpoint while the app may
        # already be running; without this check the app would keep using whatever
        # (possibly untrained) model was there when it started. The guided model's hint
        # models and the manifest count too.
        if self._condyles is None or self._condyles_modified != self._condyle_file_times():
            if self._condyles is not None:
                print("A condyle model has changed: reloading the condyle model(s).")
            self._condyles = CondyleLocator(self.condyle_checkpoints(), self.device)
            self._condyles_modified = self._condyle_file_times()  # now including all its files
        return self._condyles

    def available(self) -> list[dict]:
        models = []
        if FASTER_RCNN_CHECKPOINT.exists():
            models.append({"id": FasterRCNNDetector.id, "name": FasterRCNNDetector.name})
        if yolo_available():
            models.append({"id": YoloDetector.id, "name": YoloDetector.name})
        return models

    def get(self, model_id: str):
        if model_id not in self._detectors:
            if model_id == FasterRCNNDetector.id and FASTER_RCNN_CHECKPOINT.exists():
                self._detectors[model_id] = FasterRCNNDetector(FASTER_RCNN_CHECKPOINT, self.device)
            elif model_id == YoloDetector.id and yolo_available():
                self._detectors[model_id] = YoloDetector(YOLO_WEIGHTS)
            else:
                raise HTTPException(status_code=400, detail=f"Model '{model_id}' is not available.")
        return self._detectors[model_id]

    def predict(self, model_id: str, image: Image.Image) -> tuple[list[dict], float, float]:
        """Returns (detections, the model's default threshold, seconds the model took)."""
        with self._lock:
            detector = self.get(model_id)
            start = time.perf_counter()
            detections = detector.predict(image)
            seconds = time.perf_counter() - start
        return detections, detector.default_threshold, seconds

    def predict_condyles(self, image: Image.Image) -> tuple[list[dict], float]:
        """Returns (the two condyle points, seconds); ([], 0) if there is no condyle model."""
        if not self.condyles_available():
            return [], 0.0
        with self._lock:
            locator = self.condyle_locator()
            start = time.perf_counter()
            condyles = locator.predict(image)
            seconds = time.perf_counter() - start
        return condyles, seconds


# ---------------------------------------------------------------------------
# Web app
# ---------------------------------------------------------------------------

app = FastAPI(title="ToothFairyVision")
registry = DetectorRegistry()


def load_samples() -> list[dict]:
    """The gallery entries, with the URL the page uses to show each image."""
    samples = json.loads((SAMPLES_DIR / "samples.json").read_text(encoding="utf-8"))
    for sample in samples:
        sample["id"] = Path(sample["file"]).stem
        sample["url"] = f"/static/samples/{sample['file']}"
    return samples


def open_image(data: bytes) -> Image.Image:
    """Decode uploaded bytes into an RGB PIL image, or answer with a clear error."""
    try:
        image = Image.open(io.BytesIO(data))
        # Phone photos store their rotation in EXIF; apply it so the boxes match what you see.
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")
    except Exception as error:  # PIL raises several different error types
        message = "This file is not an image the app can read (try JPG or PNG)."
        raise HTTPException(status_code=400, detail=message) from error


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/models")
def list_models():
    return {"models": registry.available(), "device": str(registry.device)}


@app.get("/api/samples")
def list_samples():
    return {"samples": load_samples()}


# A plain ``def`` (not ``async def``): FastAPI then runs it in a worker thread, so a
# slow model run does not block the server from answering other requests.
@app.post("/api/analyze")
def analyze(
    # Annotated[...] tells FastAPI where each value comes from (form fields of the request).
    model: Annotated[str, Form()] = "faster_rcnn",
    sample_id: Annotated[str | None, Form()] = None,
    file: Annotated[UploadFile | None, File()] = None,
):
    # 1. Get the image: either one of the gallery samples or an uploaded file.
    if sample_id:
        sample = next((s for s in load_samples() if s["id"] == sample_id), None)
        if sample is None:
            raise HTTPException(status_code=404, detail="Unknown sample.")
        image = open_image((SAMPLES_DIR / sample["file"]).read_bytes())
    elif file is not None:
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="The image is too large (max 40 MB).")
        image = open_image(data)
    else:
        raise HTTPException(status_code=400, detail="Send either an image file or a sample_id.")

    # 2. Run the detector, then the condyle model (if it was trained).
    detections, default_threshold, seconds = registry.predict(model, image)
    detections.sort(key=lambda d: d["score"], reverse=True)
    condyles, condyle_seconds = registry.predict_condyles(image)

    # 3. Send back numbers only; the page draws everything.
    return {
        "model": model,
        "width": image.width,
        "height": image.height,
        "default_threshold": default_threshold,
        "min_score": MIN_SCORE,
        "coin_classes": list(COIN_CLASSES),
        "seconds": round(seconds, 2),
        "device": str(registry.device),
        "detections": [
            {"label": d["label"], "score": round(d["score"], 4), "box": [round(v, 1) for v in d["box"]]}
            for d in detections
        ],
        "condyles": [
            {"landmark": c["landmark"], "side": c["side"], "x": round(c["x"], 1), "y": round(c["y"], 1),
             "confidence": round(c["confidence"], 3)}
            for c in condyles
        ],
        "condyle_unsure_below": CONDYLE_UNSURE_BELOW,
        "condyle_seconds": round(condyle_seconds, 2),
    }


# Everything in static/ (JavaScript, CSS, sample images) is served under /static/.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main():
    """Entry point for ``uv run --group app tfv-app``."""
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the ToothFairyVision web app on this computer.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    # Load the default model now, so the first click on "Analyze" is not slow.
    print(f"Loading Faster R-CNN on {registry.device} ...")
    detector = registry.get(FasterRCNNDetector.id)
    # The very first run on the GPU is slow (~15 s: CUDA picks its algorithms then), so
    # do it once on a blank image now instead of on the user's first click.
    detector.predict(Image.new("RGB", (2048, 1024)))
    if registry.condyles_available():
        print("Loading the condyle model ...")
        registry.condyle_locator().predict(Image.new("RGB", (2048, 1024)))  # same warm-up
    else:
        print(f"No condyle model at {registry.condyle_checkpoints()}: condyles are not shown.")
    print(f"Open http://127.0.0.1:{args.port} in your browser (Ctrl+C to stop).")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
