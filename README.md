# ToothFairyVision

Finds dental findings on **panoramic X-rays** (orthopantomograms, OPGs): missing teeth, retained roots, caries,
root-canal-treated teeth, impacted wisdom teeth, periapical lesions and fractures. A Faster R-CNN trained on the
public PanoraDent dataset, with a local web app where a tooth fairy pays one silver coin per lost tooth.
A second model, a heatmap U-Net, finds the top of both **condyles** (the jaw joints), trained and tested on
350 images I labelled myself.

![Demo: the web app analyzing two panoramic X-rays](docs/demo.gif)

<sub>[MP4 version](docs/demo.mp4). Both X-rays are from the PanoraDent validation set (not used for training).
They were picked because the model does well on them: in OPG_0358 it finds all 12 annotated findings, in
OPG_1082 all 19 plus one extra "missing tooth". Typical images are harder; see the numbers below. The cyan
rings are the condyle tops found by the landmark model.</sub>

> **Not for clinical use.** A learning and portfolio project; the model is not validated for diagnosis.

## Results

Test set (189 images), evaluated once after all decisions were final; 7 target classes, validation (191 images)
in brackets:

| | mAP@0.5 | mAP@[.5:.95] | Sensitivity at 1 false positive / image |
|---|---|---|---|
| **Faster R-CNN** (ResNet-50 FPN, short side 1600) | 0.51 (0.52) | 0.20 (0.20) | 0.69 (0.71) |
| YOLO11m baseline (1280) | 0.54 (0.52) | 0.20 (0.22) | 0.73 (0.69) |

The two detectors are about equally good. More in [docs/details.md](docs/details.md).

### Condyle landmarks

PanoraDent has no landmarks, so I clicked the top of both condyles on 350 images with a small labelling tool
(`tfv-label`): 250 training (including 50 picked by active learning), 50 validation and 50 test images, using
PanoraDent's split. 30 images were labelled a second time to measure how exactly a human repeats the click. A
U-Net (pretrained ResNet-50 encoder) paints a heatmap whose peak is the condyle top; the peak height is shown as
confidence. The app uses two steps: a U-Net on the whole X-ray says roughly where each condyle is, and its
heatmap is cut out together with a crop of each upper corner as a 4th input channel for a precise crop U-Net
(an ensemble of 3, heatmaps averaged). The widths of the Gaussian training targets were chosen with an Optuna
search (`tfv-tune-condyles`: 7.4 px for the whole-X-ray model, 15.2 px for the crop models).

**Test set** (50 images, 100 points, evaluated once, only for the final ensemble), errors in original image pixels
(images are 2048–4124 px wide): median **5.3 px**, mean 7.3 px, 94 % within 20 px, largest error 33 px. The same
person clicking twice differs by a median of 8.1 px, so the model is about as consistent with my clicks as I am.

The models were compared on the **validation set** (50 images, 99 points). These images also chose the Gaussian
widths and the training epoch, so the numbers can be slightly optimistic:

| | Median error | Within 20 px | Mean error |
|---|---|---|---|
| Always the average position (baseline) | 135 px | – | – |
| Simple Baseline (ResNet-50 + deconvolutions, before the search) | 7.2 px | 91 % | 15.7 px |
| U-Net on crops (`configs/condyles.yaml`) | 6.0 px | 93 % | 16.3 px |
| U-Net on the whole X-ray (`configs/condyles_full_shared.yaml`) | 5.7 px | 92 % | 10.2 px |
| Guided crop U-Net (both steps, one model) | 5.8 px | 94 % | 11.5 px |
| **Guided crop U-Net, ensemble of 3** (used in the app) | 6.2 px | **95 %** | **8.8 px** |
| Same person clicking twice (30 images) | 8.1 px | – | – |

The crop U-Net is as precise as a repeated human click on typical images, but on a few images it picks the
wrong structure (up to about 750 px off) because it only sees one corner. The whole-X-ray model never makes
such mistakes but sees less detail; the guided model combines both. Training, metrics, the best and worst images
and an explanation of heatmaps, loss and network are in `notebooks/04_condyle_landmarks.ipynb`.

## Quick start

Needs [uv](https://docs.astral.sh/uv/); an NVIDIA GPU is recommended. Put
[PanoraDent](https://doi.org/10.17632/2w8ppb94s4.1) in `data/PanoraDent/`.

```bash
uv sync                                                  # install
uv run tfv-train --config configs/faster_rcnn.yaml       # train (~3 h) -> models/faster_rcnn.pth
uv run tfv-evaluate --checkpoint models/faster_rcnn.pth --split valid
uv run tfv-tune-condyles                                 # condyles: search the Gaussian widths (~14 h)
# then run notebooks/04_condyle_landmarks.ipynb: trains all condyle models with the best widths (~4.5 h)

uv sync --group app && uv run --group app tfv-app        # web app -> http://127.0.0.1:8000
uv run --group app tfv-label                             # labelling tool -> http://127.0.0.1:8001
```

The web app runs only on your computer. Upload an OPG or pick an example, press **Analyze**, then explore the
boxes with the confidence slider and legend. Missing teeth and retained roots each earn a silver coin. If the
condyle models exist (`models/condyles_app.json`, written by the notebook), the condyle tops are marked too
(switch them off with **Condyles**).

## Data and licences

* My code and condyle labels (`annotations/condyles/`): [MIT](LICENSE). This does **not** cover the X-ray images,
  which keep the licences below.
* [PanoraDent](https://doi.org/10.17632/2w8ppb94s4.1) (Kohinoor et al., 2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
  1,295 adult OPGs, 11 classes. The dataset itself is not included here, but some of its X-rays appear in the web
  app's examples, the demo, `docs/` and the notebook figures, partly resized or cropped and with boxes, markers or
  heatmaps drawn on them.
* The other example X-rays are from Wikimedia Commons (CC BY / CC BY-SA). Their credits are in
  `src/toothfairyvision/app/static/samples/samples.json` and are shown in the app.
* The optional YOLO baseline uses Ultralytics (AGPL-3.0, `uv sync --group yolo`).
