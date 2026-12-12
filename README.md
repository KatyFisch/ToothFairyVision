# ToothFairyVision

Finds dental findings on **panoramic X-rays** (orthopantomograms, OPGs): missing teeth, retained roots, caries,
root-canal-treated teeth, impacted wisdom teeth, periapical lesions and fractures. A Faster R-CNN trained on the
public PanoraDent dataset, with a local web app where a tooth fairy pays one silver coin per lost tooth.
A second model, a heatmap U-Net, finds the top of both **condyles** (the jaw joints), trained on 300 images
I labelled myself.

![Demo: the web app analyzing two panoramic X-rays](docs/demo.gif)

<sub>[MP4 version](docs/demo.mp4). Both X-rays are from the PanoraDent validation set (not used for training).
They were picked because the model does well on them: in OPG_0358 it finds all 12 annotated findings, in
OPG_1082 all 19 plus one extra "missing tooth". Typical images are harder; see the numbers below. The cyan
rings are the condyle tops found by the landmark model.</sub>

> **Not for clinical use.** A learning and portfolio project; the model is not validated for diagnosis.

## Results

Faster R-CNN (ResNet-50 FPN, short side 1600) on the validation set (191 images), 7 target classes:

| mAP@0.5 | mAP@[.5:.95] | Sensitivity at 1 false positive / image |
|---|---|---|
| **0.52** | 0.20 | 0.71 (0.55 caries … 0.96 impacted molars) |

A YOLO11m baseline and the one-time test-set evaluation are still to do. More in [docs/details.md](docs/details.md).

### Condyle landmarks

PanoraDent has no landmarks, so I clicked the top of both condyles on 300 images with a small labelling tool
(`tfv-label`): 200 training, 50 validation and 50 test images, using PanoraDent's split. 30 images were labelled
a second time to measure how exactly a human repeats the click. The model cuts a crop around each upper corner
of the X-ray and a U-Net (pretrained ResNet-50 encoder) paints a heatmap whose peak is the condyle top; the
peak height is shown as confidence. Validation set, 99 points, errors in original image pixels (images are
2048–4124 px wide):

| | Median error | Within 20 px | Mean error |
|---|---|---|---|
| Always the average position (baseline) | 139 px | – | – |
| Simple Baseline (ResNet-50 + deconvolutions) | 7.2 px | 91 % | 15.7 px |
| **U-Net** (`configs/condyles.yaml`, used in the app) | **6.0 px** | 89 % | 23.5 px |
| Same person clicking twice (30 images) | 8.1 px | – | – |

The U-Net is as precise as a repeated human click on typical images. The higher mean comes from a few images
where it picks the wrong structure (OPG_0123: about 700 px off), usually with a low confidence, which the app
shows as "unsure". Averaging with a mirrored copy of each crop ("flip test") lowered the mean to 18.8 px but
made the median worse (6.7 px), so the app does not use it. Training, metrics, the best and worst images and an
explanation of heatmaps, loss and network are in `notebooks/04_condyle_landmarks.ipynb`. The test set is not
evaluated yet.

## Quick start

Needs [uv](https://docs.astral.sh/uv/); an NVIDIA GPU is recommended. Put
[PanoraDent](https://doi.org/10.17632/2w8ppb94s4.1) in `data/PanoraDent/`.

```bash
uv sync                                                  # install
uv run tfv-train --config configs/faster_rcnn.yaml       # train (~3 h) -> models/faster_rcnn.pth
uv run tfv-evaluate --checkpoint models/faster_rcnn.pth --split valid
uv run tfv-train-condyles                                # condyle U-Net (~25 min) -> models/condyles.pth

uv sync --group app && uv run --group app tfv-app        # web app -> http://127.0.0.1:8000
uv run --group app tfv-label                             # labelling tool -> http://127.0.0.1:8001
```

The web app runs only on your computer. Upload an OPG or pick an example, press **Analyze**, then explore the
boxes with the confidence slider and legend. Missing teeth and retained roots each earn a silver coin. If
`models/condyles.pth` exists, the condyle tops are marked too (switch them off with **Condyles**).

## Data and licences

* [PanoraDent](https://doi.org/10.17632/2w8ppb94s4.1) (Kohinoor et al., 2026), CC BY 4.0: 1,295 adult OPGs,
  11 classes. Only the example images in the web app are included here. The condyle labels in
  `annotations/condyles/` are my own.
* The other example X-rays are from Wikimedia Commons (CC BY / CC BY-SA). Their credits are in
  `src/toothfairyvision/app/static/samples/samples.json` and are shown in the app.
* The optional YOLO baseline uses Ultralytics (AGPL-3.0, `uv sync --group yolo`).
