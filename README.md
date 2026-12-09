# ToothFairyVision

Finds dental findings on **panoramic X-rays** (orthopantomograms, OPGs): missing teeth, retained roots, caries,
root-canal-treated teeth, impacted wisdom teeth, periapical lesions and fractures. A Faster R-CNN trained on the
public PanoraDent dataset, with a local web app where a tooth fairy pays one silver coin per lost tooth.

![Demo: the web app analyzing two panoramic X-rays](docs/demo.gif)

<sub>[MP4 version](docs/demo.mp4). Both X-rays are from the PanoraDent validation set (not used for training).
They were picked because the model does well on them: in OPG_0358 it finds all 12 annotated findings, in
OPG_1082 all 19 plus one extra "missing tooth". Typical images are harder; see the numbers below.</sub>

> **Not for clinical use.** A learning and portfolio project; the model is not validated for diagnosis.

## Results

Faster R-CNN (ResNet-50 FPN, short side 1600) on the validation set (191 images), 7 target classes:

| mAP@0.5 | mAP@[.5:.95] | Sensitivity at 1 false positive / image |
|---|---|---|
| **0.52** | 0.20 | 0.71 (0.55 caries … 0.96 impacted molars) |

A YOLO11m baseline and the one-time test-set evaluation are still to do. More in [docs/details.md](docs/details.md).

## Quick start

Needs [uv](https://docs.astral.sh/uv/); an NVIDIA GPU is recommended. Put
[PanoraDent](https://doi.org/10.17632/2w8ppb94s4.1) in `data/PanoraDent/`.

```bash
uv sync                                                  # install
uv run tfv-train --config configs/faster_rcnn.yaml       # train (~3 h) -> models/faster_rcnn.pth
uv run tfv-evaluate --checkpoint models/faster_rcnn.pth --split valid

uv sync --group app && uv run --group app tfv-app        # web app -> http://127.0.0.1:8000
```

The web app runs only on your computer. Upload an OPG or pick an example, press **Analyze**, then explore the
boxes with the confidence slider and legend. Missing teeth and retained roots each earn a silver coin.

## Project layout

```
configs/                  training settings
notebooks/                01 data exploration · 02 Faster R-CNN · 03 YOLO baseline
src/toothfairyvision/     data, model, training, metrics, CLI entry points
src/toothfairyvision/app/ web app (FastAPI server + page + example X-rays)
tests/                    unit tests (uv run pytest)
docs/details.md           approach, dataset, limitations, full results
```

## Data and licences

* [PanoraDent](https://doi.org/10.17632/2w8ppb94s4.1) (Kohinoor et al., 2026), CC BY 4.0: 1,295 adult OPGs,
  11 classes. Only the example images in the web app are included here.
* The other example X-rays are from Wikimedia Commons (CC BY / CC BY-SA). Their credits are in
  `src/toothfairyvision/app/static/samples/samples.json` and are shown in the app.
* The optional YOLO baseline uses Ultralytics (AGPL-3.0, `uv sync --group yolo`).
