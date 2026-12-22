# ToothFairyVision: full details

The longer version of the [README](../README.md): results, dataset, approach, limitations.

Object detection of dental findings on panoramic radiographs (OPGs): caries, missing teeth, impacted third
molars, root-canal-treated teeth, retained roots, periapical lesions and tooth fractures.

The project trains a **Faster R-CNN** (ResNet-50 FPN, PyTorch/torchvision) on the public PanoraDent dataset,
compares it with a **YOLO11** baseline, and evaluates both with the usual detection metrics (COCO mAP) and with
metrics used for clinical lesion detection (FROC, image-level sensitivity/specificity). A separate heatmap U-Net
finds the top of both condyles (see [Condyle landmarks](#condyle-landmarks)).

> **Not for clinical use.** This is a learning and portfolio project. The models have not been validated
> for diagnosis.

## Results

Validation set (191 images). The headline metric is mAP@0.5 on the 7 *target* classes (see [Dataset](#dataset)).

| Model | Input size | Epochs | val mAP@0.5 (7 target) | val mAP@[.5:.95] (7 target) | val mAP@0.5 (all 11) |
|---|---|---|---|---|---|
| Faster R-CNN, first baseline | 800 / 1333 (torchvision default) | 4 | – | – | 0.286 |
| Faster R-CNN (`configs/faster_rcnn.yaml`) | 1600 / 3264, multi-scale | 24 (best: 14) | **0.521** | 0.197 | 0.333 |
| YOLO11m (`notebooks/03_yolo.ipynb`) | 1280 | 56 (best: 36) | **0.522** | 0.218 | 0.337 |

Faster R-CNN details (validation set, from `uv run tfv-evaluate --split valid`):

* The best epoch was 14 of 24, picked by target-class mAP@0.5. Validation mAP fell after that while the
  training loss kept going down, a sign of overfitting.
* Sensitivity at 1 false positive per image (FROC), averaged over the 7 target classes: **0.71**. Per class it
  ranges from 0.55 (Dental Caries) and 0.56 (Periapical Lesion) up to 0.89 (Endodontically Treated Tooth) and
  0.96 (Impacted Third Molar).
* Image-level AUROC ("does this radiograph show the finding?") is 0.86 to 0.98 for six of the seven target
  classes. Tooth Fracture has only 6 positive validation images; at the global score threshold of 0.60
  (chosen on validation for the best macro-F1) the model reports no fracture at all.

**Test set** (189 images, evaluated **once** with the final models and the thresholds chosen on validation):

| Model | mAP@0.5 (7 target) | mAP@[.5:.95] (7 target) | mAP@0.5 (all 11) | Sensitivity at 1 FP / image |
|---|---|---|---|---|
| Faster R-CNN | 0.515 | 0.203 | 0.361 | 0.685 |
| YOLO11m | 0.539 | 0.202 | 0.378 | 0.735 |

Per class on the test set (AP = AP@[.5:.95]; sensitivity at 1 false positive per image, IoU ≥ 0.5):

| Class | Faster R-CNN AP | YOLO11m AP | Faster R-CNN sensitivity | YOLO11m sensitivity |
|---|---|---|---|---|
| Dental Caries | 0.139 | 0.115 | 0.500 | 0.484 |
| Endodontically Treated Tooth | 0.402 | 0.402 | 0.978 | 0.964 |
| Impacted Third Molar | 0.393 | 0.400 | 0.940 | 0.946 |
| Missing Tooth | 0.186 | 0.205 | 0.605 | 0.643 |
| Periapical Lesion (13 boxes) | 0.024 | 0.039 | 0.462 | 0.692 |
| Retained Root | 0.165 | 0.191 | 0.867 | 0.857 |
| Tooth Fracture (9 boxes) | 0.112 | 0.061 | 0.444 | 0.556 |

* The test results are close to validation, so the choices made on the validation set did not overfit it much.
* YOLO's higher mean sensitivity comes mostly from the two rare classes (13 and 9 boxes), where one or two boxes
  change the value a lot. On the five common classes the two models are practically equal.
* Boxes are found but not placed very exactly: AP@0.5 is much higher than AP@[.5:.95] for both models.
* At its threshold (0.10, best macro-F1 on validation) YOLO recognises none of the 12 test images with a
  periapical lesion; Faster R-CNN (0.60) recognises half of them.

### Condyle landmarks

350 images with my own clicks on the top of both condyles: 250 training (50 of them picked by active learning),
50 validation, 50 test. The final model works in two steps: a U-Net on the whole X-ray paints a rough heatmap, which
is cut out with a crop of each upper corner as a 4th input channel for a second U-Net. Three such crop models
(different seeds) and five whole-X-ray models are averaged.

| Final ensemble, errors in original pixels | Points | Median | Mean | Within 10 px | Within 20 px | Largest |
|---|---|---|---|---|---|---|
| Validation | 99 | 6.2 | 8.8 | 77 % | 95 % | 117 |
| **Test** (evaluated once) | 100 | **5.3** | 7.4 | 76 % | 94 % | 33 |
| Same person clicking twice (30 images) | 60 | 8.1 | 8.3 | 67 % | 98 % | 22 |

The validation images also chose the Gaussian widths and the training epoch. The comparison of the single models is
in the [README](../README.md#condyle-landmarks) and in `notebooks/04_condyle_landmarks.ipynb`. All labels come from
one person (me), so the errors measure agreement with my clicks, not with a clinical reference.

## Dataset

[PanoraDent](https://data.mendeley.com/datasets/2w8ppb94s4/1) is a public dataset of 1,295 de-identified adult
OPGs from two hospitals in Sylhet, Bangladesh. It has 8,204 bounding boxes in 11 classes and comes with YOLO and
COCO annotations, a fixed train/valid/test split (915/191/189) and five cross-validation folds. Licence: CC BY 4.0.

* **7 target classes** are used for the headline metrics: Dental Caries, Endodontically Treated Tooth, Impacted
  Third Molar, Missing Tooth, Periapical Lesion, Retained Root, Tooth Fracture. The other 4 (Attrition, Cyst,
  Periapical Abnormality, Periodontal Pocket) are used for training but have too few boxes to evaluate.
* Images come in two resolution groups: 4124×2020 px (G1, 894 images) and about 2048 px wide (G2, 401 images).

**Reference:** Kohinoor et al. (2026), [PanoraDent](https://doi.org/10.17632/2w8ppb94s4.1).

## Approach

* **Resolution.** torchvision's default resize (short side 800, long side ≤ 1333) shrinks a 4124 px wide OPG
  about 3×, so small findings such as caries end up only a few pixels wide. The model uses a short side of
  1600 (long side ≤ 3264) with multi-scale training (1344–1600). That brings both resolution groups to a
  similar pixel size per tooth.
* **Training.** COCO-pretrained weights; AdamW with 1 epoch of linear warm-up and cosine decay; mixed precision;
  horizontal flip and brightness/contrast augmentation (CLAHE available as an option); fixed seed.
* **Model selection.** The best epoch is chosen by validation mAP@0.5 on the target classes (not by
  validation loss). The score threshold is chosen on the validation set (best macro-F1).
* **Evaluation.** COCO mAP (torchmetrics), a confusion matrix, per-class precision/recall/F1, FROC
  (sensitivity at 0.25/0.5/1/2 false positives per image) and image-level sensitivity/specificity/AUROC.
  The test set is used once, at the end.
* **Fair comparison.** YOLO is trained with Ultralytics, but its predictions are scored with the same metric
  code as Faster R-CNN.

## Project structure

```
configs/faster_rcnn.yaml       all training settings (resolution, epochs, LR, augmentation, ...)
configs/condyles*.yaml         settings of the condyle models (crop, whole X-ray, guided)
annotations/condyles/          my condyle clicks and the labelling queue
notebooks/
  01_data_exploration.ipynb    dataset structure, class balance, image sizes, structured findings
  02_ML.ipynb                  Faster R-CNN: training, validation analysis, final test evaluation
  03_yolo.ipynb                YOLO11 baseline and comparison
  04_condyle_landmarks.ipynb   condyle landmarks: training, comparison and error analysis
src/toothfairyvision/
  panoradent_data.py           Dataset, DataLoader, class names, CV folds
  transforms.py                augmentation (flip, brightness/contrast, CLAHE)
  models.py                    Faster R-CNN construction, checkpoint save/load
  training.py                  training loop (AMP, LR schedule, best-epoch selection)
  metrics.py                   mAP, FROC, threshold sweep, image-level metrics
  plotting.py                  plots and evaluate_detector (confusion matrix, per-class P/R/F1)
  yolo.py                      helpers to evaluate Ultralytics YOLO with the same metrics
  train.py / evaluate.py       command-line entry points
  condyle_*.py                 condyle models: data, network, training, guided model, sigma search, analysis
  landmarks.py                 reading and writing the landmark labels
  app/                         local web app (server.py + static/ page, sample X-rays)
tests/                         unit tests on a tiny synthetic dataset (run in GitHub Actions)
```

## Reproducing

Requirements: [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (developed on an RTX 5070 Ti with 12 GB).
On Windows, uv installs the CUDA 12.8 build of PyTorch; on other systems it installs the CPU build (see
`pyproject.toml`).

```bash
uv sync                                    # core + dev dependencies
# download PanoraDent and unpack it to data/PanoraDent/

uv run tfv-train --config configs/faster_rcnn.yaml                       # ~2.5-3 h, writes models/faster_rcnn.pth
uv run tfv-evaluate --checkpoint models/faster_rcnn.pth --split valid
uv run tfv-evaluate --checkpoint models/faster_rcnn.pth --split test     # once, at the end

uv run tfv-train --cv-fold 0               # 5-fold protocol of the PanoraDent article (folds 0-4)
uv run tfv-train --max-images 8 --epochs 1 --name smoke                  # quick check that everything runs

uv sync --group yolo                       # optional: Ultralytics for notebooks/03_yolo.ipynb
uv run pytest                              # unit tests
uv run ruff check src tests                # lint
```

The final condyle ensemble is evaluated with:

```bash
uv run tfv-evaluate-condyles --split test --checkpoint models/condyles_guided.pth models/condyles_guided_seed1.pth models/condyles_guided_seed2.pth
```

The notebooks can either train themselves or load a checkpoint written by `tfv-train`.

## Web app

A small local website to try the trained model on an X-ray: upload your own panoramic radiograph or pick one of
the freely licensed examples, press **Analyze**, and the detected findings are drawn over the image (with a
confidence slider and a clickable legend). A tooth fairy pays one silver coin for every *Missing Tooth* and
*Retained Root* and keeps a "money owed" tag.

```bash
uv sync --group app                        # once: FastAPI + uvicorn
uv run --group app tfv-app                 # then open http://127.0.0.1:8000
```

It uses `models/faster_rcnn.pth`; if the YOLO weights (`runs/yolo11m_1280/weights/best.pt`) and the `yolo` group
are installed, YOLO11m can be picked as well. The server only listens on this computer (127.0.0.1).

## Limitations

* Two hospitals in one city; hospital, device and annotation batch coincide, so their effects cannot be
  separated. Results may not transfer to other devices or populations.
* About two thirds of the images (batch B) were annotated starting from a detector's draft boxes, which may
  bias the labels towards what a detector already finds.
* No inter-rater agreement is available, so there is no human performance level to compare against.
* Splits are at image level (no patient IDs), so two images of the same patient could be in different splits.
* Rare classes (Periapical Lesion: 13 test boxes, Tooth Fracture: 9) give very noisy per-class metrics.

## Future work

* Generalisation across hospitals/devices: train on one hospital, test on the other.
* Effect of the annotation batch (A vs. B) on the metrics.
* Experiment tracking (MLflow or Weights & Biases).
* Tooth-level reporting with FDI numbering (dental chart), e.g. using the structured findings.

## Licences

* My code and condyle labels (`annotations/condyles/`): [MIT](../LICENSE). This does **not** cover the X-ray images,
  which keep the licences below.
* PanoraDent data (Kohinoor et al., 2026): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset itself is not included in this repository.
  Some of its X-rays appear in the web app's examples (`src/toothfairyvision/app/static/samples/`), the demo, `docs/`
  and the notebook figures, partly resized or cropped and with boxes, markers or heatmaps drawn on them.
* The other example X-rays in the web app come from Wikimedia Commons (CC BY / CC BY-SA); author, licence and
  source of each are listed in `samples.json` there and shown in the app.
* The optional YOLO comparison uses [Ultralytics](https://github.com/ultralytics/ultralytics), which is licensed
  under **AGPL-3.0**. It is an optional dependency group (`uv sync --group yolo`) and is only imported by
  `notebooks/03_yolo.ipynb` and, only if it is installed, by the web app; the rest of `src/toothfairyvision/`
  does not depend on it.
