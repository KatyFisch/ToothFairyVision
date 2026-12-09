"""
ToothFairyVision: object detection of dental findings on panoramic radiographs (PanoraDent).

Modules
-------
panoradent_data : dataset, data loaders, class names, CV folds
transforms      : data augmentation (flip, brightness/contrast, CLAHE)
models          : Faster R-CNN construction and checkpoint save/load
training        : training loop (AMP, LR schedule, best-epoch selection)
metrics         : mAP, FROC, threshold sweep, image-level metrics
plotting        : visualisation and ``evaluate_detector``
yolo            : helpers to train/evaluate Ultralytics YOLO with the same metrics
train, evaluate : command-line entry points (``tfv-train``, ``tfv-evaluate``)
"""
