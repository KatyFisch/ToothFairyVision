"""
Training loop for Faster R-CNN.

The notebook ``02_ML.ipynb`` and the command-line script (``tfv-train``) both
call ``fit`` from here, so there is only one copy of the training logic.

Main ingredients (each one is explained where it is used):
* reproducibility via ``set_seed``
* AdamW + learning-rate warm-up followed by cosine decay
* mixed precision (AMP) to save GPU memory and time
* model selection by **validation mAP** (not validation loss), with the best
  epoch saved as a checkpoint
"""

import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from toothfairyvision.metrics import compute_map
from toothfairyvision.models import save_checkpoint

LOSS_NAMES = ["loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"]


def set_seed(seed: int):
    """
    Seed Python, NumPy and PyTorch so runs are (mostly) repeatable.

    Some CUDA kernels are non-deterministic, so two GPU runs can still differ
    slightly; forcing full determinism would make training noticeably slower.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def limit_gpu_memory(device, fraction):
    """
    Cap how much GPU memory PyTorch may use, e.g. ``fraction=0.8`` -> 80% of the card.

    Why this matters on Windows laptops: when the GPU is full, the NVIDIA driver can
    silently move the overflow into normal system RAM ("sysmem fallback"). Nothing
    crashes, but training becomes 5-50x slower. With a cap, PyTorch first frees its
    own cache of unused blocks when it reaches the limit and tries again; only if the
    memory is really needed does it raise an out-of-memory error, which is much easier
    to notice than a mysteriously slow epoch.

    The cap must leave room for everything else on the GPU (the Windows desktop and
    VS Code use roughly 1 GB). ``None`` or 0 means no cap.
    """
    if device.type == "cuda" and fraction:
        # This function needs a GPU *number*; torch.device("cuda") has none, so fall back
        # to the GPU PyTorch is currently using (0 on a single-GPU laptop).
        index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(fraction, index)
        total_gb = torch.cuda.get_device_properties(index).total_memory / 2**30
        print(f"GPU memory capped at {fraction:.0%} of {total_gb:.1f} GB = {fraction * total_gb:.1f} GB")

        # The cap only limits THIS process. If another program (a second notebook, a
        # training in a terminal) already holds GPU memory, both together can still overflow
        # the card, and then every epoch crawls (it happened: 3 epochs took 40 minutes instead
        # of 1). So stop right away if the memory we may need is not actually free.
        # device_memory_used asks the NVIDIA driver (NVML) and counts every program on the card.
        # (torch.cuda.mem_get_info does not: on Windows it ignores other programs' memory.)
        try:
            used_gb = torch.cuda.device_memory_used(index) / 2**30
            # Memory this process already holds (e.g. a notebook cell rerun after an earlier
            # training) is ours to reuse, so it does not count as "used by another program".
            torch.cuda.empty_cache()
            own_gb = torch.cuda.memory_reserved(index) / 2**30
            free_gb = total_gb - used_gb + own_gb
        except Exception:  # NVML not available: skip the check rather than block training
            return
        if free_gb < fraction * total_gb:
            raise RuntimeError(
                f"Only {free_gb:.1f} GB of GPU memory are free, but this training may use "
                f"{fraction * total_gb:.1f} GB. Another program is using the GPU, probably a second "
                "notebook kernel or training run. Stop it (in a notebook: Restart or Shut Down the "
                "kernel) and start again; otherwise the training would run many times slower."
            )


def _amp_enabled(use_amp, device):
    """Mixed precision (float16) is only used on CUDA GPUs; on CPU/MPS we run in float32."""
    return bool(use_amp) and device.type == "cuda"


def _to_device(images, targets, device):
    """Move a batch to the GPU. Non-tensor entries (like image_path) stay as they are."""
    images = [img.to(device, non_blocking=True) for img in images]
    targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
    return images, targets


def build_optimizer_and_scheduler(model, lr, weight_decay, epochs, steps_per_epoch, warmup_epochs=1):
    """
    AdamW with a per-iteration learning-rate schedule:

    * **warm-up**: the LR rises linearly from ~0 to ``lr`` during the first
      ``warmup_epochs``. The new (randomly initialised) classification head
      produces large gradients at first; a small LR avoids wrecking the
      pretrained backbone in those first steps.
    * **cosine decay**: afterwards the LR follows half a cosine wave down to ~0
      at the end of training. Small LRs at the end let the model settle into a
      good minimum, which usually gives a clear mAP boost over a constant LR.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(warmup_epochs * steps_per_epoch))

    def lr_factor(step):
        # Multiplier applied to the base LR at iteration `step`.
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    return optimizer, scheduler


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, use_amp=True, grad_clip=None):
    """
    One pass over the training data. Returns the average of each loss component.

    In train mode torchvision's detection models return a dict of losses instead
    of predictions; we simply add them up and backpropagate.
    """
    model.train()
    totals = {name: 0.0 for name in LOSS_NAMES}
    use_amp = _amp_enabled(use_amp, device)

    for images, targets in loader:
        images, targets = _to_device(images, targets, device)

        # autocast runs most layers in float16 (faster, ~half the memory);
        # numerically sensitive ops automatically stay in float32.
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        optimizer.zero_grad(set_to_none=True)
        # GradScaler multiplies the loss before backward so small float16
        # gradients do not underflow to zero, then un-scales before the step.
        scaler.scale(loss).backward()
        if grad_clip:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()  # the schedule is defined per iteration, not per epoch

        for name in LOSS_NAMES:
            totals[name] += loss_dict[name].item()

    averages = {name: totals[name] / len(loader) for name in LOSS_NAMES}
    averages["total"] = sum(averages.values())
    return averages


@torch.no_grad()
def compute_val_losses(model, loader, device, use_amp=True):
    """
    Validation losses (for the loss curves only).

    torchvision detection models only return losses in train mode, so we switch
    to ``model.train()`` under ``torch.no_grad()``. This is safe for this model:
    its BatchNorm layers are frozen, so train mode does not update any statistics.
    """
    model.train()
    totals = {name: 0.0 for name in LOSS_NAMES}
    use_amp = _amp_enabled(use_amp, device)
    for images, targets in loader:
        images, targets = _to_device(images, targets, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss_dict = model(images, targets)
        for name in LOSS_NAMES:
            totals[name] += loss_dict[name].item()
    averages = {name: totals[name] / len(loader) for name in LOSS_NAMES}
    averages["total"] = sum(averages.values())
    return averages


@torch.no_grad()
def predict(model, loader, device, use_amp=True):
    """
    Run the model in eval mode over a loader.

    Returns ``(all_targets, all_predictions)``: two lists (one entry per image) of
    dicts on the CPU, ready for ``evaluate_detector`` or the functions in ``metrics``.
    """
    model.eval()
    all_targets, all_predictions = [], []
    use_amp = _amp_enabled(use_amp, device)
    for images, targets in loader:
        images = [img.to(device, non_blocking=True) for img in images]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            predictions = model(images)
        all_targets.extend(targets)
        # Cast back to float32 on the CPU so later metric code is not affected by AMP.
        all_predictions.extend(
            {k: v.float().cpu() if k != "labels" else v.cpu() for k, v in p.items()} for p in predictions
        )
    return all_targets, all_predictions


def fit(
    model,
    train_loader,
    val_loader,
    device,
    class_names: dict,
    target_class_ids,
    config: dict,
    checkpoint_path=None,
):
    """
    Train ``model`` and keep the epoch with the best validation mAP.

    Parameters
    ----------
    class_names : model-ID -> name mapping (stored in the checkpoint).
    target_class_ids : classes used for the selection metric (the 7 target classes).
    config : the full config dict (see ``configs/faster_rcnn.yaml``); the
        ``train`` section is used here and the whole dict is stored in the checkpoint.
    checkpoint_path : where to save the best model; ``None`` keeps it only in memory.

    Returns
    -------
    history : list of dicts, one per epoch (losses, val mAP, LR, time)
    best : dict with the best epoch number and its validation metrics

    After ``fit`` returns, ``model`` holds the weights of the **best** epoch, not the last.
    """
    cfg = config["train"]
    use_amp = _amp_enabled(cfg.get("amp", True), device)
    selection_metric = cfg.get("selection_metric", "map_50")

    optimizer, scheduler = build_optimizer_and_scheduler(
        model,
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        epochs=cfg["epochs"],
        steps_per_epoch=len(train_loader),
        warmup_epochs=cfg.get("warmup_epochs", 1),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    limit_gpu_memory(device, cfg.get("max_gpu_memory_fraction"))

    history = []
    best = {"epoch": None, selection_metric: -1.0}
    best_state = None

    for epoch in range(1, cfg["epochs"] + 1):
        start = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)  # so we can report this epoch's peak below
        train_losses = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, device, use_amp, cfg.get("grad_clip")
        )
        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"]}
        record |= {f"train_{k}": v for k, v in train_losses.items()}

        if cfg.get("val_loss", True):
            record |= {f"val_{k}": v for k, v in compute_val_losses(model, val_loader, device, use_amp).items()}

        # Validation mAP on the target classes: this is what decides the best epoch.
        targets, predictions = predict(model, val_loader, device, use_amp)
        val_map = compute_map(targets, predictions, class_names, class_ids=target_class_ids)
        record |= {f"val_{k}": v for k, v in val_map.items() if k != "per_class"}
        record["seconds"] = time.time() - start
        if device.type == "cuda":
            # "reserved" = memory PyTorch holds on the GPU, including its cache of freed blocks.
            record["gpu_peak_gb"] = torch.cuda.max_memory_reserved(device) / 2**30
        history.append(record)

        improved = record[f"val_{selection_metric}"] > best[selection_metric]
        print(
            f"Epoch {epoch:>3}/{cfg['epochs']} | train loss {record['train_total']:.4f}"
            + (f" | val loss {record['val_total']:.4f}" if "val_total" in record else "")
            + f" | val mAP50 {record['val_map_50']:.4f} | val mAP {record['val_map']:.4f}"
            + f" | {record['seconds']:.0f}s"
            + (f" | GPU peak {record['gpu_peak_gb']:.1f} GB" if "gpu_peak_gb" in record else "")
            + ("  <- best" if improved else "")
        )

        if improved:
            best = {"epoch": epoch, **{k: record[f"val_{k}"] for k in ("map", "map_50", "map_75", "mar_100")}}
            # Keep a CPU copy of the best weights so we can restore them at the end.
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if checkpoint_path is not None:
                save_checkpoint(
                    checkpoint_path, model, config, class_names, extra={"best": best, "history": history}
                )

    # Restore the best epoch so the caller evaluates the selected model.
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best epoch: {best['epoch']} (val {selection_metric} = {best[selection_metric]:.4f})")
    if checkpoint_path is not None:
        print(f"Best checkpoint saved to {Path(checkpoint_path)}")
    return history, best
