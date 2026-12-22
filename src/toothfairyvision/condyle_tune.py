"""
Hyperparameter search for the condyle models with Optuna: the two Gaussian widths (sigma).

Usage (from the project root; one search at a time, nothing else on the GPU)::

    uv run tfv-tune-condyles                 # both stages, 8 trials each (~14 h)
    uv run tfv-tune-condyles --stage full    # only stage 1
    uv run tfv-tune-condyles --trials 10     # more trials (an interrupted search continues where it stopped)
    uv run tfv-tune-condyles --clean         # afterwards: delete the search's models and hints

The notebook (04_condyle_landmarks.ipynb) then reads the result from
``outputs/tuning/best_sigmas.json`` and trains the final models with it.

What is tuned
-------------
Only the width of the Gaussian target blob (``model.sigma_px``), in two places:

* ``sigma_full``: the full-image model (in its input pixels, 1280 x 640);
* ``sigma_crop``: the crop models, i.e. the plain crop model and the guided crop model
  (in crop pixels, 640 x 640). The guided model starts from the crop model (warm start),
  so both use the same width.

A narrow blob is a strict target ("exactly here"): precise, but the network gets very
few non-zero target pixels to learn from and is punished for being 2 px off as much
as for being 20 px off. A wide blob is a forgiving target: easier to learn, but the
peak is flatter, so the exact centre is less sharply defined. Somewhere in between is
the best width, and it need not be the same for both models (they see the X-ray at
different resolutions).

Score
-----
The validation **capped mean error** (``mean_capped_px``: every error above 50 px counts
as 50, see ``condyle_train.ERROR_CAP_PX``), of the epoch that training keeps (selected by
the same measure). Smaller is better. Errors are in original image pixels, so the
scores of both models are comparable even though their sigmas are in different units.

Caveat: the validation set (50 images, 99 points) picks the epoch, the sigma AND is used
to compare the models. All of that slightly flatters the validation numbers; the honest
final number comes from the untouched test set, once, at the end.

Two stages instead of one joint search
--------------------------------------
Every training run of the full pipeline takes long (full model ~30 min, 4 fold models
~1.6 h for the hints, crop model ~30 min, guided model ~30 min). A joint search over both
sigmas would cost ~3 h per trial. Instead (a "coordinate-wise" search):

1. **Stage 1, sigma_full**: train the full-image model with each candidate sigma; score =
   its own validation error. Its only job later is to make good hints, and a better
   full-image model makes better hints.
2. Make the hints once, with the best sigma_full (4 fold models + the best model).
3. **Stage 2, sigma_crop**: for each candidate, train the crop model and then the guided
   model starting from it (both with this sigma, the hints fixed); score = the GUIDED
   model's validation error (the model the app uses). The crop model's score is recorded
   too.

The assumption: the best sigma_full hardly depends on sigma_crop. Reasonable, because the
full model never sees the crop model.

Optuna in a nutshell
--------------------
Optuna proposes a value for each trial, we train and report the score, Optuna proposes
the next one. The first trials are the current value (8 px, as a reference) and random
values; after that the **TPE sampler** (Tree-structured Parzen Estimator) splits the
finished trials into "good" and "bad" ones and proposes values that are likely under
the good ones and unlikely under the bad ones. Unlike a grid it spends its trials where
the good values are. sigma is searched on a log scale (3 -> 4 is as big a step as 12 -> 16).

Every trial is stored in a small database (``outputs/tuning/condyle_sigmas.db``,
SQLite), so an interrupted search continues where it stopped (an unfinished trial is
repeated). All trials use the same seed, so differences between trials come from sigma,
not from a different random start (they still vary a little: GPU training is not exactly
repeatable).
"""

import argparse
import copy
import gc
import json
import shutil
from datetime import datetime
from pathlib import Path

import optuna
import pandas as pd
import torch
from optuna.trial import TrialState

from toothfairyvision.condyle_guided import hint_dir_for, make_hints, relative
from toothfairyvision.condyle_train import PROJECT_ROOT, checkpoint_path, fit
from toothfairyvision.train import load_config

TUNING_DIR = PROJECT_ROOT / "outputs" / "tuning"  # the study database, best_sigmas.json
DATABASE = TUNING_DIR / "condyle_sigmas.db"
BEST_FILE = TUNING_DIR / "best_sigmas.json"
TUNING_MODELS = "tuning"  # checkpoint names "tuning/..." -> models/tuning/, hints -> outputs/condyle_hints/tuning/

FULL_STUDY, CROP_STUDY = "sigma_full", "sigma_crop"
SIGMA_RANGE = (3.0, 16.0)  # px; searched on a log scale. The current value, 8, is in the middle.
DEFAULT_TRIALS = 8          # per stage: 1 x the current value, 2 random, 5 guided by TPE
STARTUP_TRIALS = 3          # trials before TPE takes over (the reference value counts as one)
SCORE = "mean_capped_px"    # see the module docstring

CONFIGS = {
    "crop": "configs/condyles.yaml",
    "full": "configs/condyles_full_shared.yaml",
    "guided": "configs/condyles_guided.yaml",
}


# ---------------------------------------------------------------------------
# Studies
# ---------------------------------------------------------------------------


def storage_url() -> str:
    return f"sqlite:///{DATABASE.as_posix()}"


def open_study(name: str, reference_sigma: float, seed: int) -> optuna.Study:
    """
    Create the study, or load it to continue. A new study starts with the current sigma
    (``reference_sigma``) as its first trial, so every search contains the old setting.
    Trials that were running when a previous search was interrupted are marked as failed
    and queued again.
    """
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=STARTUP_TRIALS)
    study = optuna.create_study(
        study_name=name, storage=storage_url(), direction="minimize", sampler=sampler, load_if_exists=True
    )
    if not study.trials:
        study.enqueue_trial({"sigma_px": reference_sigma})
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study.tell(trial.number, state=TrialState.FAIL)  # interrupted: it will never finish
        if trial.params:
            study.enqueue_trial(trial.params)  # ... so run the same sigma again
        print(f"Trial {trial.number} of {name} was interrupted: it will be repeated.")
    return study


def load_study(name: str) -> optuna.Study | None:
    """The stored study, or None if that search has not been started."""
    if not DATABASE.exists():
        return None
    try:
        return optuna.load_study(study_name=name, storage=storage_url())
    except KeyError:  # no study of that name in the database
        return None


def completed(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    return study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))


def run_trials(study: optuna.Study, objective, n_trials: int, callbacks=()):
    """Run trials until ``n_trials`` have COMPLETED (failed ones do not count)."""
    missing = n_trials - len(completed(study))
    if missing > 0:
        study.optimize(objective, n_trials=missing, callbacks=list(callbacks), gc_after_trial=True)
    else:
        print(f"{study.study_name}: {n_trials} trials already done.")


def train_and_free(config: dict) -> dict:
    """Train one model (``condyle_train.fit``) and free the GPU again; returns the kept epoch's scores."""
    model, history, best, train_set, valid_set, device = fit(config)
    del model, train_set, valid_set
    gc.collect()
    torch.cuda.empty_cache()
    return best


def record(trial: optuna.Trial, prefix: str, best: dict):
    """Store the kept epoch's measures with the trial (they show up in the notebook's table)."""
    for key in ("epoch", "mean_capped_px", "median_px", "mean_px", "max_px", "within_10px"):
        trial.set_user_attr(f"{prefix}{key}", best[key])


def remove_checkpoint(name: str):
    checkpoint_path(name).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Stage 1: sigma of the full-image model
# ---------------------------------------------------------------------------


def full_trial_name(number: int) -> str:
    return f"{TUNING_MODELS}/full_trial{number}"


def tune_full(configs: dict, n_trials: int) -> optuna.Study:
    """Stage 1: the full-image model alone, scored on its own validation error."""
    full = configs["full"]
    study = open_study(FULL_STUDY, full["model"]["sigma_px"], full["seed"])

    def objective(trial: optuna.Trial) -> float:
        config = copy.deepcopy(full)
        config["name"] = full_trial_name(trial.number)
        config["model"]["sigma_px"] = trial.suggest_float("sigma_px", *SIGMA_RANGE, log=True)
        print(f"\n##### {FULL_STUDY}, trial {trial.number}: sigma = {config['model']['sigma_px']:.2f} input px #####")
        best = train_and_free(config)
        record(trial, "", best)
        return best[SCORE]

    def keep_only_best(study: optuna.Study, trial: optuna.trial.FrozenTrial):
        # Only the best trial's model is needed later (it makes the hints): delete the others.
        best_number = study.best_trial.number if completed(study) else None
        for t in study.get_trials(deepcopy=False):
            if t.number != best_number and t.state != TrialState.RUNNING:
                remove_checkpoint(full_trial_name(t.number))

    run_trials(study, objective, n_trials, callbacks=[keep_only_best])
    write_best_file()
    return study


# ---------------------------------------------------------------------------
# Hints for stage 2
# ---------------------------------------------------------------------------


def best_full_config(configs: dict, study: optuna.Study) -> dict:
    """The full-image config with the best sigma, named ``tuning/full_best``."""
    config = copy.deepcopy(configs["full"])
    config["name"] = f"{TUNING_MODELS}/full_best"
    config["model"]["sigma_px"] = study.best_trial.params["sigma_px"]
    return config


def prepare_hints(configs: dict, full_study: optuna.Study, folds: int) -> dict:
    """
    Hints with the best sigma_full for stage 2: the best trial's model (copied, not retrained)
    plus ``folds`` fold models, exactly as the notebook makes them.
    """
    config = best_full_config(configs, full_study)
    source = checkpoint_path(full_trial_name(full_study.best_trial.number))
    target = checkpoint_path(config["name"])
    if source.exists():
        shutil.copyfile(source, target)  # the main model of the hint ensemble
    else:  # e.g. deleted with --clean: train it again
        train_and_free(config)
    print(f"\n##### Hints with sigma_full = {config['model']['sigma_px']:.2f} ({folds} fold models) #####")
    make_hints(config, folds=folds)
    gc.collect()
    torch.cuda.empty_cache()
    return config


# ---------------------------------------------------------------------------
# Stage 2: sigma of the crop models
# ---------------------------------------------------------------------------


def tune_crop(configs: dict, n_trials: int, folds: int) -> optuna.Study:
    """Stage 2: crop model, then the guided model warm-started from it; score = the guided model."""
    full_study = load_study(FULL_STUDY)
    if full_study is None or not completed(full_study):
        raise RuntimeError("Run stage 1 first (--stage full): stage 2 needs the best sigma_full.")
    sigma_full = full_study.best_trial.params["sigma_px"]

    study = open_study(CROP_STUDY, configs["crop"]["model"]["sigma_px"], configs["crop"]["seed"])
    used = study.user_attrs.get("sigma_full")
    if used is not None and abs(used - sigma_full) > 1e-9:
        raise RuntimeError(
            f"Stage 2 was started with hints from sigma_full = {used:.2f}, but stage 1's best is now "
            f"{sigma_full:.2f}. Its trials are not comparable with new ones: restart it with --reset {CROP_STUDY}."
        )
    study.set_user_attr("sigma_full", sigma_full)
    full_config = prepare_hints(configs, full_study, folds)
    hint_dir = relative(hint_dir_for(full_config))

    def objective(trial: optuna.Trial) -> float:
        sigma = trial.suggest_float("sigma_px", *SIGMA_RANGE, log=True)
        print(f"\n##### {CROP_STUDY}, trial {trial.number}: sigma = {sigma:.2f} crop px #####")
        crop = copy.deepcopy(configs["crop"])
        crop["name"] = f"{TUNING_MODELS}/crop_trial{trial.number}"
        crop["model"]["sigma_px"] = sigma
        record(trial, "crop_", train_and_free(crop))

        guided = copy.deepcopy(configs["guided"])
        guided["name"] = f"{TUNING_MODELS}/guided_trial{trial.number}"
        guided["model"]["sigma_px"] = sigma
        guided["model"]["hint_dir"] = hint_dir
        guided["train"]["init_from"] = relative(checkpoint_path(crop["name"]))
        best = train_and_free(guided)
        record(trial, "", best)
        # Neither model is needed after the trial (the notebook trains the final ones).
        remove_checkpoint(crop["name"])
        remove_checkpoint(guided["name"])
        return best[SCORE]

    run_trials(study, objective, n_trials)
    write_best_file()
    return study


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def study_summary(study: optuna.Study | None) -> dict | None:
    if study is None or not completed(study):
        return None
    best = study.best_trial
    return {
        "sigma_px": best.params["sigma_px"],
        "trial": best.number,
        SCORE: best.value,
        "trials_completed": len(completed(study)),
        **{key: value for key, value in best.user_attrs.items()},
    }


def write_best_file() -> Path:
    """``outputs/tuning/best_sigmas.json``: the best sigma of each finished stage (read by the notebook)."""
    full, crop = study_summary(load_study(FULL_STUDY)), study_summary(load_study(CROP_STUDY))
    result = {
        "sigma_full": full["sigma_px"] if full else None,
        "sigma_crop": crop["sigma_px"] if crop else None,
        "score": SCORE,
        "full": full,
        "crop": crop,
        "updated": datetime.now().isoformat(timespec="seconds"),
    }
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    BEST_FILE.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"Best sigmas so far: full {result['sigma_full']}, crop {result['sigma_crop']} -> {BEST_FILE}")
    return BEST_FILE


def load_best_sigmas(defaults: dict) -> dict:
    """
    For the notebook: ``{"sigma_full", "sigma_crop", "source"}`` from ``best_sigmas.json``;
    a stage that has not been run yet keeps its value from ``defaults`` (the configs).
    """
    found = json.loads(BEST_FILE.read_text(encoding="utf-8")) if BEST_FILE.exists() else {}
    result = {}
    for key in ("sigma_full", "sigma_crop"):
        tuned = found.get(key)
        result[key] = tuned if tuned is not None else defaults[key]
        result[f"{key}_source"] = "hyperparameter search" if tuned is not None else "config (not tuned yet)"
    return result


def trials_table(name: str) -> pd.DataFrame | None:
    """All trials of one study: sigma, score, state and the recorded measures; best first."""
    study = load_study(name)
    if study is None:
        return None
    rows = [
        {"trial": t.number, "state": t.state.name, "sigma_px": t.params.get("sigma_px"), SCORE: t.value,
         **t.user_attrs, "minutes": t.duration.total_seconds() / 60 if t.duration else None}
        for t in study.trials
    ]
    return pd.DataFrame(rows).sort_values(SCORE, na_position="last").reset_index(drop=True)


def plot_search(ax_full=None, ax_crop=None):
    """Score against sigma for both stages (one dot per finished trial, the best one circled)."""
    import matplotlib.pyplot as plt

    if ax_full is None or ax_crop is None:
        _, (ax_full, ax_crop) = plt.subplots(1, 2, figsize=(12, 4))
    panels = ((ax_full, FULL_STUDY, "input px (1280 x 640)"), (ax_crop, CROP_STUDY, "crop px (640 x 640)"))
    for ax, name, unit in panels:
        table = trials_table(name)
        ax.set_xscale("log")  # the search is on a log scale too
        ticks = [3, 4, 5, 6, 8, 10, 12, 16]
        ax.set_xticks(ticks, [str(t) for t in ticks])  # plain numbers instead of "8 x 10^0"
        ax.minorticks_off()
        ax.set_xlim(SIGMA_RANGE[0] * 0.95, SIGMA_RANGE[1] * 1.05)  # the whole search range
        ax.set_xlabel(f"sigma ({unit})")
        ax.set_ylabel(f"validation {SCORE} (original px)")
        if table is None or table[SCORE].isna().all():
            ax.set_title(f"{name}: not run yet")
            continue
        done = table.dropna(subset=[SCORE])
        ax.scatter(done["sigma_px"], done[SCORE], color="C0", label="guided model" if name == CROP_STUDY else None)
        if name == CROP_STUDY and "crop_mean_capped_px" in done:
            ax.scatter(done["sigma_px"], done["crop_mean_capped_px"], color="C1", marker="x", label="crop model")
            ax.legend()
        best = done.iloc[0]
        ax.scatter([best["sigma_px"]], [best[SCORE]], s=200, facecolors="none", edgecolors="red")
        for _, row in done.iterrows():
            ax.annotate(str(int(row["trial"])), (row["sigma_px"], row[SCORE]), fontsize=8,
                        xytext=(4, 4), textcoords="offset points")
        ax.set_title(f"{name}: best sigma {best['sigma_px']:.2f} ({best[SCORE]:.2f} px)")
    return ax_full, ax_crop


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def clean():
    """Delete the search's models and hints (keeps the database and best_sigmas.json)."""
    for folder in (PROJECT_ROOT / "models" / TUNING_MODELS, PROJECT_ROOT / "outputs" / "condyle_hints" / TUNING_MODELS):
        if folder.exists():
            shutil.rmtree(folder)
            print(f"Deleted {folder}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Optuna search for the condyle models' Gaussian widths (sigma).")
    parser.add_argument("--stage", choices=["full", "crop", "all"], default="all")
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS, help="completed trials per stage")
    parser.add_argument("--folds", type=int, default=4, help="fold models for the stage-2 hints")
    parser.add_argument("--reset", choices=[FULL_STUDY, CROP_STUDY], help="delete that study and start it again")
    parser.add_argument("--clean", action="store_true", help="only delete the search's models and hints")
    args = parser.parse_args(argv)

    if args.clean:
        clean()
        return
    if args.reset and load_study(args.reset) is not None:
        optuna.delete_study(study_name=args.reset, storage=storage_url())
        print(f"Deleted study {args.reset}")

    configs = {key: load_config(path) for key, path in CONFIGS.items()}
    if args.stage in ("full", "all"):
        tune_full(configs, args.trials)
    if args.stage in ("crop", "all"):
        tune_crop(configs, args.trials, args.folds)
    print(f"\nDone. Results: {BEST_FILE}; the notebook trains the final models with them.")


if __name__ == "__main__":
    main()
