"""
Tests for the Optuna sigma search (condyle_tune.py) and the capped error measure. Training
is replaced by a fake that scores a sigma instantly, so these run in seconds.
"""

import json

import optuna
import pandas as pd
import pytest
from optuna.trial import TrialState

from toothfairyvision import condyle_tune as tune
from toothfairyvision.condyle_train import ERROR_CAP_PX, summarise_errors

CONFIGS = {
    "full": {"name": "full", "seed": 42, "model": {"sigma_px": 8.0}, "train": {}},
    "crop": {"name": "crop", "seed": 42, "model": {"sigma_px": 8.0}, "train": {}},
    "guided": {"name": "guided", "seed": 42, "model": {"sigma_px": 8.0, "hint_dir": "x"}, "train": {}},
}


@pytest.fixture
def tuning_dir(tmp_path, monkeypatch):
    """Every file of the search in tmp_path; training replaced by a fake (best sigma = 5)."""
    monkeypatch.setattr(tune, "TUNING_DIR", tmp_path)
    monkeypatch.setattr(tune, "DATABASE", tmp_path / "test.db")
    monkeypatch.setattr(tune, "BEST_FILE", tmp_path / "best_sigmas.json")
    trained = []

    def fake_train(config):
        trained.append(config)
        sigma = config["model"]["sigma_px"]
        score = 6 + (sigma - 5) ** 2 / 10 + (0.5 if config["name"].startswith("tuning/crop") else 0)
        return {"epoch": 1, "mean_capped_px": score, "median_px": score, "mean_px": score, "max_px": 9.0,
                "within_10px": 0.7}

    monkeypatch.setattr(tune, "train_and_free", fake_train)
    monkeypatch.setattr(tune, "prepare_hints", lambda configs, study, folds: {"name": "tuning/full_best"})
    monkeypatch.setattr(tune, "hint_dir_for", lambda config: tune.PROJECT_ROOT / "outputs" / "hints_test")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return trained


def test_capped_mean_counts_failures_as_the_cap():
    errors = pd.DataFrame({"error_px": [2.0, 4.0, 900.0], "error_pct_width": [0.1, 0.1, 20.0]})
    summary = summarise_errors(errors)
    assert summary["mean_capped_px"] == pytest.approx((2 + 4 + ERROR_CAP_PX) / 3)
    assert summary["mean_px"] == pytest.approx(302.0)


def test_full_stage_starts_with_the_reference_and_writes_the_best(tuning_dir):
    study = tune.tune_full(CONFIGS, n_trials=6)
    sigmas = [t.params["sigma_px"] for t in study.trials]
    assert sigmas[0] == 8.0  # the current value is always trial 0
    assert all(tune.SIGMA_RANGE[0] <= s <= tune.SIGMA_RANGE[1] for s in sigmas)
    assert len({config["name"] for config in tuning_dir}) == 6  # every trial its own checkpoint name
    best = json.loads(tune.BEST_FILE.read_text())
    assert best["sigma_full"] == pytest.approx(study.best_trial.params["sigma_px"])
    assert best["sigma_crop"] is None  # stage 2 not run yet


def test_search_continues_and_repeats_an_interrupted_trial(tuning_dir):
    tune.tune_full(CONFIGS, n_trials=2)
    study = tune.load_study(tune.FULL_STUDY)
    interrupted = study.ask({"sigma_px": optuna.distributions.FloatDistribution(3.0, 16.0, log=True)})
    sigma = interrupted.params["sigma_px"]  # a trial left RUNNING, as after a crash

    study = tune.tune_full(CONFIGS, n_trials=3)  # continue: one more completed trial needed
    states = [t.state for t in study.trials]
    assert states.count(TrialState.COMPLETE) == 3
    assert study.trials[interrupted.number].state == TrialState.FAIL
    assert study.trials[-1].params["sigma_px"] == sigma  # the same sigma was run again


def test_crop_stage_trains_crop_then_guided_from_it(tuning_dir):
    tune.tune_full(CONFIGS, n_trials=2)
    tuning_dir.clear()
    study = tune.tune_crop(CONFIGS, n_trials=2, folds=2)
    crop, guided = tuning_dir[0], tuning_dir[1]
    assert crop["model"]["sigma_px"] == guided["model"]["sigma_px"] == 8.0
    assert guided["train"]["init_from"] == "models/tuning/crop_trial0.pth"  # warm start from this trial's crop
    assert guided["model"]["hint_dir"] == "outputs/hints_test"
    assert study.trials[0].user_attrs["crop_mean_capped_px"] > study.trials[0].value  # both recorded
    best = tune.load_best_sigmas({"sigma_full": 8.0, "sigma_crop": 8.0})
    assert best["sigma_crop_source"] == best["sigma_full_source"] == "hyperparameter search"


def test_crop_stage_refuses_hints_from_another_sigma_full(tuning_dir):
    tune.tune_full(CONFIGS, n_trials=1)
    tune.tune_crop(CONFIGS, n_trials=1, folds=2)
    tune.load_study(tune.CROP_STUDY).set_user_attr("sigma_full", 3.3)  # as if stage 1 changed since
    with pytest.raises(RuntimeError, match="--reset"):
        tune.tune_crop(CONFIGS, n_trials=2, folds=2)


def test_notebook_falls_back_to_config_values(tuning_dir):
    best = tune.load_best_sigmas({"sigma_full": 8.0, "sigma_crop": 7.0})
    assert (best["sigma_full"], best["sigma_crop"]) == (8.0, 7.0)
    assert best["sigma_full_source"] == "config (not tuned yet)"


def test_crop_stage_needs_stage_one(tuning_dir):
    with pytest.raises(RuntimeError, match="stage 1"):
        tune.tune_crop(CONFIGS, n_trials=1, folds=2)
