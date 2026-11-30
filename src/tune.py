"""
Hyperparameter tuning for the ensemble's component models (training set only).

Two stages per model, both on the training split (the test set is never
touched here):

1. **Search.** Optuna (TPE) maximizes stratified k-fold CV PR-AUC (average
   precision, the primary metric for the ~26.5% churn minority). Each trial
   starts from the model's default parameters in ``MODEL_CONFIGS``
   (src/train.py) and overrides only the searched keys, so the solver and
   other fixed settings are identical to what is deployed.
2. **Selection.** The best trial's score is optimistic (it is the maximum
   over ``n_trials`` evaluated on the very folds used to choose it), so the
   defaults and the tuned parameters are re-scored on *fresh*
   ``RepeatedStratifiedKFold`` folds (5 x 3, a different seed from the
   search) and compared per fold. The tuned parameters are marked
   ``adopt: true`` only if the mean paired PR-AUC gain exceeds 1 SE
   (``src.model_selection.adopt_if_gain_exceeds_se``).

Results go to models/tuned_hyperparameters.json. src/train.py loads that
file and uses a model's tuned parameters only when ``adopt`` is true and
the recorded ``baseline_params`` still match the current defaults; the
decision and its rationale are copied into model_metadata.json.

Seed, CV folds and the number of trials default to ``params.yaml``
(src/params.py). Each model's search is logged to MLflow (local ``mlruns/``)
as a parent run with one nested run per Optuna trial, when mlflow is
installed (src/tracking.py).

Can be run as a script:
    python -m src.tune
    python -m src.tune --n-trials 50 --cv-folds 5
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import StratifiedKFold, cross_val_score

from config import settings
from log_config import get_logger
from src.model_bundle import make_pipeline
from src.model_selection import (
    DEFAULT_N_REPEATS,
    adopt_if_gain_exceeds_se,
    cv_fold_scores,
    repeated_cv,
    summarize_scores,
)
from src.params import flatten
from src.tracking import optuna_callback, start_run
from src.train import (
    ENSEMBLE_COMPONENTS,
    MODEL_CONFIGS,
    PARAMS,
    TUNED_PARAMS_FILENAME,
    load_data,
    split_data,
)

logger = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODELS_DIR = settings.MODELS_DIR

# PR-AUC, not ROC-AUC: matches the rationale in src/evaluate.py for the
# ~26.5% churn minority class.
SCORING = "average_precision"
SELECTION_METRIC = "pr_auc"

DEFAULT_N_TRIALS = int(PARAMS["tune"]["n_trials"])
DEFAULT_CV_FOLDS = int(PARAMS["cv"]["folds"])
SEED = int(PARAMS["seed"])

# Adopt tuned parameters only if the paired repeated-CV gain exceeds this
# many standard errors.
MIN_GAIN_SE = 1.0


# ── Search spaces ────────────────────────────────────────────────────────────
# name -> fn(trial) -> the keys to override in MODEL_CONFIGS[name] params.

def _lr_space(trial: optuna.Trial) -> dict[str, Any]:
    # l1_ratio 0 = L2 (ridge), 1 = L1 (lasso); liblinear (the deployed
    # solver, see MODEL_CONFIGS) supports both.
    return {
        "C": trial.suggest_float("C", 1e-3, 10.0, log=True),
        "l1_ratio": trial.suggest_categorical("l1_ratio", [0.0, 1.0]),
    }


def _gb_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=10),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50),
    }


def _catboost_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "iterations": trial.suggest_int("iterations", 50, 300, step=10),
        "depth": trial.suggest_int("depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
    }


SEARCH_SPACES: dict[str, Callable[[optuna.Trial], dict[str, Any]]] = {
    "Logistic Regression": _lr_space,
    "Gradient Boosting": _gb_space,
    "CatBoost": _catboost_space,
}


# ── Core functions ───────────────────────────────────────────────────────────

def _search_params(name: str, overrides: dict[str, Any]) -> dict[str, Any]:
    """Deployed defaults for ``name`` with the searched keys overridden.

    ``n_jobs`` is dropped: CV runs sequentially because CatBoost's
    ``__sklearn_tags__`` monkeypatch (src/train.py) doesn't survive joblib's
    subprocess workers.
    """
    _, base = MODEL_CONFIGS[name]
    params = {k: v for k, v in base.items() if k != "n_jobs"}
    params.update(overrides)
    return params


def _pipeline_factory(name: str, params: dict[str, Any]) -> Callable[[], Any]:
    """Fresh served-style pipeline (scaler only for linear models) per fold."""
    cls, _ = MODEL_CONFIGS[name]
    return lambda: make_pipeline(name, cls, params)


def select_tuned_params(
    name: str,
    X_train,
    y_train,
    tuned_overrides: dict[str, Any],
    cv_folds: int = settings.CV_FOLDS,
    n_repeats: int = DEFAULT_N_REPEATS,
    random_state: int = settings.RANDOM_STATE + 1,
    min_se: float = MIN_GAIN_SE,
) -> dict[str, Any]:
    """Re-score defaults vs. tuned params on fresh repeated CV; decide adoption.

    ``random_state`` must differ from the search seed so the comparison is
    not made on the folds the search optimized. Returns the
    ``adopt_if_gain_exceeds_se`` dict (on PR-AUC) plus mean +/- SD of every
    fold metric for both candidates and a human-readable ``rationale``.
    """
    cv = repeated_cv(n_splits=cv_folds, n_repeats=n_repeats, random_state=random_state)
    base_scores = cv_fold_scores(_pipeline_factory(name, _search_params(name, {})), X_train, y_train, cv)
    tuned_scores = cv_fold_scores(
        _pipeline_factory(name, _search_params(name, tuned_overrides)), X_train, y_train, cv,
    )
    decision = adopt_if_gain_exceeds_se(
        base_scores[SELECTION_METRIC], tuned_scores[SELECTION_METRIC], min_se=min_se,
    )
    b, c = decision["baseline"], decision["candidate"]
    verdict = "adopted" if decision["adopt"] else "kept defaults"
    decision.update({
        "metric": SELECTION_METRIC,
        "cv": f"RepeatedStratifiedKFold({cv_folds} folds x {n_repeats} repeats, "
              f"random_state={random_state}) on the training set",
        "baseline_all_metrics": {m: _mean_sd(v) for m, v in base_scores.items()},
        "candidate_all_metrics": {m: _mean_sd(v) for m, v in tuned_scores.items()},
        "rationale": (
            f"{verdict}: PR-AUC defaults {b['mean']:.4f} +/- {b['sd']:.4f} vs tuned "
            f"{c['mean']:.4f} +/- {c['sd']:.4f} (mean +/- SD over {b['n_folds']} folds); "
            f"paired gain {decision['gain_mean']:+.4f} (SE {decision['gain_se']:.4f}), "
            f"rule: adopt only if gain > {min_se:g} SE"
        ),
    })
    return decision


def _mean_sd(values: list[float]) -> dict[str, float]:
    s = summarize_scores(values)
    return {"mean": s["mean"], "sd": s["sd"]}


def tune_model(
    name: str,
    X_train,
    y_train,
    n_trials: int = DEFAULT_N_TRIALS,
    cv_folds: int = settings.CV_FOLDS,
    random_state: int = settings.RANDOM_STATE,
    n_repeats: int = DEFAULT_N_REPEATS,
    mlflow_trials: bool = False,
) -> dict[str, Any]:
    """Search, then decide on fresh repeated CV whether to adopt the result.

    Returns
    -------
    dict with keys: model, n_trials, cv_folds, search_cv_pr_auc (optimistic,
    best-of-n on the search folds), baseline_params, tuned_overrides,
    best_params (baseline_params + tuned_overrides), selection, adopt,
    elapsed_seconds

    ``mlflow_trials=True`` logs every trial as a nested MLflow run; it must
    then be called inside an active run (see ``tune_all``).
    """
    space_fn = SEARCH_SPACES[name]
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    def objective(trial: optuna.Trial) -> float:
        params = _search_params(name, space_fn(trial))
        scores = cross_val_score(
            _pipeline_factory(name, params)(), X_train, y_train, cv=cv, scoring=SCORING,
        )
        return float(scores.mean())

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=random_state))

    start = time.time()
    callback = optuna_callback(name) if mlflow_trials else None
    study.optimize(objective, n_trials=n_trials, callbacks=[callback] if callback else None)
    overrides = dict(study.best_params)
    selection = select_tuned_params(
        name, X_train, y_train, overrides,
        cv_folds=cv_folds, n_repeats=n_repeats, random_state=random_state + 1,
    )
    elapsed = time.time() - start

    return {
        "model": name,
        "n_trials": n_trials,
        "cv_folds": cv_folds,
        "search_cv": f"StratifiedKFold({cv_folds}, random_state={random_state})",
        "search_cv_pr_auc": float(study.best_value),
        "baseline_params": dict(MODEL_CONFIGS[name][1]),
        "tuned_overrides": overrides,
        "best_params": {**MODEL_CONFIGS[name][1], **overrides},
        "selection": selection,
        "adopt": selection["adopt"],
        "elapsed_seconds": round(elapsed, 1),
    }


def tune_all(
    X_train,
    y_train,
    n_trials: int = DEFAULT_N_TRIALS,
    cv_folds: int = settings.CV_FOLDS,
    names: list[str] = ENSEMBLE_COMPONENTS,
    n_repeats: int = DEFAULT_N_REPEATS,
    random_state: int = settings.RANDOM_STATE,
    tracking_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Tune every model in ``names`` and return {model_name: result_dict}."""
    results = {}
    for name in names:
        logger.info("Tuning %s (%d trials, %d-fold CV)...", name, n_trials, cv_folds)
        with start_run(f"tune {name}", tracking_dir=tracking_dir) as run:
            run.set_tags({"stage": "tune", "model": name})
            run.log_params({"n_trials": n_trials, "cv_folds": cv_folds,
                            "n_repeats": n_repeats, "random_state": random_state})
            result = tune_model(
                name, X_train, y_train, n_trials=n_trials, cv_folds=cv_folds,
                random_state=random_state, n_repeats=n_repeats, mlflow_trials=run.active,
            )
            run.log_params(flatten(result["best_params"], prefix="best."))
            run.log_metrics({
                "search_cv_pr_auc": result["search_cv_pr_auc"],
                "gain_mean": result["selection"]["gain_mean"],
                "gain_se": result["selection"]["gain_se"],
                "adopt": float(result["adopt"]),
            })
        results[name] = result
        logger.info("%s: %s (%.1fs)", name, result["selection"]["rationale"], result["elapsed_seconds"])
    return results


# ── Persistence ──────────────────────────────────────────────────────────────

def save_results(results: dict[str, dict[str, Any]], output_dir: Path = MODELS_DIR) -> Path:
    """Write tuning results to models/tuned_hyperparameters.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / TUNED_PARAMS_FILENAME
    with open(path, "w") as f:
        json.dump(results, f, indent=4)
    logger.info("Saved %s", path)
    return path


# ── Main entry point ─────────────────────────────────────────────────────────

def run_tuning_pipeline(
    n_trials: int = DEFAULT_N_TRIALS, cv_folds: int = DEFAULT_CV_FOLDS,
) -> dict[str, dict[str, Any]]:
    """Tune every ensemble component on the training split and save the report.

    Re-run ``python -m src.train`` afterwards: it reads the adoption
    decisions from models/tuned_hyperparameters.json.
    """
    logger.info("=" * 70)
    logger.info("TELCO CHURN - HYPERPARAMETER TUNING")
    logger.info("=" * 70)

    X, y = load_data()
    X_train, X_test, y_train, _y_test = split_data(
        X, y, test_size=float(PARAMS["split"]["test_size"]), random_state=SEED,
    )
    logger.info("Train: %d | Test: %d (test is not used)", len(X_train), len(X_test))

    results = tune_all(
        X_train, y_train, n_trials=n_trials, cv_folds=cv_folds,
        n_repeats=int(PARAMS["cv"]["n_repeats"]), random_state=SEED,
    )
    save_results(results)

    logger.info("=" * 70)
    logger.info("TUNING COMPLETE")
    logger.info("=" * 70)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyperparameter tuning for ensemble components")
    parser.add_argument("--n-trials", type=int, default=DEFAULT_N_TRIALS, help="Optuna trials per model")
    parser.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS, help="CV folds for scoring")
    parser.add_argument("--no-mlflow", action="store_true", help="skip MLflow tracking")
    args = parser.parse_args()
    if args.no_mlflow:
        os.environ["MLFLOW_DISABLED"] = "1"

    run_tuning_pipeline(n_trials=args.n_trials, cv_folds=args.cv_folds)
