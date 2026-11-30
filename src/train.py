"""
Training pipeline for Telco Churn models.

Loads the processed data, splits it, trains 6 models + an ensemble and
saves the served ensemble as one versioned bundle
(``models/model_bundle.joblib``, see src/model_bundle.py) plus the
human-readable ``models/model_metadata.json`` sidecar.

Every model is a ``Pipeline``: Logistic Regression standardizes its inputs
inside the pipeline, the tree models take the features unscaled. Pipelines
are refit per CV fold, so no scaler ever sees a validation fold.

Training parameters (seed, split, costs, CV, model defaults) come from
``params.yaml`` (src/params.py); ``dvc repro`` runs this as the ``train``
stage of dvc.yaml. Each run is logged to MLflow (local ``mlruns/``, see
src/tracking.py) when mlflow is installed.

Can be run as a script:
    python -m src.train
    python -m src.train --params params.yaml --no-mlflow
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils import ClassifierTags, Tags, TargetTags

from app.explainer import BACKGROUND_SIZE, sample_background
from src.calibration import assess_calibration
from src.evaluate import (
    compute_overfitting_gap,
    evaluate_at_threshold,
    evaluate_model,
    find_optimal_threshold,
    gains_table,
    l1_feature_selection_report,
    month_to_month_short_tenure_rule,
    naive_baselines,
    reliability_report,
)
from src.model_bundle import (
    BUNDLE_FILENAME,
    METADATA_FILENAME,
    build_bundle,
    file_sha256,
    git_sha,
    make_pipeline,
    save_bundle,
)
from src.model_selection import (
    DEFAULT_N_REPEATS,
    adopt_if_gain_exceeds_se,
    cv_fold_scores,
    repeated_cv,
    summarize_fold_scores,
)
from src.params import flatten, load_params
from src.params import model_configs as merge_model_configs
from src.risk_bands import compute_risk_bands
from src.tracking import start_run

# catboost 1.2.8 predates scikit-learn's __sklearn_tags__ API (sklearn >= 1.6),
# so is_classifier(CatBoostClassifier()) fails with AttributeError. sklearn's
# scorers and cross-validation helpers (src/tune.py, src/model_selection.py)
# call it, so CatBoost gets minimal classifier tags here.
if not hasattr(CatBoostClassifier, "__sklearn_tags__"):
    CatBoostClassifier.__sklearn_tags__ = lambda self: Tags(
        estimator_type="classifier",
        target_tags=TargetTags(required=True),
        transformer_tags=None,
        regressor_tags=None,
        classifier_tags=ClassifierTags(),
    )
from config import settings
from log_config import get_logger

logger = get_logger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = settings.DATA_PATH
MODELS_DIR = settings.MODELS_DIR

# ── Default hyper-parameters ─────────────────────────────────────────────────
# BASE_MODEL_CONFIGS are the code-level fallbacks; params.yaml (``models``
# section, and ``seed`` as random_state) is merged over them to give
# MODEL_CONFIGS, the *defaults* used by training and tuning. Tuned values live in models/tuned_hyperparameters.json
# (written by src/tune.py) and replace a model's defaults only when the tuning
# run marked them ``adopt`` (paired repeated-CV gain > 1 SE); see
# load_tuned_configs().
BASE_MODEL_CONFIGS: dict[str, tuple] = {
    "Logistic Regression": (
        LogisticRegression,
        # liblinear in training *and* tuning, so tuned C / l1_ratio transfer
        # unchanged. l1_ratio=0.0 is L2 (ridge): shrinks coefficients without
        # zeroing them out (``penalty`` is deprecated since sklearn 1.8).
        # C is the inverse regularization strength. See
        # l1_feature_selection_report() in src/evaluate.py for an L1 diagnostic.
        {"solver": "liblinear", "C": 1.0, "l1_ratio": 0.0, "max_iter": 1000, "random_state": 42},
    ),
    "Random Forest": (
        RandomForestClassifier,
        {"n_estimators": 100, "max_depth": 15, "random_state": 42, "n_jobs": -1},
    ),
    "Gradient Boosting": (
        GradientBoostingClassifier,
        {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1,
         "random_state": 42, "n_iter_no_change": 10},
    ),
    "XGBoost": (
        xgb.XGBClassifier,
        {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1,
         "random_state": 42, "eval_metric": "logloss", "verbosity": 0},
    ),
    "LightGBM": (
        lgb.LGBMClassifier,
        {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1,
         "random_state": 42, "verbose": -1, "num_leaves": 31},
    ),
    "CatBoost": (
        CatBoostClassifier,
        {"iterations": 100, "depth": 5, "learning_rate": 0.1,
         "random_state": 42, "verbose": False, "allow_writing_files": False},
    ),
}

PARAMS: dict[str, Any] = load_params()
MODEL_CONFIGS: dict[str, tuple] = merge_model_configs(BASE_MODEL_CONFIGS, PARAMS)

# Components of the served soft-voting ensemble (saved in the model bundle
# that app/churn_service.py loads). The training pipeline reports, on
# train-only repeated CV, how they and the ensemble compare with every other
# model.
ENSEMBLE_COMPONENTS = ["Logistic Regression", "Gradient Boosting", "CatBoost"]

# Short serving key of each ensemble component (bundle["components"] keys).
COMPONENT_KEYS = {
    "Logistic Regression": "lr",
    "Gradient Boosting": "gb",
    "CatBoost": "cat",
}

TUNED_PARAMS_FILENAME = "tuned_hyperparameters.json"


# ── Core functions ───────────────────────────────────────────────────────────

def load_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load the processed CSV and split into features (X) and target (y)."""
    df = pd.read_csv(path)
    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = settings.TEST_SIZE,
    random_state: int = settings.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split of the *unscaled* features.

    Scaling happens inside each model's ``Pipeline`` (``build_model``), so it
    is fitted on whatever rows that pipeline is trained on.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def build_model(name: str, model_configs: dict[str, tuple] | None = None) -> Pipeline:
    """Unfitted ``Pipeline`` for ``name`` (a scaler step only for linear models)."""
    cls, params = (model_configs if model_configs is not None else MODEL_CONFIGS)[name]
    return make_pipeline(name, cls, params)


def model_factory(name: str, model_configs: dict[str, tuple] | None = None):
    """Zero-arg factory for ``build_model(name)`` (a fresh pipeline per CV fold)."""
    configs = model_configs if model_configs is not None else MODEL_CONFIGS
    return lambda: build_model(name, configs)


def train_single_model(
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_configs: dict[str, tuple] | None = None,
) -> tuple:
    """Build and fit the pipeline for ``name`` from ``model_configs`` (default MODEL_CONFIGS).

    Returns
    -------
    (fitted_pipeline, training_time_seconds)
    """
    model = build_model(name, model_configs)
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    return model, elapsed


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_configs: dict[str, tuple] | None = None,
) -> dict[str, tuple]:
    """Train every model in ``model_configs`` (default MODEL_CONFIGS).

    Returns
    -------
    dict  {model_name: (fitted_model, train_time)}
    """
    configs = model_configs if model_configs is not None else MODEL_CONFIGS
    trained = {}
    for name in configs:
        logger.info("Training %s...", name)
        model, elapsed = train_single_model(name, X_train, y_train, configs)
        logger.info("Trained %s in %.2fs", name, elapsed)
        trained[name] = (model, elapsed)
    return trained


def load_tuned_configs(
    path: Path | None = None,
    base_configs: dict[str, tuple] | None = None,
) -> tuple[dict[str, tuple], dict[str, Any]]:
    """Merge adopted tuned parameters from src/tune.py into the default configs.

    A model's tuned ``best_params`` are used only if the tuning run marked
    them ``adopt`` (paired repeated-CV PR-AUC gain > 1 SE, see src/tune.py)
    *and* the ``baseline_params`` it compared against equal the model's
    current defaults (otherwise the decision is stale). Every other model
    keeps its defaults.

    Returns
    -------
    (configs, report) where ``report["models"][name]`` holds ``adopted`` and
    the ``rationale`` (recorded in model_metadata.json).
    """
    base = base_configs if base_configs is not None else MODEL_CONFIGS
    path = Path(path) if path is not None else MODELS_DIR / TUNED_PARAMS_FILENAME
    configs = dict(base)
    report: dict[str, Any] = {"source": path.name, "rule": "adopt tuned params only if paired "
                              "repeated-CV PR-AUC gain > 1 SE", "models": {}}
    if not path.exists():
        report["note"] = "no tuning results found: all models use their defaults"
        return configs, report

    with open(path) as f:
        tuned = json.load(f)

    for name, result in tuned.items():
        if name not in base:
            continue
        cls, defaults = base[name]
        selection = result.get("selection") or {}
        entry: dict[str, Any] = {
            "adopted": False,
            "tuned_overrides": result.get("tuned_overrides"),
            "selection_cv": selection.get("cv"),
            "gain_mean": selection.get("gain_mean"),
            "gain_se": selection.get("gain_se"),
        }
        if "selection" not in result or "adopt" not in result:
            entry["rationale"] = (
                "kept defaults: tuning result predates repeated-CV selection; "
                "re-run python -m src.tune"
            )
        elif result.get("baseline_params") != defaults:
            entry["rationale"] = (
                "kept defaults: tuning compared against different default parameters "
                "(stale result); re-run python -m src.tune"
            )
        elif result["adopt"]:
            configs[name] = (cls, {**defaults, **result["best_params"]})
            entry["adopted"] = True
            entry["rationale"] = selection.get("rationale", "adopted")
        else:
            entry["rationale"] = selection.get("rationale", "kept defaults")
        report["models"][name] = entry
        logger.info("Tuned params for %s: %s", name, entry["rationale"])
    return configs, report


def ensemble_predict_proba(
    models: dict,
    X: pd.DataFrame,
    component_names: list[str] = ENSEMBLE_COMPONENTS,
) -> np.ndarray:
    """Soft-voting: average P(Churn=1) from selected component models."""
    probas = np.array([
        models[name][0].predict_proba(X)[:, 1] for name in component_names
    ])
    return probas.mean(axis=0)


def oof_ensemble_proba(
    X: pd.DataFrame,
    y: pd.Series,
    component_names: list[str] = ENSEMBLE_COMPONENTS,
    n_splits: int = settings.CV_FOLDS,
    random_state: int = settings.RANDOM_STATE,
    model_configs: dict[str, tuple] | None = None,
) -> np.ndarray:
    """Out-of-fold soft-voting probabilities on the training set.

    Each component pipeline (scaler included) is refit from its config on
    k-1 folds and predicts the held-out fold (``cross_val_predict``); the per-component OOF
    probabilities are then averaged exactly like ``ensemble_predict_proba``.
    All components share one ``StratifiedKFold`` so every row is scored by
    models that never saw it. These predictions are the right place to tune
    the decision threshold: the test set stays untouched for reporting.
    """
    configs = model_configs if model_configs is not None else MODEL_CONFIGS
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    probas = []
    for name in component_names:
        oof = cross_val_predict(build_model(name, configs), X, y, cv=cv, method="predict_proba")
        probas.append(oof[:, 1])
    return np.mean(probas, axis=0)


def select_decision_threshold(
    y_train: pd.Series | np.ndarray,
    oof_proba: np.ndarray,
    cost_fn: float = settings.COST_FALSE_NEGATIVE,
    cost_fp: float = settings.COST_FALSE_POSITIVE,
) -> dict[str, float]:
    """Pick the cost-minimizing threshold on out-of-fold *training* predictions.

    Returns ``find_optimal_threshold``'s dict (threshold, total_cost,
    precision, recall, f1 — all measured on the OOF predictions) plus
    ``cost_per_customer`` so it can be compared with the test estimate.
    """
    result = find_optimal_threshold(y_train, oof_proba, cost_fn=cost_fn, cost_fp=cost_fp)
    result["cost_per_customer"] = result["total_cost"] / len(oof_proba)
    return result


def cross_validate_ensemble(
    X: pd.DataFrame,
    y: pd.Series,
    component_names: list[str] = ENSEMBLE_COMPONENTS,
    model_configs: dict[str, tuple] | None = None,
    cv: Any | None = None,
) -> dict[str, list[float]]:
    """Per-fold ROC-AUC / PR-AUC / Brier of the soft-voting ensemble.

    Components are refit from their configs on every training fold of
    ``cv`` (default: repeated stratified 5 x 3 on ``settings.RANDOM_STATE``).
    """
    configs = model_configs if model_configs is not None else MODEL_CONFIGS
    if cv is None:
        cv = repeated_cv(
            n_splits=settings.CV_FOLDS, n_repeats=DEFAULT_N_REPEATS,
            random_state=settings.RANDOM_STATE,
        )
    factories = [model_factory(name, configs) for name in component_names]
    return cv_fold_scores(factories, X, y, cv)


def compare_models_cv(
    X: pd.DataFrame,
    y: pd.Series,
    model_configs: dict[str, tuple] | None = None,
    component_names: list[str] = ENSEMBLE_COMPONENTS,
    n_splits: int = settings.CV_FOLDS,
    n_repeats: int = DEFAULT_N_REPEATS,
    random_state: int = settings.RANDOM_STATE,
) -> tuple[dict[str, Any], dict[str, dict[str, list[float]]]]:
    """Train-only model comparison on shared repeated stratified folds.

    Every model in ``model_configs`` and the soft-voting ensemble of
    ``component_names`` are scored on the *same* RepeatedStratifiedKFold
    folds and summarized as mean +/- SD per metric. The ensemble is compared
    with the best single model by paired per-fold PR-AUC difference:
    ``ensemble_beats_best_single`` is True only if its gain exceeds 1 SE.
    The test set is never used.

    Returns
    -------
    (report, fold_scores) - ``fold_scores[name][metric]`` is the per-fold list.
    """
    configs = model_configs if model_configs is not None else MODEL_CONFIGS
    cv = repeated_cv(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    fold_scores: dict[str, dict[str, list[float]]] = {}
    for name in configs:
        logger.info("Repeated CV: %s...", name)
        fold_scores[name] = cv_fold_scores(model_factory(name, configs), X, y, cv)
    logger.info("Repeated CV: ensemble (%s)...", ", ".join(component_names))
    fold_scores["Ensemble"] = cross_validate_ensemble(X, y, component_names, configs, cv)

    summary = {name: summarize_fold_scores(scores) for name, scores in fold_scores.items()}
    best_single = max(configs, key=lambda n: summary[n]["pr_auc"]["mean"])
    ens_vs_best = adopt_if_gain_exceeds_se(
        fold_scores[best_single]["pr_auc"], fold_scores["Ensemble"]["pr_auc"],
    )
    report = {
        "cv": f"RepeatedStratifiedKFold({n_splits} folds x {n_repeats} repeats, "
              f"random_state={random_state}) on the training set",
        "primary_metric": "pr_auc",
        "models": summary,
        "ranking_by_pr_auc": sorted(summary, key=lambda n: summary[n]["pr_auc"]["mean"], reverse=True),
        "best_single_model": best_single,
        "ensemble_components": list(component_names),
        "ensemble_vs_best_single": {
            "metric": "pr_auc",
            "gain_mean": ens_vs_best["gain_mean"],
            "gain_se": ens_vs_best["gain_se"],
            "ensemble_beats_best_single_by_1se": ens_vs_best["adopt"],
        },
    }
    return report, fold_scores


# ── Persistence ──────────────────────────────────────────────────────────────

def save_artifacts(
    models: dict,
    ensemble_metrics: dict,
    cv_summary: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    calibration_report: dict | None = None,
    threshold_analysis: dict | None = None,
    regularization: dict | None = None,
    l1_feature_selection: dict | None = None,
    per_model_gaps: dict | None = None,
    output_dir: Path = MODELS_DIR,
    decision_threshold: float | None = None,
    risk_bands: dict | None = None,
    model_selection: dict | None = None,
    hyperparameters: dict | None = None,
    test_evaluation: dict | None = None,
    data_sha256: str | None = None,
    training_date: datetime | None = None,
    random_state: int = settings.RANDOM_STATE,
    data_path: Path = DATA_PATH,
) -> dict[str, Any]:
    """Save the versioned model bundle and its ``model_metadata.json`` sidecar.

    ``models`` maps every trained model name to ``(fitted_pipeline,
    train_time)``; the ``ENSEMBLE_COMPONENTS`` go into
    ``models/model_bundle.joblib`` together with the feature names, a fixed
    sample of unscaled training rows for SHAP, the decision threshold (chosen
    on out-of-fold training predictions), the OOF risk-band cutoffs, the
    calibration report (when ``applied`` is True serving maps the averaged
    probability through ``calibration["params"]``) and lineage:
    ``model_version``, training date, git SHA, the processed data's SHA-256
    and library versions. ``cv_summary`` is the ensemble's repeated-CV
    summary (``summarize_fold_scores``) on the training set.

    Returns the bundle dict.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    training_date = training_date or datetime.now()
    if data_sha256 is None:
        data_sha256 = file_sha256(data_path)

    weights = [round(1 / len(ENSEMBLE_COMPONENTS), 6)] * len(ENSEMBLE_COMPONENTS)
    background = sample_background(X_train, n=BACKGROUND_SIZE, random_state=random_state)

    metadata = {
        "model_name": "Telco Customer Churn - Ensemble Predictor",
        "model_type": "Soft Voting Ensemble",
        "ensemble_components": ENSEMBLE_COMPONENTS,
        "weights": weights,
        "voting_method": "soft (probability averaging)",
        "calibration": calibration_report or {},
        **ensemble_metrics,
        "cv_roc_auc_mean": cv_summary["roc_auc"]["mean"],
        "cv_roc_auc_std": cv_summary["roc_auc"]["sd"],
        "cv_pr_auc_mean": cv_summary["pr_auc"]["mean"],
        "cv_pr_auc_std": cv_summary["pr_auc"]["sd"],
        "cv_ensemble": cv_summary,
        "decision_threshold": decision_threshold,
        "risk_bands": risk_bands or {},
        "threshold_analysis": threshold_analysis or {},
        "test_evaluation": test_evaluation or {},
        "model_selection": model_selection or {},
        "hyperparameters": hyperparameters or {},
        "regularization": regularization or {},
        "l1_feature_selection": l1_feature_selection or {},
        "per_model_train_test_gap": per_model_gaps or {},
        "train_set_size": len(X_train),
        "test_set_size": len(X_test),
        "n_features": X_train.shape[1],
        "feature_scaling": (
            "StandardScaler inside the Logistic Regression pipeline (fitted on the rows "
            "that pipeline is trained on); tree models use unscaled features"
        ),
        "component_pipelines": {
            name: [step for step, _ in models[name][0].steps] for name in ENSEMBLE_COMPONENTS
        },
        "shap_background": {
            "stored_in": BUNDLE_FILENAME,
            "rows": len(background),
            "source": "random sample of unscaled training rows",
            "random_state": random_state,
        },
        "target_variable": "Churn",
        "notes": (
            "Components and hyperparameters are compared on train-only repeated CV "
            "(model_selection, hyperparameters); the test set is scored once (test_evaluation)."
        ),
    }

    bundle = build_bundle(
        components={COMPONENT_KEYS[name]: models[name][0] for name in ENSEMBLE_COMPONENTS},
        component_names={COMPONENT_KEYS[name]: name for name in ENSEMBLE_COMPONENTS},
        weights={
            COMPONENT_KEYS[name]: w for name, w in zip(ENSEMBLE_COMPONENTS, weights, strict=True)
        },
        feature_names=list(X_train.columns),
        background=background,
        metadata=metadata,
        data_sha256=data_sha256,
        training_date=training_date,
        git_commit=git_sha(BASE_DIR),
    )
    save_bundle(bundle, output_dir / BUNDLE_FILENAME)

    # Human-readable sidecar: the same metadata (lineage included).
    with open(output_dir / METADATA_FILENAME, "w") as f:
        json.dump(bundle["metadata"], f, indent=4)
    logger.info("Saved %s (model_version=%s)", METADATA_FILENAME, bundle["model_version"])
    return bundle


# ── Main entry point ─────────────────────────────────────────────────────────

def _log_cv_table(report: dict[str, Any]) -> None:
    rows = [
        {
            "Model": name,
            **{
                metric.upper(): f"{s['mean']:.4f} ± {s['sd']:.4f}"
                for metric, s in summary.items()
            },
        }
        for name, summary in ((n, report["models"][n]) for n in report["ranking_by_pr_auc"])
    ]
    logger.info("Train-only %s (mean ± SD):\n%s", report["cv"], pd.DataFrame(rows).to_string(index=False))


def run_training_pipeline(
    tuned_params_path: Path | None = None,
    params: dict[str, Any] | Path | str | None = None,
    data_path: Path | None = None,
    output_dir: Path | None = None,
    tracking_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the full training pipeline end-to-end and return the saved bundle.

    Everything that *chooses* something (hyperparameters, threshold,
    calibration, risk bands) uses the training split only: repeated CV or
    out-of-fold predictions. The test split is scored once, at the end.

    ``params`` is a params dict or a path to a params.yaml (default: the
    project's params.yaml). The run is wrapped in an MLflow run (params,
    metrics, decision threshold, bundle + metadata as artifacts) when mlflow
    is available.
    """
    if not isinstance(params, dict):
        params = load_params(params)
    data_path = Path(data_path) if data_path is not None else Path(DATA_PATH)
    output_dir = Path(output_dir) if output_dir is not None else Path(MODELS_DIR)

    with start_run("train", tracking_dir=tracking_dir) as run:
        run.log_params(flatten({k: v for k, v in params.items() if k != "models"}))
        run.set_tags({"stage": "train", "data_path": data_path.name})
        bundle = _execute_pipeline(params, tuned_params_path, data_path, output_dir)

        meta = bundle["metadata"]
        run.log_params({
            f"final.{name}.{key}": value
            for name, final in meta["hyperparameters"].get("final_params", {}).items()
            for key, value in final.items()
        })
        run.set_tags({
            "model_version": bundle["model_version"],
            "git_commit": meta.get("git_commit"),
            "data_sha256": meta.get("data_sha256"),
            "calibration_applied": (meta.get("calibration") or {}).get("applied"),
        })
        oof = meta["threshold_analysis"].get("oof_train", {})
        run.log_metrics({
            **{k: meta[k] for k in (
                "test_roc_auc", "test_pr_auc", "test_brier", "test_accuracy",
                "test_precision", "test_recall", "test_f1", "train_roc_auc",
                "train_pr_auc", "roc_auc_gap", "pr_auc_gap", "cv_roc_auc_mean",
                "cv_roc_auc_std", "cv_pr_auc_mean", "cv_pr_auc_std",
            ) if k in meta},
            "decision_threshold": meta["decision_threshold"],
            "oof_cost_per_customer": oof.get("cost_per_customer"),
            "oof_precision": oof.get("precision"),
            "oof_recall": oof.get("recall"),
        })
        run.log_artifact(output_dir / BUNDLE_FILENAME, artifact_path="model")
        run.log_artifact(output_dir / METADATA_FILENAME, artifact_path="model")
    return bundle


def _execute_pipeline(
    params: dict[str, Any],
    tuned_params_path: Path | None,
    data_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    seed = int(params["seed"])
    test_size = float(params["split"]["test_size"])
    cv_folds = int(params["cv"]["folds"])
    n_repeats = int(params["cv"]["n_repeats"])
    cost_fn = float(params["cost"]["false_negative"])
    cost_fp = float(params["cost"]["false_positive"])

    logger.info("=" * 70)
    logger.info("TELCO CHURN – TRAINING PIPELINE")
    logger.info("=" * 70)

    # 1. Load data
    logger.info("Loading data from %s...", data_path)
    X, y = load_data(data_path)
    logger.info("%d records, %d features", X.shape[0], X.shape[1])

    data_sha256 = file_sha256(data_path) if data_path.exists() else None

    # 2. Split (scaling happens inside each model pipeline)
    logger.info("Splitting (test_size=%.2f, seed=%d)...", test_size, seed)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size, random_state=seed)
    logger.info("Train: %d | Test: %d", len(X_train), len(X_test))

    # 3. Hyperparameters: params.yaml defaults, unless src/tune.py adopted tuned values
    base_configs = merge_model_configs(BASE_MODEL_CONFIGS, params)
    configs, hyperparameters = load_tuned_configs(tuned_params_path, base_configs=base_configs)
    hyperparameters["final_params"] = {
        name: configs[name][1] for name in ENSEMBLE_COMPONENTS
    }

    # 4. Train-only model comparison (repeated stratified CV, mean ± SD)
    logger.info("Comparing models on train-only repeated CV...")
    model_selection, _ = compare_models_cv(
        X_train, y_train, configs, n_splits=cv_folds, n_repeats=n_repeats, random_state=seed,
    )
    _log_cv_table(model_selection)
    evs = model_selection["ensemble_vs_best_single"]
    logger.info(
        "Ensemble vs best single (%s): PR-AUC gain %+.4f (SE %.4f) — %s",
        model_selection["best_single_model"], evs["gain_mean"], evs["gain_se"],
        "beats it by > 1 SE" if evs["ensemble_beats_best_single_by_1se"] else "within 1 SE",
    )
    cv_summary = model_selection["models"]["Ensemble"]

    # 5. Fit every model on the full training split
    logger.info("Training models...")
    trained = train_all_models(X_train, y_train, configs)

    # Per-model test metrics and train-test gaps are reported for reference
    # only; nothing is selected on them.
    results = []
    gap_reports = {}
    for name, (model, train_time) in trained.items():
        metrics = evaluate_model(model, X_test, y_test)
        gap = compute_overfitting_gap(model, X_train, y_train, X_test, y_test)
        gap_reports[name] = gap
        results.append({
            "Model": name,
            **metrics,
            "Training Time": train_time,
            "ROC-AUC Gap": gap["roc_auc_gap"],
            "PR-AUC Gap": gap["pr_auc_gap"],
        })
    logger.info(
        "Per-model test metrics (reporting only, ordered by train CV PR-AUC):\n%s",
        pd.DataFrame(results).set_index("Model")
        .loc[[n for n in model_selection["ranking_by_pr_auc"] if n in trained]]
        .to_string(),
    )

    # 6. Out-of-fold ensemble predictions on train: calibration check,
    # decision threshold and risk bands all come from these.
    logger.info("Building out-of-fold ensemble predictions (%d-fold)...", cv_folds)
    oof_raw = oof_ensemble_proba(
        X_train, y_train, n_splits=cv_folds, random_state=seed, model_configs=configs,
    )

    # 6a. Calibration: one post-averaging calibrator, only if OOF ECE needs it
    calibration_report, calibrator = assess_calibration(y_train, oof_raw, random_state=seed)
    logger.info("Calibration: %s", calibration_report["reason"])

    def served_proba(models: dict, X_: pd.DataFrame) -> np.ndarray:
        p = ensemble_predict_proba(models, X_)
        return calibrator.transform(p) if calibrator is not None else p

    oof_proba = calibrator.transform(oof_raw) if calibrator is not None else oof_raw

    # 6b. Decision threshold
    oof_selection = select_decision_threshold(y_train, oof_proba, cost_fn=cost_fn, cost_fp=cost_fp)
    decision_threshold = oof_selection["threshold"]
    logger.info(
        "Decision threshold (OOF train, cost FN=%.1f, FP=%.1f): %.2f "
        "(OOF precision=%.4f, recall=%.4f, cost/customer=%.4f)",
        cost_fn, cost_fp, decision_threshold,
        oof_selection["precision"], oof_selection["recall"], oof_selection["cost_per_customer"],
    )

    # 6c. Risk bands: relative score bands from the same OOF predictions. They
    # are descriptive (rank of the score); the retention decision stays at
    # decision_threshold.
    risk_bands = compute_risk_bands(oof_proba, y_train)
    logger.info(
        "Risk band cutoffs (OOF quantiles %s): %s",
        risk_bands["quantiles"], ", ".join(f"{c:.3f}" for c in risk_bands["cutoffs"]),
    )

    # 7. Ensemble evaluation on the held-out test set, at the fixed threshold
    logger.info("Evaluating ensemble on test at threshold %.2f...", decision_threshold)
    proba_ensemble = served_proba(trained, X_test)
    proba_ensemble_train = served_proba(trained, X_train)
    test_at_threshold = evaluate_at_threshold(
        y_test, proba_ensemble, decision_threshold,
        cost_fn=cost_fn, cost_fp=cost_fp, random_state=seed,
    )
    ci = test_at_threshold["ci"]
    for metric in ("roc_auc", "pr_auc", "brier", "cost_per_customer"):
        logger.info(
            "Test %s: %.4f (95%% bootstrap CI %.4f-%.4f)",
            metric, ci[metric]["estimate"], ci[metric]["ci_low"], ci[metric]["ci_high"],
        )

    # 7a. Naive baselines on the same test customers (paired bootstrap savings)
    try:
        rule_contact = month_to_month_short_tenure_rule(X_test)
    except KeyError as exc:
        logger.warning("Skipping the month-to-month & tenure<12 baseline: %s", exc)
        rule_contact = None
    baselines = naive_baselines(
        y_test, (proba_ensemble >= decision_threshold).astype(int),
        rule_contact=rule_contact,
        cost_fn=cost_fn, cost_fp=cost_fp, random_state=seed,
    )
    for name in ("contact_all", "contact_none", "m2m_tenure_lt_12"):
        if name not in baselines:
            continue
        b = baselines[name]
        sv = b["cost_saving_vs_baseline"]
        logger.info(
            "Baseline %-17s cost/customer %.4f | model saves %.4f (95%% CI %.4f-%.4f)",
            name, b["cost_per_customer"], sv["estimate"], sv["ci_low"], sv["ci_high"],
        )

    # 7b. Gains / lift at the top 10/20/30% of scores
    gains = gains_table(y_test, proba_ensemble, fractions=(0.1, 0.2, 0.3))
    for row in gains:
        logger.info(
            "Top %2d%%: precision %.3f, captures %.1f%% of churners, lift %.2f",
            round(row["fraction"] * 100), row["precision"], 100 * row["capture_rate"], row["lift"],
        )

    test_evaluation = {
        "note": "held-out test set, scored once; CIs are 95% percentile bootstrap (1000 resamples)",
        "bootstrap_ci": {m: ci[m] for m in ("roc_auc", "pr_auc", "brier", "cost_per_customer")},
        "naive_baselines": baselines,
        "gains": gains,
        "reliability": reliability_report(y_test, proba_ensemble),
    }

    ensemble_train_roc_auc = float(roc_auc_score(y_train, proba_ensemble_train))
    ensemble_train_pr_auc = float(average_precision_score(y_train, proba_ensemble_train))
    ensemble_test_roc_auc = float(roc_auc_score(y_test, proba_ensemble))
    ensemble_test_pr_auc = float(average_precision_score(y_test, proba_ensemble))
    ensemble_metrics = {
        "test_roc_auc": ensemble_test_roc_auc,
        "test_pr_auc": ensemble_test_pr_auc,
        "test_brier": float(brier_score_loss(y_test, proba_ensemble)),
        "test_accuracy": test_at_threshold["accuracy"],
        "test_precision": test_at_threshold["precision"],
        "test_recall": test_at_threshold["recall"],
        "test_f1": test_at_threshold["f1"],
        "train_roc_auc": ensemble_train_roc_auc,
        "train_pr_auc": ensemble_train_pr_auc,
        "roc_auc_gap": ensemble_train_roc_auc - ensemble_test_roc_auc,
        "pr_auc_gap": ensemble_train_pr_auc - ensemble_test_pr_auc,
    }
    logger.info(
        "Ensemble ROC-AUC: %.4f | PR-AUC: %.4f | Brier: %.4f",
        ensemble_metrics["test_roc_auc"],
        ensemble_metrics["test_pr_auc"],
        ensemble_metrics["test_brier"],
    )
    logger.info(
        "Ensemble train-test gap — ROC-AUC: %.4f | PR-AUC: %.4f",
        ensemble_metrics["roc_auc_gap"],
        ensemble_metrics["pr_auc_gap"],
    )

    threshold_analysis = {
        "selected_on": f"out-of-fold ensemble predictions on the training set ({cv_folds}-fold)",
        "cost_false_negative": cost_fn,
        "cost_false_positive": cost_fp,
        "threshold": decision_threshold,
        "oof_train": oof_selection,
        "test": test_at_threshold,
    }
    if settings.CHURN_THRESHOLD is not None:
        logger.warning(
            "CHURN_THRESHOLD=%.2f is set: it overrides the trained decision_threshold=%.2f at serving time",
            settings.CHURN_THRESHOLD, decision_threshold,
        )

    # 8. L1 feature-selection diagnostic (separate from the deployed model)
    lr_params = configs["Logistic Regression"][1]
    l1_report = l1_feature_selection_report(
        X_train, y_train, C=lr_params.get("C", 1.0), random_state=seed
    )
    logger.info(
        "L1 feature selection: %d/%d features kept (C=%.2f)",
        l1_report["n_features_selected"], l1_report["n_features_total"], l1_report["C"],
    )
    if l1_report["zeroed_features"]:
        logger.info("L1 zeroed out: %s", ", ".join(l1_report["zeroed_features"]))

    regularization = {
        "Logistic Regression": {
            "solver": lr_params.get("solver"),
            "C": lr_params.get("C", 1.0),
            "l1_ratio": lr_params.get("l1_ratio", 0.0),
        }
    }

    # 9. Save
    logger.info("Saving artifacts to %s...", output_dir)
    bundle = save_artifacts(
        trained, ensemble_metrics, cv_summary, X_train, X_test,
        calibration_report=calibration_report, threshold_analysis=threshold_analysis,
        regularization=regularization, l1_feature_selection=l1_report,
        per_model_gaps=gap_reports, decision_threshold=decision_threshold,
        risk_bands=risk_bands, model_selection=model_selection,
        hyperparameters=hyperparameters, test_evaluation=test_evaluation,
        data_sha256=data_sha256, output_dir=output_dir, random_state=seed,
        data_path=data_path,
    )

    logger.info("=" * 70)
    logger.info("TRAINING PIPELINE COMPLETE")
    logger.info("=" * 70)
    return bundle


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the Telco churn ensemble.")
    parser.add_argument("--params", type=Path, default=None, help="params.yaml path")
    parser.add_argument("--data", type=Path, default=None, help="processed CSV path")
    parser.add_argument("--output-dir", type=Path, default=None, help="where to write the bundle")
    parser.add_argument("--no-mlflow", action="store_true", help="skip MLflow tracking")
    args = parser.parse_args(argv)
    if args.no_mlflow:
        os.environ["MLFLOW_DISABLED"] = "1"
    run_training_pipeline(params=args.params, data_path=args.data, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
