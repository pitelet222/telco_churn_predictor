"""
Versioned model bundle: one joblib file that holds everything serving needs.

``src/train.py`` writes ``models/model_bundle.joblib`` and
``app/churn_service.py`` loads it. The bundle contains

* ``components``: the fitted ensemble members, each a ``Pipeline``. Logistic
  Regression is ``Pipeline([("scaler", StandardScaler()), ("clf", ...)])``;
  the tree models are scale-invariant and are ``Pipeline([("clf", ...)])``.
  Every pipeline takes the *unscaled* feature frame from
  ``src.data_preprocessing.transform``, so cross-validation, calibration and
  serving all apply the same preprocessing (the scaler is refit inside each
  CV fold, not once on the whole training split).
* ``feature_names``, ``weights`` and ``background`` (unscaled SHAP
  background rows).
* the serving decisions: ``decision_threshold``, ``risk_bands`` (OOF score
  quantile cutoffs) and ``calibration`` (post-averaging calibrator).
* ``metadata``: the full training report, the same dict as the
  human-readable ``models/model_metadata.json`` sidecar.
* lineage: ``model_version``, ``training_date``, ``git_sha``,
  ``data_sha256`` and ``library_versions``.

``load_bundle`` checks that the bundle is complete, that its feature names
match the serving feature schema and every component, and logs a warning when
the installed library versions differ from the ones it was trained with.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import warnings
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from log_config import get_logger
from src.calibration import apply_calibration

logger = get_logger(__name__)

BUNDLE_FILENAME = "model_bundle.joblib"
METADATA_FILENAME = "model_metadata.json"
BUNDLE_FORMAT_VERSION = 1

# Models that need standardized inputs. Everything else here is a tree
# ensemble, which is invariant to per-feature affine scaling.
SCALED_MODELS = frozenset({"Logistic Regression"})

# Distributions whose version is recorded and checked on load.
TRACKED_LIBRARIES = ("scikit-learn", "catboost", "numpy", "pandas", "joblib")

REQUIRED_KEYS = (
    "format_version",
    "model_version",
    "components",
    "component_names",
    "weights",
    "feature_names",
    "background",
    "metadata",
    "decision_threshold",
    "risk_bands",
    "calibration",
    "library_versions",
    "data_sha256",
    "git_sha",
    "training_date",
)


class BundleError(RuntimeError):
    """The model bundle is missing, incomplete or inconsistent."""


# ── Pipelines ───────────────────────────────────────────────────────────────

def make_pipeline(name: str, cls: type, params: dict[str, Any]) -> Pipeline:
    """Unfitted ``Pipeline`` for one model config (scaler only where needed)."""
    steps: list[tuple[str, Any]] = []
    if name in SCALED_MODELS:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", cls(**params)))
    return Pipeline(steps)


# ── Lineage helpers ─────────────────────────────────────────────────────────

def library_versions() -> dict[str, str | None]:
    """Installed versions of python and the tracked libraries."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for dist in TRACKED_LIBRARIES:
        try:
            versions[dist] = importlib_metadata.version(dist)
        except importlib_metadata.PackageNotFoundError:
            versions[dist] = None
    return versions


def file_sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_sha(repo_dir: Path | None = None) -> str | None:
    """``HEAD`` commit of the repo (suffixed ``-dirty`` with local changes), or None."""
    cwd = str(repo_dir) if repo_dir is not None else None
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
            text=True, check=True, timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=cwd,
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{sha}-dirty" if dirty else sha


def make_model_version(training_date: datetime, data_sha256: str) -> str:
    """``YYYYMMDD.HHMMSS-<first 8 hex of the data SHA-256>``."""
    return f"{training_date:%Y%m%d.%H%M%S}-{data_sha256[:8]}"


# ── Build / save / load ─────────────────────────────────────────────────────

def build_bundle(
    components: dict[str, Pipeline],
    component_names: dict[str, str],
    weights: dict[str, float],
    feature_names: list[str],
    background: pd.DataFrame,
    metadata: dict[str, Any],
    data_sha256: str,
    training_date: datetime,
    git_commit: str | None,
) -> dict[str, Any]:
    """Assemble the bundle dict (also stamps the lineage into ``metadata``).

    ``components`` maps the short serving key (``lr``, ``gb``, ``cat``) to a
    fitted pipeline and ``component_names`` maps it to the display name used
    in the metadata.
    """
    versions = library_versions()
    model_version = make_model_version(training_date, data_sha256)
    lineage = {
        "model_version": model_version,
        "training_date": training_date.strftime("%Y-%m-%d %H:%M:%S"),
        "git_sha": git_commit,
        "data_sha256": data_sha256,
        "library_versions": versions,
        "feature_names": list(feature_names),
        "bundle_file": BUNDLE_FILENAME,
        "bundle_format_version": BUNDLE_FORMAT_VERSION,
    }
    metadata = {**metadata, **lineage}
    bundle = {
        "format_version": BUNDLE_FORMAT_VERSION,
        "model_version": model_version,
        "components": dict(components),
        "component_names": dict(component_names),
        "weights": dict(weights),
        "feature_names": list(feature_names),
        "background": background[list(feature_names)].reset_index(drop=True),
        "metadata": metadata,
        "decision_threshold": metadata.get("decision_threshold"),
        "risk_bands": metadata.get("risk_bands") or {},
        "calibration": metadata.get("calibration") or {},
        "library_versions": versions,
        "data_sha256": data_sha256,
        "git_sha": git_commit,
        "training_date": lineage["training_date"],
    }
    validate_bundle(bundle, expected_features=feature_names)
    return bundle


def save_bundle(bundle: dict[str, Any], path: Path) -> Path:
    """Write the bundle with joblib (compressed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    logger.info("Saved %s (model_version=%s)", path.name, bundle["model_version"])
    return path


def _component_features(model: Any) -> list[str] | None:
    names = getattr(model, "feature_names_in_", None)
    return list(names) if names is not None else None


def validate_bundle(bundle: dict[str, Any], expected_features: list[str] | None = None) -> None:
    """Raise ``BundleError`` unless the bundle is complete and self-consistent."""
    missing = [key for key in REQUIRED_KEYS if key not in bundle]
    if missing:
        raise BundleError(f"model bundle lacks keys: {missing}")
    if bundle["format_version"] != BUNDLE_FORMAT_VERSION:
        raise BundleError(
            f"model bundle format {bundle['format_version']} is not supported "
            f"(expected {BUNDLE_FORMAT_VERSION}); retrain with `python -m src.train`"
        )

    features = list(bundle["feature_names"])
    if expected_features is not None and features != list(expected_features):
        extra = sorted(set(features) - set(expected_features))
        lacking = sorted(set(expected_features) - set(features))
        raise BundleError(
            "model bundle feature names do not match the serving schema "
            f"(extra={extra}, missing={lacking}, order differs={not extra and not lacking})"
        )

    components = bundle["components"]
    if not components:
        raise BundleError("model bundle has no components")
    if set(bundle["weights"]) != set(components):
        raise BundleError(
            f"bundle weights {sorted(bundle['weights'])} do not match components {sorted(components)}"
        )
    if set(bundle["component_names"]) != set(components):
        raise BundleError("bundle component_names do not match components")
    for key, model in components.items():
        if not hasattr(model, "predict_proba"):
            raise BundleError(f"component {key!r} has no predict_proba")
        names = _component_features(model)
        if names is not None and names != features:
            raise BundleError(f"component {key!r} was fitted on different feature names")

    if list(bundle["background"].columns) != features:
        raise BundleError("bundle SHAP background columns do not match feature_names")

    threshold = bundle["decision_threshold"]
    if threshold is None or not 0.0 < float(threshold) < 1.0:
        raise BundleError(f"bundle decision_threshold {threshold!r} is not in (0, 1)")
    cutoffs = (bundle["risk_bands"] or {}).get("cutoffs")
    if cutoffs is not None and list(cutoffs) != sorted(cutoffs):
        raise BundleError("bundle risk_bands cutoffs are not sorted")


def check_library_versions(trained: dict[str, str | None]) -> list[str]:
    """Warn (and return the messages) for each library whose version changed."""
    current = library_versions()
    drift = []
    for lib, version in trained.items():
        now = current.get(lib)
        if version is not None and now != version:
            drift.append(f"{lib} trained with {version}, running {now}")
    for message in drift:
        logger.warning("Model bundle library version drift: %s", message)
    return drift


def load_bundle(path: Path, expected_features: list[str] | None = None) -> dict[str, Any]:
    """Load and validate the bundle; warn on library version drift."""
    path = Path(path)
    if not path.exists():
        raise BundleError(f"{path} not found; train the model with `python -m src.train`")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = joblib.load(path)
    for w in caught:  # e.g. sklearn InconsistentVersionWarning on unpickling
        logger.warning("While loading %s: %s", path.name, w.message)
    if not isinstance(bundle, dict):
        raise BundleError(f"{path} does not contain a model bundle dict")
    validate_bundle(bundle, expected_features=expected_features)
    check_library_versions(bundle["library_versions"])
    logger.info(
        "Loaded model bundle %s (model_version=%s, trained %s, git %s)",
        path.name, bundle["model_version"], bundle["training_date"], bundle["git_sha"],
    )
    return bundle


# ── Scoring ─────────────────────────────────────────────────────────────────

def normalized_weights(bundle: dict[str, Any]) -> dict[str, float]:
    """Soft-voting weights per component key, normalized to sum to 1."""
    raw = {key: float(w) for key, w in bundle["weights"].items()}
    total = sum(raw.values())
    if total <= 0:
        raise BundleError("bundle weights must sum to a positive number")
    return {key: w / total for key, w in raw.items()}


def ensemble_proba(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Served P(churn): weighted component average, then the calibrator.

    ``X`` is the unscaled feature frame (``src.data_preprocessing``); each
    component pipeline applies its own scaling.
    """
    X = X[bundle["feature_names"]]
    weights = normalized_weights(bundle)
    proba = sum(
        weights[key] * model.predict_proba(X)[:, 1]
        for key, model in bundle["components"].items()
    )
    return np.asarray(apply_calibration(proba, bundle["calibration"]), dtype=float)
