"""
Tests for src/model_bundle.py — the versioned model bundle.

Covers:
    - make_pipeline: scaler only for linear models
    - build/save/load round trip, lineage fields and model_version
    - load_bundle: feature-name consistency, missing keys, bad threshold
    - library version drift is logged as a warning, not an error
    - ensemble_proba: weighted average + calibration
    - the committed models/model_bundle.joblib loads against the serving schema
None of these tests need SHAP.
"""

import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

import src.model_bundle as mb
from config import settings
from src.data_preprocessing import FEATURE_COLUMNS
from src.model_bundle import (
    BUNDLE_FILENAME,
    BundleError,
    build_bundle,
    check_library_versions,
    ensemble_proba,
    load_bundle,
    make_model_version,
    make_pipeline,
    save_bundle,
    validate_bundle,
)


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(5)]), pd.Series(y)


@pytest.fixture
def bundle(data):
    X, y = data
    components = {
        "lr": make_pipeline("Logistic Regression", LogisticRegression, {"max_iter": 500}).fit(X, y),
        "gb": make_pipeline("Gradient Boosting", DecisionTreeClassifier, {"max_depth": 3}).fit(X, y),
    }
    return build_bundle(
        components=components,
        component_names={"lr": "Logistic Regression", "gb": "Gradient Boosting"},
        weights={"lr": 0.5, "gb": 0.5},
        feature_names=list(X.columns),
        background=X.iloc[:20],
        metadata={"decision_threshold": 0.3, "risk_bands": {"cutoffs": [0.2, 0.5]},
                  "calibration": {"applied": False}},
        data_sha256="0123456789abcdef" * 4,
        training_date=datetime(2026, 1, 2, 3, 4, 5),
        git_commit="deadbeef",
    )


def test_make_pipeline_scales_only_linear_models():
    lr = make_pipeline("Logistic Regression", LogisticRegression, {})
    tree = make_pipeline("CatBoost", DecisionTreeClassifier, {})
    assert [n for n, _ in lr.steps] == ["scaler", "clf"]
    assert [n for n, _ in tree.steps] == ["clf"]


def test_model_version_format():
    assert make_model_version(datetime(2026, 1, 2, 3, 4, 5), "abcdef0123") == "20260102.030405-abcdef01"


def test_bundle_carries_lineage(bundle):
    assert bundle["model_version"] == "20260102.030405-01234567"
    assert bundle["git_sha"] == "deadbeef"
    assert bundle["decision_threshold"] == 0.3
    assert bundle["risk_bands"]["cutoffs"] == [0.2, 0.5]
    assert "scikit-learn" in bundle["library_versions"]
    meta = bundle["metadata"]
    for key in ("model_version", "training_date", "git_sha", "data_sha256",
                "library_versions", "feature_names"):
        assert key in meta


def test_save_load_round_trip(bundle, data, tmp_path):
    X, _ = data
    path = save_bundle(bundle, tmp_path / BUNDLE_FILENAME)
    loaded = load_bundle(path, expected_features=list(X.columns))
    np.testing.assert_allclose(ensemble_proba(loaded, X), ensemble_proba(bundle, X))


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(BundleError, match="not found"):
        load_bundle(tmp_path / "nope.joblib")


def test_feature_name_mismatch_raises(bundle, tmp_path):
    path = save_bundle(bundle, tmp_path / BUNDLE_FILENAME)
    with pytest.raises(BundleError, match="feature names"):
        load_bundle(path, expected_features=["f0", "f1", "f2", "f3", "other"])
    with pytest.raises(BundleError, match="order differs=True"):
        load_bundle(path, expected_features=["f1", "f0", "f2", "f3", "f4"])


def test_component_fitted_on_other_features_raises(bundle, data):
    X, y = data
    other = X.rename(columns={"f4": "zzz"})
    bundle["components"]["gb"] = make_pipeline("CatBoost", DecisionTreeClassifier, {}).fit(other, y)
    with pytest.raises(BundleError, match="different feature names"):
        validate_bundle(bundle)


def test_missing_key_raises(bundle):
    del bundle["data_sha256"]
    with pytest.raises(BundleError, match="lacks keys"):
        validate_bundle(bundle)


@pytest.mark.parametrize("threshold", [None, 0.0, 1.0, 1.5])
def test_invalid_threshold_raises(bundle, threshold):
    bundle["decision_threshold"] = threshold
    with pytest.raises(BundleError, match="decision_threshold"):
        validate_bundle(bundle)


def test_weights_must_match_components(bundle):
    bundle["weights"] = {"lr": 1.0}
    with pytest.raises(BundleError, match="weights"):
        validate_bundle(bundle)


def test_library_drift_warns(bundle, tmp_path, caplog):
    bundle["library_versions"] = {**bundle["library_versions"], "scikit-learn": "0.0.1"}
    path = save_bundle(bundle, tmp_path / BUNDLE_FILENAME)
    caplog.set_level(logging.WARNING, logger=mb.logger.name)
    load_bundle(path)  # drift is a warning, not an error
    assert any("scikit-learn trained with 0.0.1" in r.getMessage() for r in caplog.records)


def test_no_drift_no_warning(caplog):
    caplog.set_level(logging.WARNING, logger=mb.logger.name)
    assert check_library_versions(mb.library_versions()) == []
    assert not caplog.records


def test_not_a_dict_raises(tmp_path):
    path = tmp_path / BUNDLE_FILENAME
    joblib.dump(["not", "a", "bundle"], path)
    with pytest.raises(BundleError, match="dict"):
        load_bundle(path)


def test_ensemble_proba_is_weighted_average(bundle, data):
    X, _ = data
    bundle["weights"] = {"lr": 3.0, "gb": 1.0}  # normalized to 0.75 / 0.25
    expected = (0.75 * bundle["components"]["lr"].predict_proba(X)[:, 1]
                + 0.25 * bundle["components"]["gb"].predict_proba(X)[:, 1])
    np.testing.assert_allclose(ensemble_proba(bundle, X), expected)


def test_ensemble_proba_applies_calibration(bundle, data):
    X, _ = data
    raw = ensemble_proba(bundle, X)
    bundle["calibration"] = {"applied": True,
                             "params": {"method": "platt", "coef": 1.0, "intercept": 1.0}}
    assert (ensemble_proba(bundle, X) > raw).all()


def test_committed_bundle_loads_against_serving_schema():
    path = settings.MODELS_DIR / BUNDLE_FILENAME
    bundle = load_bundle(path, expected_features=FEATURE_COLUMNS)
    assert set(bundle["components"]) == {"lr", "gb", "cat"}
    assert [n for n, _ in bundle["components"]["lr"].steps] == ["scaler", "clf"]
    assert 0 < bundle["decision_threshold"] < 1
