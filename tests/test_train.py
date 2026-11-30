"""
Tests for src/train.py — data loading and splitting utilities.

Covers:
    - load_data: correct shapes and types
    - split_and_scale: stratification, scaling, no data leakage
"""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

import src.train as train_mod
from src.train import (
    compare_models_cv,
    load_data,
    load_tuned_configs,
    oof_ensemble_proba,
    select_decision_threshold,
    split_and_scale,
)

# ═══════════════════════════════════════════════════════════════════════════
#  LOAD DATA TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestLoadData:
    """Tests for load_data(): reads the processed CSV."""

    def test_returns_dataframe_and_series(self):
        """Must return (X: DataFrame, y: Series)."""
        X, y = load_data()
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)

    def test_target_not_in_features(self):
        """The 'Churn' column must NOT be in X (features)."""
        X, y = load_data()
        assert "Churn" not in X.columns

    def test_target_is_binary(self):
        """Target variable should only contain 0 and 1."""
        _, y = load_data()
        assert set(y.unique()).issubset({0, 1})

    def test_no_missing_values(self):
        """Processed data should have no NaN values."""
        X, y = load_data()
        assert not X.isnull().any().any(), "Features contain NaN values"
        assert not y.isnull().any(), "Target contains NaN values"

    def test_has_expected_feature_count(self):
        """Processed data should have 35 features."""
        X, _ = load_data()
        assert X.shape[1] == 35, f"Expected 35 features, got {X.shape[1]}"

    def test_has_enough_samples(self):
        """Dataset should have thousands of records (not empty or truncated)."""
        X, _ = load_data()
        assert X.shape[0] > 5000, f"Expected > 5000 rows, got {X.shape[0]}"


# ═══════════════════════════════════════════════════════════════════════════
#  SPLIT AND SCALE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestSplitAndScale:
    """Tests for split_and_scale(): stratified split + StandardScaler."""

    @pytest.fixture(scope="class")
    def split_result(self):
        """Load data and split once for all tests in this class."""
        X, y = load_data()
        return split_and_scale(X, y, test_size=0.3, random_state=42)

    def test_returns_five_items(self, split_result):
        """Must return (X_train, X_test, y_train, y_test, scaler)."""
        assert len(split_result) == 5

    def test_train_test_sizes(self, split_result):
        """70/30 split: train should be ~70% of total."""
        X_train, X_test, y_train, y_test, _ = split_result
        total = len(X_train) + len(X_test)
        train_ratio = len(X_train) / total
        assert 0.68 <= train_ratio <= 0.72, (
            f"Expected ~0.70 train ratio, got {train_ratio:.3f}"
        )

    def test_features_preserved(self, split_result):
        """Train and test must have the same number of columns."""
        X_train, X_test, _, _, _ = split_result
        assert X_train.shape[1] == X_test.shape[1]

    def test_stratification(self, split_result):
        """Churn ratio should be similar in train and test sets."""
        _, _, y_train, y_test, _ = split_result
        train_churn_rate = y_train.mean()
        test_churn_rate = y_test.mean()
        # Allow 2% tolerance
        assert abs(train_churn_rate - test_churn_rate) < 0.02, (
            f"Stratification broken: train={train_churn_rate:.3f}, "
            f"test={test_churn_rate:.3f}"
        )

    def test_scaling_zero_mean(self, split_result):
        """After StandardScaler, train features should have ~0 mean."""
        X_train, _, _, _, _ = split_result
        means = X_train.mean()
        # Each feature's mean should be very close to 0
        assert (means.abs() < 0.1).all(), (
            f"Some features have mean far from 0: {means[means.abs() >= 0.1]}"
        )

    def test_scaling_unit_variance(self, split_result):
        """After StandardScaler, train features should have ~1 std."""
        X_train, _, _, _, _ = split_result
        stds = X_train.std()
        # Each feature's std should be close to 1 (±0.2 tolerance)
        assert ((stds - 1.0).abs() < 0.2).all(), (
            f"Some features have std far from 1: {stds[(stds - 1.0).abs() >= 0.2]}"
        )

    def test_no_data_leakage(self, split_result):
        """Test set should NOT have zero mean (scaler fitted on train only)."""
        _, X_test, _, _, _ = split_result
        test_means = X_test.mean()
        # Test means should NOT all be exactly 0 (that would mean leakage)
        assert not (test_means.abs() < 0.001).all(), (
            "Test set has near-zero means — possible data leakage!"
        )

    def test_scaler_is_fitted(self, split_result):
        """The returned scaler should already be fitted (has mean_ attribute)."""
        _, _, _, _, scaler = split_result
        assert hasattr(scaler, "mean_"), "Scaler is not fitted"
        assert hasattr(scaler, "scale_"), "Scaler is not fitted"


# ═══════════════════════════════════════════════════════════════════════════
#  OUT-OF-FOLD THRESHOLD SELECTION TESTS (small synthetic data)
# ═══════════════════════════════════════════════════════════════════════════

_CHEAP_CONFIGS = {
    "lr": (LogisticRegression, {"max_iter": 500, "random_state": 0}),
    "tree": (DecisionTreeClassifier, {"max_depth": 3, "random_state": 0}),
}


@pytest.fixture(scope="module")
def synthetic_xy():
    X, y = make_classification(
        n_samples=300, n_features=6, n_informative=4, weights=[0.73], random_state=1,
    )
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(6)]), pd.Series(y)


class TestOofEnsembleProba:
    def test_shape_and_range(self, synthetic_xy):
        X, y = synthetic_xy
        p = oof_ensemble_proba(X, y, ["lr", "tree"], n_splits=5, random_state=0,
                               model_configs=_CHEAP_CONFIGS)
        assert p.shape == (len(X),)
        assert ((p >= 0) & (p <= 1)).all()

    def test_equals_average_of_component_cross_val_predict(self, synthetic_xy):
        X, y = synthetic_xy
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        expected = np.mean([
            cross_val_predict(cls(**params), X, y, cv=cv, method="predict_proba")[:, 1]
            for cls, params in _CHEAP_CONFIGS.values()
        ], axis=0)
        p = oof_ensemble_proba(X, y, ["lr", "tree"], n_splits=5, random_state=0,
                               model_configs=_CHEAP_CONFIGS)
        np.testing.assert_allclose(p, expected)

    def test_differs_from_in_sample_predictions(self, synthetic_xy):
        """OOF scores must not be the optimistic in-sample fit."""
        X, y = synthetic_xy
        tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
        oof = oof_ensemble_proba(X, y, ["tree"], n_splits=5, random_state=0,
                                 model_configs=_CHEAP_CONFIGS)
        assert not np.allclose(oof, tree.predict_proba(X)[:, 1])


class TestSelectDecisionThreshold:
    def test_returns_cost_optimal_threshold(self, synthetic_xy):
        X, y = synthetic_xy
        p = oof_ensemble_proba(X, y, ["lr"], n_splits=5, random_state=0,
                               model_configs=_CHEAP_CONFIGS)
        res = select_decision_threshold(y, p, cost_fn=5.0, cost_fp=1.0)
        assert 0 < res["threshold"] < 1
        assert res["cost_per_customer"] == pytest.approx(res["total_cost"] / len(y))
        y_arr = y.to_numpy()
        for t in np.linspace(0.01, 0.99, 99):
            pred = p >= t
            cost = 5.0 * np.sum(~pred & (y_arr == 1)) + 1.0 * np.sum(pred & (y_arr == 0))
            assert cost >= res["total_cost"]


class TestPipelineThresholdNotTunedOnTest:
    """run_training_pipeline picks the threshold on train OOF, then scores test once."""

    def test_threshold_selected_on_train_only(self, synthetic_xy, monkeypatch):
        X, y = synthetic_xy
        monkeypatch.setattr(train_mod, "load_data", lambda: (X, y))
        for name in list(train_mod.MODEL_CONFIGS):
            key = "tree" if name in ("Gradient Boosting", "CatBoost") else "lr"
            monkeypatch.setitem(train_mod.MODEL_CONFIGS, name, _CHEAP_CONFIGS[key])

        seen_lengths = []
        real_find = train_mod.find_optimal_threshold

        def spy_find(y_sel, proba, **kw):
            seen_lengths.append(len(y_sel))
            return real_find(y_sel, proba, **kw)

        monkeypatch.setattr(train_mod, "find_optimal_threshold", spy_find)

        captured = {}

        def fake_save(*args, **kwargs):
            captured["args"], captured["kwargs"] = args, kwargs

        monkeypatch.setattr(train_mod, "save_artifacts", fake_save)

        train_mod.run_training_pipeline()

        n_test = int(np.ceil(len(X) * train_mod.settings.TEST_SIZE))
        n_train = len(X) - n_test
        assert seen_lengths == [n_train], "threshold must be tuned on training OOF only"

        kw = captured["kwargs"]
        analysis = kw["threshold_analysis"]
        assert kw["decision_threshold"] == analysis["oof_train"]["threshold"]
        assert analysis["test"]["threshold"] == kw["decision_threshold"]
        assert analysis["test"]["n"] == n_test
        assert "cost_per_customer" in analysis["test"]["ci"]
        ensemble_metrics = captured["args"][2]
        assert ensemble_metrics["test_recall"] == analysis["test"]["recall"]

        # Model selection / CV come from train-only repeated CV (5 x 3).
        cv_summary = captured["args"][3]
        assert cv_summary["pr_auc"]["n_folds"] == 15
        selection = kw["model_selection"]
        assert "Ensemble" in selection["models"]
        assert selection["models"]["Ensemble"] == cv_summary

        # Hyperparameters: stale tuning results (other defaults) are not adopted.
        hp = kw["hyperparameters"]
        assert not any(m["adopted"] for m in hp["models"].values())

        # Test evaluation: CIs, naive baselines and the gains table.
        ev = kw["test_evaluation"]
        assert set(ev["bootstrap_ci"]) == {"roc_auc", "pr_auc", "brier", "cost_per_customer"}
        assert {"contact_all", "contact_none", "model"} <= set(ev["naive_baselines"])
        assert [g["fraction"] for g in ev["gains"]] == [0.1, 0.2, 0.3]

        # Calibration is assessed on OOF train predictions.
        cal = kw["calibration_report"]
        assert cal["oof_uncalibrated"]["n"] == n_train
        assert isinstance(cal["applied"], bool)

        # Risk bands come from the same train-only OOF scores (never test).
        bands = kw["risk_bands"]
        assert bands["n_oof"] == n_train
        assert bands["labels"] == ["Low", "Medium", "High", "Very High"]
        assert bands["cutoffs"] == sorted(bands["cutoffs"])
        assert sum(v["share"] for v in bands["oof_band_summary"].values()) == pytest.approx(1.0)


# ═══════════════════════════════════════════════════════════════════════════
#  TUNED HYPERPARAMETERS / TRAIN-ONLY MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

_BASE = {
    "lr": (LogisticRegression, {"max_iter": 500, "C": 1.0}),
    "tree": (DecisionTreeClassifier, {"max_depth": 3}),
}


def _write_tuned(tmp_path, **entries):
    path = tmp_path / "tuned.json"
    path.write_text(json.dumps(entries))
    return path


class TestLoadTunedConfigs:
    def test_missing_file_keeps_defaults(self, tmp_path):
        configs, report = load_tuned_configs(tmp_path / "nope.json", _BASE)
        assert configs == _BASE
        assert "note" in report

    def test_adopted_params_are_merged(self, tmp_path):
        path = _write_tuned(tmp_path, lr={
            "baseline_params": {"max_iter": 500, "C": 1.0},
            "best_params": {"max_iter": 500, "C": 0.3},
            "tuned_overrides": {"C": 0.3},
            "adopt": True,
            "selection": {"rationale": "adopted: gain > 1 SE", "gain_mean": 0.02, "gain_se": 0.005},
        })
        configs, report = load_tuned_configs(path, _BASE)
        assert configs["lr"] == (LogisticRegression, {"max_iter": 500, "C": 0.3})
        assert configs["tree"] == _BASE["tree"]
        assert report["models"]["lr"]["adopted"] is True
        assert report["models"]["lr"]["rationale"] == "adopted: gain > 1 SE"

    def test_rejected_params_keep_defaults(self, tmp_path):
        path = _write_tuned(tmp_path, lr={
            "baseline_params": {"max_iter": 500, "C": 1.0},
            "best_params": {"max_iter": 500, "C": 0.3},
            "adopt": False,
            "selection": {"rationale": "kept defaults: gain within 1 SE"},
        })
        configs, report = load_tuned_configs(path, _BASE)
        assert configs["lr"] == _BASE["lr"]
        assert report["models"]["lr"]["adopted"] is False
        assert "within 1 SE" in report["models"]["lr"]["rationale"]

    def test_stale_baseline_is_not_adopted(self, tmp_path):
        path = _write_tuned(tmp_path, lr={
            "baseline_params": {"max_iter": 500, "C": 5.0},
            "best_params": {"max_iter": 500, "C": 0.3},
            "adopt": True,
            "selection": {"rationale": "adopted"},
        })
        configs, report = load_tuned_configs(path, _BASE)
        assert configs["lr"] == _BASE["lr"]
        assert "stale" in report["models"]["lr"]["rationale"]

    def test_legacy_file_without_selection_is_not_adopted(self, tmp_path):
        path = _write_tuned(tmp_path, lr={
            "best_params": {"C": 0.3}, "best_cv_pr_auc": 0.7, "improvement": 0.01,
        })
        configs, report = load_tuned_configs(path, _BASE)
        assert configs["lr"] == _BASE["lr"]
        assert report["models"]["lr"]["adopted"] is False

    def test_repo_tuning_file_is_consistent_with_defaults(self):
        """The committed tuned_hyperparameters.json was made against the current defaults."""
        _, report = load_tuned_configs()
        assert report["models"], "models/tuned_hyperparameters.json has no entries"
        for entry in report["models"].values():
            assert "stale" not in entry["rationale"]
            assert "predates" not in entry["rationale"]


class TestCompareModelsCv:
    def test_shared_folds_and_ensemble_comparison(self, synthetic_xy):
        X, y = synthetic_xy
        report, folds = compare_models_cv(
            X, y, _CHEAP_CONFIGS, component_names=["lr", "tree"],
            n_splits=3, n_repeats=2, random_state=0,
        )
        assert set(report["models"]) == {"lr", "tree", "Ensemble"}
        for name, summary in report["models"].items():
            assert summary["pr_auc"]["n_folds"] == 6
            assert summary["pr_auc"]["mean"] == pytest.approx(np.mean(folds[name]["pr_auc"]))
        assert report["best_single_model"] in {"lr", "tree"}
        assert report["ranking_by_pr_auc"][0] in report["models"]
        evs = report["ensemble_vs_best_single"]
        best = report["best_single_model"]
        assert evs["gain_mean"] == pytest.approx(
            np.mean(np.array(folds["Ensemble"]["pr_auc"]) - np.array(folds[best]["pr_auc"]))
        )
