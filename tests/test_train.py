"""
Tests for src/train.py — data loading and splitting utilities.

Covers:
    - load_data: correct shapes and types
    - split_data: stratification, unscaled features
    - build_model: scaler inside the pipeline, fitted per training fold
    - save_artifacts: one versioned model bundle + metadata sidecar
"""

import contextlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import src.train as train_mod
from src.model_bundle import BUNDLE_FILENAME, METADATA_FILENAME, load_bundle
from src.tracking import Run
from src.train import (
    build_model,
    compare_models_cv,
    load_data,
    load_tuned_configs,
    oof_ensemble_proba,
    select_decision_threshold,
    split_data,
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
        X, _ = load_data()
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


class TestSplitData:
    """Tests for split_data(): stratified split of the unscaled features."""

    @pytest.fixture(scope="class")
    def split_result(self):
        """Load data and split once for all tests in this class."""
        X, y = load_data()
        return X, split_data(X, y, test_size=0.3, random_state=42)

    def test_returns_four_items(self, split_result):
        """Must return (X_train, X_test, y_train, y_test)."""
        assert len(split_result[1]) == 4

    def test_train_test_sizes(self, split_result):
        """70/30 split: train should be ~70% of total."""
        X_train, X_test, _, _ = split_result[1]
        train_ratio = len(X_train) / (len(X_train) + len(X_test))
        assert 0.68 <= train_ratio <= 0.72, (
            f"Expected ~0.70 train ratio, got {train_ratio:.3f}"
        )

    def test_features_preserved(self, split_result):
        """Train and test must have the same columns."""
        X_train, X_test, _, _ = split_result[1]
        assert list(X_train.columns) == list(X_test.columns)

    def test_stratification(self, split_result):
        """Churn ratio should be similar in train and test sets."""
        _, _, y_train, y_test = split_result[1]
        assert abs(y_train.mean() - y_test.mean()) < 0.02

    def test_features_are_not_scaled(self, split_result):
        """Scaling lives inside the model pipelines, not in the split."""
        X, (X_train, _, _, _) = split_result
        pd.testing.assert_frame_equal(X_train, X.loc[X_train.index])
        assert X_train["tenure"].max() > 10


class TestBuildModel:
    """Each model is a Pipeline; only Logistic Regression has a scaler."""

    def test_logistic_regression_has_scaler(self):
        pipe = build_model("Logistic Regression")
        assert isinstance(pipe, Pipeline)
        assert [name for name, _ in pipe.steps] == ["scaler", "clf"]

    @pytest.mark.parametrize("name", ["Gradient Boosting", "CatBoost", "Random Forest"])
    def test_tree_models_are_unscaled(self, name):
        pipe = build_model(name)
        assert [step for step, _ in pipe.steps] == ["clf"]

    def test_scaler_is_fitted_on_training_rows_only(self, synthetic_xy):
        X, y = synthetic_xy
        X = X * 10 + 3  # not already standardized
        pipe = build_model("Logistic Regression").fit(X.iloc[:200], y.iloc[:200])
        np.testing.assert_allclose(pipe["scaler"].mean_, X.iloc[:200].mean().to_numpy())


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
        n_samples=300,
        n_features=6,
        n_informative=4,
        weights=[0.73],
        random_state=1,
    )
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(6)]), pd.Series(y)


class TestOofEnsembleProba:
    def test_shape_and_range(self, synthetic_xy):
        X, y = synthetic_xy
        p = oof_ensemble_proba(
            X,
            y,
            ["lr", "tree"],
            n_splits=5,
            random_state=0,
            model_configs=_CHEAP_CONFIGS,
        )
        assert p.shape == (len(X),)
        assert ((p >= 0) & (p <= 1)).all()

    def test_equals_average_of_component_cross_val_predict(self, synthetic_xy):
        X, y = synthetic_xy
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        expected = np.mean(
            [
                cross_val_predict(cls(**params), X, y, cv=cv, method="predict_proba")[
                    :, 1
                ]
                for cls, params in _CHEAP_CONFIGS.values()
            ],
            axis=0,
        )
        p = oof_ensemble_proba(
            X,
            y,
            ["lr", "tree"],
            n_splits=5,
            random_state=0,
            model_configs=_CHEAP_CONFIGS,
        )
        np.testing.assert_allclose(p, expected)

    def test_differs_from_in_sample_predictions(self, synthetic_xy):
        """OOF scores must not be the optimistic in-sample fit."""
        X, y = synthetic_xy
        tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
        oof = oof_ensemble_proba(
            X, y, ["tree"], n_splits=5, random_state=0, model_configs=_CHEAP_CONFIGS
        )
        assert not np.allclose(oof, tree.predict_proba(X)[:, 1])


class TestSelectDecisionThreshold:
    def test_returns_cost_optimal_threshold(self, synthetic_xy):
        X, y = synthetic_xy
        p = oof_ensemble_proba(
            X, y, ["lr"], n_splits=5, random_state=0, model_configs=_CHEAP_CONFIGS
        )
        res = select_decision_threshold(y, p, cost_fn=5.0, cost_fp=1.0)
        assert 0 < res["threshold"] < 1
        assert res["cost_per_customer"] == pytest.approx(res["total_cost"] / len(y))
        y_arr = y.to_numpy()
        for t in np.linspace(0.01, 0.99, 99):
            pred = p >= t
            cost = 5.0 * np.sum(~pred & (y_arr == 1)) + 1.0 * np.sum(
                pred & (y_arr == 0)
            )
            assert cost >= res["total_cost"]


@contextlib.contextmanager
def _noop_run(*_args, **_kwargs):
    """Stand-in for src.tracking.start_run that never touches MLflow."""
    yield Run(None)


class TestPipelineThresholdNotTunedOnTest:
    """run_training_pipeline picks the threshold on train OOF, then scores test once."""

    def test_threshold_selected_on_train_only(self, synthetic_xy, monkeypatch):
        X, y = synthetic_xy
        monkeypatch.setattr(train_mod, "load_data", lambda *_a, **_k: (X, y))
        for name in list(train_mod.BASE_MODEL_CONFIGS):
            key = "tree" if name in ("Gradient Boosting", "CatBoost") else "lr"
            monkeypatch.setitem(train_mod.BASE_MODEL_CONFIGS, name, _CHEAP_CONFIGS[key])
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
            return {
                "model_version": "test",
                "metadata": {
                    "hyperparameters": {},
                    "threshold_analysis": kwargs["threshold_analysis"],
                    "decision_threshold": kwargs["decision_threshold"],
                },
            }

        monkeypatch.setattr(train_mod, "save_artifacts", fake_save)
        monkeypatch.setattr(train_mod, "start_run", _noop_run)
        monkeypatch.setattr(
            train_mod, "DATA_PATH", train_mod.Path("does-not-exist.csv")
        )

        params = {**train_mod.load_params(), "models": {}}
        train_mod.run_training_pipeline(params=params)

        n_test = int(np.ceil(len(X) * train_mod.settings.TEST_SIZE))
        n_train = len(X) - n_test
        assert seen_lengths == [n_train], "threshold must be tuned on training OOF only"

        kw = captured["kwargs"]
        analysis = kw["threshold_analysis"]
        assert kw["decision_threshold"] == analysis["oof_train"]["threshold"]
        assert analysis["test"]["threshold"] == kw["decision_threshold"]
        assert analysis["test"]["n"] == n_test
        assert "cost_per_customer" in analysis["test"]["ci"]
        ensemble_metrics = captured["args"][1]
        assert ensemble_metrics["test_recall"] == analysis["test"]["recall"]

        # Model selection / CV come from train-only repeated CV (5 x 3).
        cv_summary = captured["args"][2]
        assert cv_summary["pr_auc"]["n_folds"] == 15
        selection = kw["model_selection"]
        assert "Ensemble" in selection["models"]
        assert selection["models"]["Ensemble"] == cv_summary

        # Hyperparameters: stale tuning results (other defaults) are not adopted.
        hp = kw["hyperparameters"]
        assert not any(m["adopted"] for m in hp["models"].values())

        # Test evaluation: CIs, naive baselines and the gains table.
        ev = kw["test_evaluation"]
        assert set(ev["bootstrap_ci"]) == {
            "roc_auc",
            "pr_auc",
            "brier",
            "cost_per_customer",
        }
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
        assert sum(
            v["share"] for v in bands["oof_band_summary"].values()
        ) == pytest.approx(1.0)

        # Every trained model handed to save_artifacts is a fitted pipeline.
        for model, _ in captured["args"][0].values():
            assert isinstance(model, Pipeline)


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
        path = _write_tuned(
            tmp_path,
            lr={
                "baseline_params": {"max_iter": 500, "C": 1.0},
                "best_params": {"max_iter": 500, "C": 0.3},
                "tuned_overrides": {"C": 0.3},
                "adopt": True,
                "selection": {
                    "rationale": "adopted: gain > 1 SE",
                    "gain_mean": 0.02,
                    "gain_se": 0.005,
                },
            },
        )
        configs, report = load_tuned_configs(path, _BASE)
        assert configs["lr"] == (LogisticRegression, {"max_iter": 500, "C": 0.3})
        assert configs["tree"] == _BASE["tree"]
        assert report["models"]["lr"]["adopted"] is True
        assert report["models"]["lr"]["rationale"] == "adopted: gain > 1 SE"

    def test_rejected_params_keep_defaults(self, tmp_path):
        path = _write_tuned(
            tmp_path,
            lr={
                "baseline_params": {"max_iter": 500, "C": 1.0},
                "best_params": {"max_iter": 500, "C": 0.3},
                "adopt": False,
                "selection": {"rationale": "kept defaults: gain within 1 SE"},
            },
        )
        configs, report = load_tuned_configs(path, _BASE)
        assert configs["lr"] == _BASE["lr"]
        assert report["models"]["lr"]["adopted"] is False
        assert "within 1 SE" in report["models"]["lr"]["rationale"]

    def test_stale_baseline_is_not_adopted(self, tmp_path):
        path = _write_tuned(
            tmp_path,
            lr={
                "baseline_params": {"max_iter": 500, "C": 5.0},
                "best_params": {"max_iter": 500, "C": 0.3},
                "adopt": True,
                "selection": {"rationale": "adopted"},
            },
        )
        configs, report = load_tuned_configs(path, _BASE)
        assert configs["lr"] == _BASE["lr"]
        assert "stale" in report["models"]["lr"]["rationale"]

    def test_legacy_file_without_selection_is_not_adopted(self, tmp_path):
        path = _write_tuned(
            tmp_path,
            lr={
                "best_params": {"C": 0.3},
                "best_cv_pr_auc": 0.7,
                "improvement": 0.01,
            },
        )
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
            X,
            y,
            _CHEAP_CONFIGS,
            component_names=["lr", "tree"],
            n_splits=3,
            n_repeats=2,
            random_state=0,
        )
        assert set(report["models"]) == {"lr", "tree", "Ensemble"}
        for name, summary in report["models"].items():
            assert summary["pr_auc"]["n_folds"] == 6
            assert summary["pr_auc"]["mean"] == pytest.approx(
                np.mean(folds[name]["pr_auc"])
            )
        assert report["best_single_model"] in {"lr", "tree"}
        assert report["ranking_by_pr_auc"][0] in report["models"]
        evs = report["ensemble_vs_best_single"]
        best = report["best_single_model"]
        assert evs["gain_mean"] == pytest.approx(
            np.mean(
                np.array(folds["Ensemble"]["pr_auc"]) - np.array(folds[best]["pr_auc"])
            )
        )


# ═══════════════════════════════════════════════════════════════════════════
#  MODEL BUNDLE (save_artifacts)
# ═══════════════════════════════════════════════════════════════════════════


class TestSaveArtifactsBundle:
    @pytest.fixture(scope="class")
    def saved(self, tmp_path_factory, synthetic_xy):
        X, y = synthetic_xy
        configs = {
            "Logistic Regression": _CHEAP_CONFIGS["lr"],
            "Gradient Boosting": _CHEAP_CONFIGS["tree"],
            "CatBoost": _CHEAP_CONFIGS["tree"],
        }
        X_train, X_test, y_train, _ = (
            X.iloc[:240],
            X.iloc[240:],
            y.iloc[:240],
            y.iloc[240:],
        )
        trained = train_mod.train_all_models(X_train, y_train, configs)
        cv = {m: {"mean": 0.8, "sd": 0.01} for m in ("roc_auc", "pr_auc", "brier")}
        out = tmp_path_factory.mktemp("models")
        bundle = train_mod.save_artifacts(
            trained,
            {"test_roc_auc": 0.8},
            cv,
            X_train,
            X_test,
            output_dir=out,
            decision_threshold=0.3,
            risk_bands={"labels": ["Low", "High"], "cutoffs": [0.5]},
            calibration_report={"applied": False},
            data_sha256="ab" * 32,
        )
        return out, bundle, X_test

    def test_writes_bundle_and_sidecar(self, saved):
        out, bundle, _ = saved
        assert (out / BUNDLE_FILENAME).exists()
        sidecar = json.loads((out / METADATA_FILENAME).read_text())
        assert sidecar["model_version"] == bundle["model_version"]
        assert sidecar["data_sha256"] == "ab" * 32
        assert sidecar["decision_threshold"] == 0.3
        assert set(sidecar["library_versions"]) >= {
            "python",
            "scikit-learn",
            "catboost",
        }
        assert sidecar["component_pipelines"]["Logistic Regression"] == [
            "scaler",
            "clf",
        ]

    def test_bundle_round_trip(self, saved):
        out, bundle, X_test = saved
        loaded = load_bundle(
            out / BUNDLE_FILENAME, expected_features=list(X_test.columns)
        )
        assert loaded["model_version"] == bundle["model_version"]
        assert loaded["model_version"].endswith("-abababab")
        assert set(loaded["components"]) == {"lr", "gb", "cat"}
        assert loaded["decision_threshold"] == 0.3
        assert loaded["risk_bands"]["cutoffs"] == [0.5]
        assert list(loaded["background"].columns) == list(X_test.columns)
        for key, model in loaded["components"].items():
            np.testing.assert_allclose(
                model.predict_proba(X_test),
                bundle["components"][key].predict_proba(X_test),
            )
