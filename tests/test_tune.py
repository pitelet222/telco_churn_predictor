"""
Tests for src/tune.py — Optuna-based hyperparameter search.

Covers:
    - SEARCH_SPACES: defined for every ensemble component
    - select_tuned_params: repeated-CV re-scoring and the 1-SE adoption rule
    - tune_model: returns the expected result schema and a valid search
    - tune_all / save_results: end-to-end on a small synthetic dataset

Uses tiny n_trials/cv_folds and a small synthetic dataset throughout, since
this is a search procedure rather than a fixed computation — the goal is to
verify wiring and output shape, not search quality.
"""

import json

import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.train import ENSEMBLE_COMPONENTS, MODEL_CONFIGS
from src.tune import (
    SEARCH_SPACES,
    save_results,
    select_tuned_params,
    tune_all,
    tune_model,
)


@pytest.fixture(scope="module")
def small_train_data():
    """Small synthetic dataset, just enough for a 2-fold CV search."""
    X, y = make_classification(
        n_samples=120,
        n_features=8,
        n_informative=4,
        weights=[0.7, 0.3],
        random_state=42,
    )
    X = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(8)])
    y = pd.Series(y)
    return X, y


# ═══════════════════════════════════════════════════════════════════════════
#  SEARCH SPACE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestSearchSpaces:
    """SEARCH_SPACES must cover every model used in the ensemble."""

    def test_covers_all_ensemble_components(self):
        assert set(ENSEMBLE_COMPONENTS).issubset(SEARCH_SPACES.keys())

    def test_each_entry_is_a_space_fn_for_a_configured_model(self):
        for name, space_fn in SEARCH_SPACES.items():
            assert callable(space_fn)
            assert name in MODEL_CONFIGS

    def test_lr_uses_deployed_solver_and_no_deprecated_penalty(self):
        """Tuning starts from MODEL_CONFIGS, so the solver matches training."""
        _, params = MODEL_CONFIGS["Logistic Regression"]
        assert params["solver"] == "liblinear"
        assert "penalty" not in params


# ═══════════════════════════════════════════════════════════════════════════
#  select_tuned_params TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestSelectTunedParams:
    """Defaults vs tuned on fresh repeated CV, adopted only if gain > 1 SE."""

    def test_identical_params_are_not_adopted(self, small_train_data):
        X, y = small_train_data
        res = select_tuned_params("Logistic Regression", X, y, {}, cv_folds=2, n_repeats=2)
        assert res["adopt"] is False
        assert res["gain_mean"] == pytest.approx(0.0)
        assert res["baseline"]["n_folds"] == 4
        assert "kept defaults" in res["rationale"]

    def test_reports_mean_and_sd_for_both(self, small_train_data):
        X, y = small_train_data
        res = select_tuned_params(
            "Logistic Regression", X, y, {"C": 0.01}, cv_folds=2, n_repeats=2,
        )
        for key in ("baseline_all_metrics", "candidate_all_metrics"):
            assert set(res[key]) == {"roc_auc", "pr_auc", "brier"}
            assert {"mean", "sd"} <= set(res[key]["pr_auc"])
        assert res["metric"] == "pr_auc"
        assert "RepeatedStratifiedKFold" in res["cv"]

    def test_clearly_worse_params_are_rejected(self, small_train_data):
        X, y = small_train_data
        res = select_tuned_params(
            "Logistic Regression", X, y, {"C": 1e-6, "l1_ratio": 1.0}, cv_folds=2, n_repeats=2,
        )
        assert res["adopt"] is False


# ═══════════════════════════════════════════════════════════════════════════
#  tune_model TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestTuneModel:
    """Tests for tune_model()."""

    @pytest.fixture(scope="class")
    def lr_result(self, small_train_data):
        X, y = small_train_data
        return tune_model("Logistic Regression", X, y, n_trials=2, cv_folds=2, n_repeats=2)

    def test_returns_expected_keys(self, lr_result):
        expected = {
            "model", "n_trials", "cv_folds", "search_cv", "search_cv_pr_auc",
            "baseline_params", "tuned_overrides", "best_params", "selection", "adopt",
            "elapsed_seconds",
        }
        assert set(lr_result.keys()) == expected

    def test_model_name_matches(self, lr_result):
        assert lr_result["model"] == "Logistic Regression"

    def test_scores_in_valid_range(self, lr_result):
        assert 0.0 <= lr_result["search_cv_pr_auc"] <= 1.0
        sel = lr_result["selection"]
        assert 0.0 <= sel["baseline"]["mean"] <= 1.0
        assert 0.0 <= sel["candidate"]["mean"] <= 1.0

    def test_best_params_are_defaults_plus_tuned_overrides(self, lr_result):
        params = lr_result["best_params"]
        assert lr_result["baseline_params"] == MODEL_CONFIGS["Logistic Regression"][1]
        assert params == {**lr_result["baseline_params"], **lr_result["tuned_overrides"]}
        assert params["solver"] == "liblinear"
        assert params["l1_ratio"] in {0.0, 1.0}
        assert "penalty" not in params

    def test_adopt_follows_one_se_rule(self, lr_result):
        sel = lr_result["selection"]
        assert lr_result["adopt"] == sel["adopt"]
        assert sel["adopt"] == (sel["gain_mean"] > 0 and sel["gain_mean"] > sel["gain_se"])

    def test_selection_uses_different_folds_than_search(self, lr_result):
        assert "random_state=42" in lr_result["search_cv"]
        assert "random_state=43" in lr_result["selection"]["cv"]


# ═══════════════════════════════════════════════════════════════════════════
#  tune_all / save_results TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestTuneAllAndSaveResults:
    """End-to-end: tune every ensemble component and persist the report."""

    @pytest.fixture(scope="class")
    def all_results(self, small_train_data):
        X, y = small_train_data
        return tune_all(X, y, n_trials=2, cv_folds=2, names=ENSEMBLE_COMPONENTS, n_repeats=1)

    def test_one_result_per_component(self, all_results):
        assert set(all_results.keys()) == set(ENSEMBLE_COMPONENTS)

    def test_save_results_writes_valid_json(self, all_results, tmp_path):
        path = save_results(all_results, output_dir=tmp_path)
        assert path.exists()
        with open(path) as f:
            loaded = json.load(f)
        assert set(loaded.keys()) == set(ENSEMBLE_COMPONENTS)
