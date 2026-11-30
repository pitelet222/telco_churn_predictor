"""
Tests for src/model_selection.py — repeated-CV comparison and the 1-SE rule.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.model_selection import (
    adopt_if_gain_exceeds_se,
    cv_fold_scores,
    factory_from_config,
    repeated_cv,
    summarize_fold_scores,
    summarize_scores,
)


@pytest.fixture(scope="module")
def xy():
    X, y = make_classification(
        n_samples=300, n_features=6, n_informative=4, weights=[0.73], random_state=3,
    )
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(6)]), pd.Series(y)


class TestSummarizeScores:
    def test_mean_sd_se(self):
        s = summarize_scores([1.0, 2.0, 3.0, 4.0])
        assert s["mean"] == pytest.approx(2.5)
        assert s["sd"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
        assert s["se"] == pytest.approx(s["sd"] / 2)
        assert s["n_folds"] == 4

    def test_single_value_has_zero_sd(self):
        assert summarize_scores([0.7])["sd"] == 0.0

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            summarize_scores([])


class TestAdoptIfGainExceedsSe:
    def test_consistent_gain_is_adopted(self):
        base = np.array([0.60, 0.62, 0.61, 0.63, 0.60])
        res = adopt_if_gain_exceeds_se(base, base + np.array([0.02, 0.03, 0.02, 0.025, 0.03]))
        assert res["adopt"] is True
        assert res["gain_mean"] == pytest.approx(0.025)
        assert res["gain_mean"] > res["gain_se"]

    def test_noisy_gain_within_one_se_is_rejected(self):
        base = np.array([0.60, 0.62, 0.61, 0.63, 0.60])
        diff = np.array([0.03, -0.03, 0.02, -0.025, 0.01])  # mean 0.001, SE ~ 0.012
        res = adopt_if_gain_exceeds_se(base, base + diff)
        assert res["adopt"] is False
        assert abs(res["gain_mean"]) < res["gain_se"]

    def test_negative_gain_is_rejected(self):
        base = np.array([0.6, 0.6, 0.6])
        assert adopt_if_gain_exceeds_se(base, base - 0.01)["adopt"] is False

    def test_lower_is_better_flips_sign(self):
        base = np.array([0.20, 0.21, 0.19, 0.20])
        res = adopt_if_gain_exceeds_se(base, base - np.array([0.01, 0.012, 0.011, 0.01]),
                                       higher_is_better=False)
        assert res["adopt"] is True and res["gain_mean"] > 0

    def test_identical_scores_are_not_adopted(self):
        base = np.array([0.6, 0.6, 0.6])
        res = adopt_if_gain_exceeds_se(base, base.copy())
        assert res["adopt"] is False
        assert res["gain_in_se"] is None

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            adopt_if_gain_exceeds_se([0.1, 0.2], [0.1])

    def test_min_se_threshold_is_respected(self):
        base = np.zeros(5)
        diff = np.array([0.01, 0.02, 0.0, 0.015, 0.005])
        loose = adopt_if_gain_exceeds_se(base, diff, min_se=1.0)
        strict = adopt_if_gain_exceeds_se(base, diff, min_se=100.0)
        assert loose["adopt"] is True and strict["adopt"] is False


class TestCvFoldScores:
    def test_one_score_per_fold_and_metric(self, xy):
        X, y = xy
        cv = repeated_cv(n_splits=3, n_repeats=2, random_state=0)
        scores = cv_fold_scores(factory_from_config(LogisticRegression, {"max_iter": 500}), X, y, cv)
        assert set(scores) == {"roc_auc", "pr_auc", "brier"}
        assert all(len(v) == 6 for v in scores.values())
        assert all(0 <= s <= 1 for v in scores.values() for s in v)

    def test_same_cv_object_gives_same_folds(self, xy):
        X, y = xy
        cv = repeated_cv(n_splits=3, n_repeats=2, random_state=0)
        f = factory_from_config(LogisticRegression, {"max_iter": 500})
        assert cv_fold_scores(f, X, y, cv) == cv_fold_scores(f, X, y, cv)

    def test_matches_manual_fold_loop(self, xy):
        X, y = xy
        cv = repeated_cv(n_splits=3, n_repeats=1, random_state=1)
        scores = cv_fold_scores(factory_from_config(LogisticRegression, {"max_iter": 500}), X, y, cv)
        manual = []
        for tr, va in cv.split(X, y):
            m = LogisticRegression(max_iter=500).fit(X.iloc[tr], y.iloc[tr])
            manual.append(average_precision_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
        np.testing.assert_allclose(scores["pr_auc"], manual)

    def test_list_of_factories_scores_the_average(self, xy):
        """Ensemble of a model with a constant predictor = shifted average."""
        X, y = xy
        cv = repeated_cv(n_splits=3, n_repeats=1, random_state=1)
        lr = factory_from_config(LogisticRegression, {"max_iter": 500})
        dummy = factory_from_config(DummyClassifier, {"strategy": "prior"})
        single = cv_fold_scores(lr, X, y, cv)
        ens = cv_fold_scores([lr, dummy], X, y, cv)
        # Averaging with a per-fold constant is monotone: ranking metrics equal.
        np.testing.assert_allclose(ens["roc_auc"], single["roc_auc"])
        assert ens["brier"] != single["brier"]

    def test_summarize_fold_scores(self, xy):
        X, y = xy
        cv = repeated_cv(n_splits=3, n_repeats=2, random_state=0)
        scores = cv_fold_scores(factory_from_config(LogisticRegression, {"max_iter": 500}), X, y, cv)
        summary = summarize_fold_scores(scores)
        assert summary["pr_auc"]["n_folds"] == 6
        assert summary["roc_auc"]["mean"] == pytest.approx(np.mean(scores["roc_auc"]))
