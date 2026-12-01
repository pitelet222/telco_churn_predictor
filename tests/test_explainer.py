"""
Tests for app/explainer.py — SHAP for the served ensemble, in probability units.

The numpy-only parts (logistic rescale, weights, background file) run
everywhere. Tests that need shap (tree components, end-to-end additivity)
are skipped where shap cannot be imported, e.g. on Windows hosts where
Application Control blocks its native extension; run them in Docker.
"""

import itertools
import math
import time

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from app.churn_service import (
    FEATURE_COLUMNS,
    _load_background,
    get_ensemble_weights,
    predict_churn,
)
from app.explainer import (
    logistic_probability_shap,
    sample_background,
    split_pipeline,
)


@pytest.fixture(scope="module")
def small_logistic():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    y = (X @ np.array([1.5, -1.0, 0.5, 0.0, 2.0]) + rng.normal(size=400) > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    return model, X[:30], X[30:35]


def _exact_interventional_shap(f, x, background):
    """Brute-force interventional Shapley values of f at x (small M only)."""
    m = x.shape[0]
    phi = np.zeros(m)

    def value(subset):
        data = background.copy()
        data[:, list(subset)] = x[list(subset)]
        return f(data).mean()

    for i in range(m):
        others = [j for j in range(m) if j != i]
        for k in range(m):
            for s in itertools.combinations(others, k):
                weight = math.factorial(k) * math.factorial(m - k - 1) / math.factorial(m)
                phi[i] += weight * (value(s + (i,)) - value(s))
    return phi


class TestLogisticProbabilityShap:
    def test_additive_to_predicted_probability(self, small_logistic):
        model, background, X = small_logistic
        base, values = logistic_probability_shap(model, X, background)
        np.testing.assert_allclose(base + values.sum(1), model.predict_proba(X)[:, 1], atol=1e-10)
        assert base == pytest.approx(model.predict_proba(background)[:, 1].mean())

    def test_deterministic(self, small_logistic):
        model, background, X = small_logistic
        _, first = logistic_probability_shap(model, X, background)
        _, second = logistic_probability_shap(model, X, background)
        np.testing.assert_array_equal(first, second)

    def test_close_to_exact_shapley(self, small_logistic):
        model, background, X = small_logistic
        _, values = logistic_probability_shap(model, X, background)
        f = lambda A: model.predict_proba(A)[:, 1]
        for i in range(len(X)):
            exact = _exact_interventional_shap(f, X[i], background)
            np.testing.assert_allclose(values[i], exact, atol=0.01)
            assert np.argmax(np.abs(values[i])) == np.argmax(np.abs(exact))

    def test_handles_point_equal_to_background(self, small_logistic):
        model, background, _ = small_logistic
        _, values = logistic_probability_shap(model, background[:1], background[:1])
        np.testing.assert_allclose(values, 0.0, atol=1e-12)


class TestEnsembleWeightsAndBackground:
    def test_weights_cover_components_and_sum_to_one(self):
        weights = get_ensemble_weights()
        assert set(weights) == {"lr", "gb", "cat"}
        assert sum(weights.values()) == pytest.approx(1.0)

    def test_background_matches_features(self):
        background = _load_background()
        assert list(background.columns) == FEATURE_COLUMNS
        assert 50 <= len(background) <= 500
        assert not background.isna().any().any()

    def test_background_is_unscaled(self):
        """The bundle stores raw feature rows; pipelines do their own scaling."""
        background = _load_background()
        assert background["tenure"].max() > 10
        assert set(background["gender"].unique()) <= {0, 1}

    def test_split_pipeline(self):
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        lr = LogisticRegression()
        steps, est = split_pipeline(Pipeline([("scaler", StandardScaler()), ("clf", lr)]))
        assert len(steps) == 1 and isinstance(steps[0], StandardScaler) and est is lr
        assert split_pipeline(lr) == ([], lr)

    def test_sample_background_is_deterministic(self):
        df = pd.DataFrame(np.arange(1000).reshape(500, 2), columns=["a", "b"])
        pd.testing.assert_frame_equal(sample_background(df, 50, 1), sample_background(df, 50, 1))
        assert len(sample_background(df, 1000)) == 500


# ── Tests that need shap (run in Docker where its DLL is blocked) ───────────


@pytest.fixture(scope="module")
def shap_explainer():
    pytest.importorskip("shap")
    from app.churn_service import get_explainer

    return get_explainer()


@pytest.mark.parametrize("profile", ["high_risk_customer", "low_risk_customer", "minimal_customer"])
def test_shap_sums_to_served_probability(shap_explainer, profile, request):
    from app.churn_service import explain_customer

    customer = request.getfixturevalue(profile)
    explanation = explain_customer(customer)
    served = predict_churn(customer)["churn_probability"]  # rounded to 4 dp

    assert explanation.values.shape == (len(FEATURE_COLUMNS),)
    assert explanation.probability == pytest.approx(served, abs=1e-4)
    assert explanation.base_value + explanation.values.sum() == pytest.approx(served, abs=0.01)


def test_base_value_is_mean_ensemble_probability(shap_explainer):
    from app.churn_service import get_bundle

    models = get_bundle()["components"]
    background = _load_background()
    weights = get_ensemble_weights()
    mean_p = sum(w * models[k].predict_proba(background)[:, 1].mean() for k, w in weights.items())
    explanation = shap_explainer.explain(background.iloc[:1])[0]
    assert explanation.base_value == pytest.approx(mean_p, abs=1e-6)


def test_predict_uses_shap_with_percentage_points(shap_explainer, high_risk_customer):
    result = predict_churn(high_risk_customer)
    assert result["risk_source"] == "shap"
    assert result["risk_factors"]
    assert all("percentage points" in f for f in result["risk_factors"])


def test_explanation_is_fast_enough_for_a_request(shap_explainer, high_risk_customer):
    from app.churn_service import explain_customer

    explain_customer(high_risk_customer)  # warm-up
    start = time.perf_counter()
    for _ in range(5):
        explain_customer(high_risk_customer)
    per_call = (time.perf_counter() - start) / 5
    assert per_call < 0.3, f"SHAP explanation took {per_call * 1000:.0f} ms"
