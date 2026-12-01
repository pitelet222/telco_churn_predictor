"""
Tests for src/risk_bands.py — risk bands from out-of-fold score quantiles.
"""

import numpy as np
import pytest

from src.risk_bands import (
    RISK_BAND_LABELS,
    RISK_BAND_QUANTILES,
    assign_risk_level,
    compute_risk_bands,
    legacy_risk_level,
)


@pytest.fixture(scope="module")
def scores_and_labels():
    rng = np.random.default_rng(0)
    proba = rng.beta(1.2, 3.0, size=5000)
    y = (rng.random(5000) < proba).astype(int)  # well-calibrated synthetic labels
    return proba, y


class TestComputeRiskBands:
    def test_cutoffs_are_oof_quantiles(self, scores_and_labels):
        proba, _ = scores_and_labels
        bands = compute_risk_bands(proba)
        np.testing.assert_allclose(bands["cutoffs"], np.quantile(proba, RISK_BAND_QUANTILES))
        np.testing.assert_allclose(bands["oof_score_deciles"], np.quantile(proba, np.linspace(0.1, 0.9, 9)))
        assert bands["labels"] == list(RISK_BAND_LABELS)
        assert bands["n_oof"] == len(proba)

    def test_band_shares_match_quantiles(self, scores_and_labels):
        proba, y = scores_and_labels
        summary = compute_risk_bands(proba, y)["oof_band_summary"]
        shares = [summary[label]["share"] for label in RISK_BAND_LABELS]
        np.testing.assert_allclose(shares, [0.50, 0.25, 0.15, 0.10], atol=0.002)

    def test_observed_churn_increases_by_band(self, scores_and_labels):
        proba, y = scores_and_labels
        summary = compute_risk_bands(proba, y)["oof_band_summary"]
        rates = [summary[label]["observed_churn_rate"] for label in RISK_BAND_LABELS]
        assert rates == sorted(rates)

    def test_is_json_serialisable(self, scores_and_labels):
        import json

        proba, y = scores_and_labels
        json.dumps(compute_risk_bands(proba, y))

    @pytest.mark.parametrize("kwargs", [
        {"quantiles": (0.5, 0.4, 0.9)},
        {"quantiles": (0.0, 0.5, 0.9)},
        {"quantiles": (0.5, 0.9)},  # labels/quantiles length mismatch
    ])
    def test_rejects_bad_quantiles(self, kwargs):
        with pytest.raises(ValueError):
            compute_risk_bands(np.linspace(0, 1, 50), **kwargs)

    def test_rejects_mismatched_labels(self):
        with pytest.raises(ValueError):
            compute_risk_bands(np.linspace(0, 1, 50), y=np.zeros(10))


class TestAssignRiskLevel:
    def test_every_training_score_gets_its_band(self, scores_and_labels):
        proba, _ = scores_and_labels
        bands = compute_risk_bands(proba)
        levels = [assign_risk_level(p, bands) for p in proba[:500]]
        cut = bands["cutoffs"]
        expected = [RISK_BAND_LABELS[int(np.sum(p >= np.array(cut)))] for p in proba[:500]]
        assert levels == expected

    def test_extremes(self):
        bands = {"labels": list(RISK_BAND_LABELS), "cutoffs": [0.1, 0.3, 0.6]}
        assert assign_risk_level(0.0, bands) == "Low"
        assert assign_risk_level(1.0, bands) == "Very High"

    def test_rejects_inconsistent_metadata(self):
        with pytest.raises(ValueError):
            assign_risk_level(0.5, {"labels": ["Low", "High"], "cutoffs": [0.2, 0.4]})


def test_legacy_rule_is_threshold_multiples():
    assert [legacy_risk_level(p, 0.2) for p in (0.05, 0.15, 0.25, 0.35)] == [
        "Low", "Medium", "High", "Very High",
    ]
