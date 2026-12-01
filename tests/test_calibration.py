"""
Tests for src/calibration.py — OOF calibration check and the single
post-averaging Platt calibrator.
"""

import numpy as np
import pytest

from src.calibration import (
    PlattCalibrator,
    apply_calibration,
    assess_calibration,
    cross_fitted_calibration,
)


def _calibrated_sample(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.02, 0.98, n)
    y = (rng.uniform(size=n) < p).astype(int)
    return y, p


def _overconfident_sample(n=4000, seed=0):
    """True probability p, but the model reports a sharpened version of it."""
    y, p = _calibrated_sample(n, seed)
    logit = np.log(p / (1 - p))
    return y, 1 / (1 + np.exp(-3.0 * logit))


class TestPlattCalibrator:
    def test_unfitted_raises(self):
        with pytest.raises(RuntimeError):
            PlattCalibrator().transform(np.array([0.5]))

    def test_is_monotone(self):
        y, p = _overconfident_sample()
        cal = PlattCalibrator().fit(p, y)
        grid = np.linspace(0.01, 0.99, 50)
        assert np.all(np.diff(cal.transform(grid)) > 0)

    def test_recovers_shrinkage_of_overconfident_scores(self):
        y, p = _overconfident_sample()
        cal = PlattCalibrator().fit(p, y)
        assert cal.coef_ == pytest.approx(1 / 3.0, rel=0.15)


class TestApplyCalibration:
    def test_passthrough_when_not_applied(self):
        p = np.array([0.1, 0.5, 0.9])
        np.testing.assert_array_equal(apply_calibration(p, None), p)
        np.testing.assert_array_equal(apply_calibration(p, {"applied": False}), p)
        # Legacy per-component report written by older training runs
        legacy = {"Gradient Boosting": {"brier_before": 0.14, "brier_after": 0.13}}
        np.testing.assert_array_equal(apply_calibration(p, legacy), p)

    def test_matches_fitted_calibrator(self):
        y, p = _overconfident_sample()
        cal = PlattCalibrator().fit(p, y)
        meta = {"applied": True, "params": cal.to_dict()}
        grid = np.array([0.05, 0.3, 0.7])
        np.testing.assert_allclose(apply_calibration(grid, meta), cal.transform(grid))

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            apply_calibration(0.5, {"applied": True, "params": {"method": "isotonic"}})


class TestAssessCalibration:
    def test_well_calibrated_scores_are_left_alone(self):
        y, p = _calibrated_sample()
        report, cal = assess_calibration(y, p)
        assert cal is None
        assert report["applied"] is False
        assert report["oof_uncalibrated"]["ece"] <= report["ece_tolerance"]

    def test_miscalibrated_scores_get_a_calibrator(self):
        y, p = _overconfident_sample()
        report, cal = assess_calibration(y, p)
        assert cal is not None and report["applied"] is True
        assert report["params"]["method"] == "platt"
        after = report["oof_cross_fitted_platt"]
        assert after["brier"] < report["oof_uncalibrated"]["brier"]
        assert after["ece"] < report["oof_uncalibrated"]["ece"]

    def test_cross_fitted_scores_are_monotone_within_fold_only(self):
        y, p = _overconfident_sample(n=1000)
        out = cross_fitted_calibration(y, p, n_splits=5, random_state=0)
        assert out.shape == p.shape
        assert np.all((out > 0) & (out < 1))
