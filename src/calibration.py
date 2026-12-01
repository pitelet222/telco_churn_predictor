"""
Post-averaging calibration of the soft-voting ensemble.

The ensemble serves the plain average of its components' P(churn). Whether
that average needs recalibrating is decided on *out-of-fold training*
predictions, never on the test set:

1. ``reliability_report`` (src/evaluate.py) gives the OOF reliability table,
   ECE and Brier score.
2. If the OOF ECE is within ``ECE_TOLERANCE`` the ensemble is served
   uncalibrated (no extra moving part).
3. Otherwise a Platt calibrator (logistic regression on the logit of the
   averaged probability) is cross-fitted on the OOF predictions. It is
   adopted only if it lowers the cross-fitted OOF Brier score; then a single
   calibrator is refit on all OOF predictions and applied *after* averaging,
   at training-time evaluation and at serving time.

Platt scaling is monotone, so ranking metrics (ROC-AUC, PR-AUC, gains) and
the set of customers above a threshold chosen on the same scale do not
change; only the probability values do.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from src.evaluate import reliability_report

# Above this OOF expected calibration error (absolute probability units)
# a post-averaging calibrator is considered.
ECE_TOLERANCE = 0.02

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """Monotone 1-D logistic recalibration of a probability score."""

    def __init__(self) -> None:
        self.coef_: float | None = None
        self.intercept_: float | None = None

    def fit(self, proba: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(_logit(proba).reshape(-1, 1), np.asarray(y).astype(int))
        self.coef_ = float(lr.coef_[0, 0])
        self.intercept_ = float(lr.intercept_[0])
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("PlattCalibrator is not fitted")
        z = self.coef_ * _logit(proba) + self.intercept_
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> dict[str, float | None]:
        return {"method": "platt", "coef": self.coef_, "intercept": self.intercept_}


def apply_calibration(proba: np.ndarray | float, calibration: dict[str, Any] | None) -> np.ndarray:
    """Map averaged ensemble probabilities through the stored calibrator.

    ``calibration`` is ``model_metadata.json["calibration"]``. When it is
    missing or ``applied`` is false the input is returned unchanged, so
    metadata written before calibration existed keeps working.
    """
    p = np.asarray(proba, dtype=float)
    if not calibration or not calibration.get("applied"):
        return p
    params = calibration.get("params") or {}
    if params.get("method") != "platt":
        raise ValueError(f"unknown calibration method {params.get('method')!r}")
    z = float(params["coef"]) * _logit(p) + float(params["intercept"])
    return 1.0 / (1.0 + np.exp(-z))


def cross_fitted_calibration(
    y: np.ndarray,
    proba: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Platt-calibrated scores where each row's calibrator never saw that row."""
    y_arr = np.asarray(y).astype(int)
    p_arr = np.asarray(proba, dtype=float)
    out = np.empty_like(p_arr)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for fit_idx, held_idx in cv.split(p_arr.reshape(-1, 1), y_arr):
        cal = PlattCalibrator().fit(p_arr[fit_idx], y_arr[fit_idx])
        out[held_idx] = cal.transform(p_arr[held_idx])
    return out


def assess_calibration(
    y: np.ndarray,
    oof_proba: np.ndarray,
    ece_tolerance: float = ECE_TOLERANCE,
    n_bins: int = 10,
    random_state: int = 42,
) -> tuple[dict[str, Any], PlattCalibrator | None]:
    """Decide whether the averaged ensemble needs a post-averaging calibrator.

    Returns ``(report, calibrator)``; ``calibrator`` is ``None`` unless
    ``report["applied"]`` is True, in which case it is fitted on all OOF
    predictions.
    """
    y_arr = np.asarray(y).astype(int)
    p_arr = np.asarray(oof_proba, dtype=float)
    uncal = reliability_report(y_arr, p_arr, n_bins=n_bins)
    report: dict[str, Any] = {
        "assessed_on": "out-of-fold ensemble predictions on the training set",
        "ece_tolerance": ece_tolerance,
        "oof_uncalibrated": uncal,
        "applied": False,
        "method": None,
    }

    if uncal["ece"] <= ece_tolerance:
        report["reason"] = (
            f"OOF ECE {uncal['ece']:.4f} <= tolerance {ece_tolerance}: "
            "the averaged probabilities are served uncalibrated"
        )
        return report, None

    crossfit = cross_fitted_calibration(y_arr, p_arr, random_state=random_state)
    cal_report = reliability_report(y_arr, crossfit, n_bins=n_bins)
    report["oof_cross_fitted_platt"] = cal_report
    if cal_report["brier"] >= uncal["brier"]:
        report["reason"] = (
            f"OOF ECE {uncal['ece']:.4f} > tolerance {ece_tolerance}, but cross-fitted "
            f"Platt scaling did not lower the OOF Brier score "
            f"({uncal['brier']:.4f} -> {cal_report['brier']:.4f}); served uncalibrated"
        )
        return report, None

    calibrator = PlattCalibrator().fit(p_arr, y_arr)
    report.update({
        "applied": True,
        "method": "platt (post-averaging)",
        "params": calibrator.to_dict(),
        "reason": (
            f"OOF ECE {uncal['ece']:.4f} > tolerance {ece_tolerance} and cross-fitted "
            f"Platt scaling lowers OOF Brier {uncal['brier']:.4f} -> "
            f"{cal_report['brier']:.4f} (ECE -> {cal_report['ece']:.4f})"
        ),
    })
    # Sanity: the refit calibrator's in-sample Brier is reported for reference.
    report["oof_brier_after_refit_in_sample"] = float(
        brier_score_loss(y_arr, calibrator.transform(p_arr))
    )
    return report, calibrator
