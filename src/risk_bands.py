"""
Risk bands from out-of-fold (OOF) score quantiles.

The served output has two separate signals:

* ``risk_level`` is a *relative* band: where the customer's score sits in the
  distribution of out-of-fold ensemble scores on the training set. With the
  default quantiles, "Very High" means the top 10% of scores, "High" the next
  15%, "Medium" the next 25% and "Low" the bottom half.
* ``retention_flag`` is the *decision*: ``score >= decision_threshold``, the
  cost-optimal cutoff (see src/train.py). The bands do not move the cutoff.

``compute_risk_bands`` runs at training time and its result is stored in
``model_metadata.json`` under ``risk_bands``; ``assign_risk_level`` runs at
serving time.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

RISK_BAND_LABELS: tuple[str, ...] = ("Low", "Medium", "High", "Very High")
# Upper quantile of each band except the last: Low < q50 <= Medium < q75 <= High < q90 <= Very High
RISK_BAND_QUANTILES: tuple[float, ...] = (0.50, 0.75, 0.90)


def compute_risk_bands(
    oof_proba: np.ndarray,
    y: Sequence[int] | np.ndarray | None = None,
    quantiles: Sequence[float] = RISK_BAND_QUANTILES,
    labels: Sequence[str] = RISK_BAND_LABELS,
) -> dict[str, Any]:
    """Band cutoffs at quantiles of the out-of-fold ensemble scores.

    Parameters
    ----------
    oof_proba : OOF ensemble P(churn) for every training row.
    y         : training labels; when given, each band's share of rows and
                observed OOF churn rate are reported (a sanity check that the
                bands are ordered by actual churn, not only by score).
    quantiles : increasing quantiles in (0, 1); one fewer than ``labels``.
    labels    : band names, lowest risk first.

    Returns
    -------
    dict stored as ``model_metadata.json["risk_bands"]``.
    """
    proba = np.asarray(oof_proba, dtype=float)
    q = np.asarray(quantiles, dtype=float)
    if proba.ndim != 1 or proba.size == 0:
        raise ValueError("oof_proba must be a non-empty 1-D array")
    if len(labels) != len(q) + 1:
        raise ValueError("labels must have exactly one more entry than quantiles")
    if not (np.all(np.diff(q) > 0) and q[0] > 0 and q[-1] < 1):
        raise ValueError("quantiles must be strictly increasing and inside (0, 1)")

    cutoffs = np.quantile(proba, q)
    deciles = np.quantile(proba, np.linspace(0.1, 0.9, 9))
    bands: dict[str, Any] = {
        "method": "quantiles of out-of-fold ensemble scores on the training set",
        "labels": list(labels),
        "quantiles": [float(x) for x in q],
        "cutoffs": [float(x) for x in cutoffs],
        "oof_score_deciles": [float(x) for x in deciles],
        "n_oof": int(proba.size),
    }

    if y is not None:
        y_arr = np.asarray(y, dtype=float)
        if y_arr.shape != proba.shape:
            raise ValueError("y must have the same length as oof_proba")
        idx = band_index(proba, bands["cutoffs"])
        summary = {}
        for i, label in enumerate(labels):
            mask = idx == i
            summary[label] = {
                "share": float(mask.mean()),
                "observed_churn_rate": float(y_arr[mask].mean()) if mask.any() else None,
            }
        bands["oof_band_summary"] = summary
    return bands


def band_index(proba: float | np.ndarray, cutoffs: Sequence[float]) -> np.ndarray:
    """Index of the band each score falls in (a score equal to a cutoff goes up)."""
    return np.searchsorted(np.asarray(cutoffs, dtype=float), np.asarray(proba, dtype=float), side="right")


def assign_risk_level(proba: float, risk_bands: dict[str, Any]) -> str:
    """Band label for one served probability, using metadata ``risk_bands``."""
    labels = risk_bands["labels"]
    cutoffs = risk_bands["cutoffs"]
    if len(labels) != len(cutoffs) + 1:
        raise ValueError("risk_bands: labels must have exactly one more entry than cutoffs")
    return labels[int(band_index(proba, cutoffs))]


def legacy_risk_level(proba: float, threshold: float) -> str:
    """Pre-OOF-band rule (multiples of the decision threshold).

    Only used for model_metadata.json files written before ``risk_bands``
    existed; retrain to replace it.
    """
    if proba < threshold * 0.5:
        return "Low"
    if proba < threshold:
        return "Medium"
    if proba < threshold * 1.5:
        return "High"
    return "Very High"
