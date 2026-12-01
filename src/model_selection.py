"""
Train-only model comparison with repeated stratified k-fold CV.

Everything here runs on the *training* split only; the test set is scored
once, for reporting, in src/train.py.

A single 5-fold CV score is noisy (fold SD of ~0.01 PR-AUC on this data),
so candidates are compared on ``RepeatedStratifiedKFold`` (5 folds x 3
repeats by default) and reported as mean +/- SD. Two candidates scored on
the *same* folds are compared with the paired per-fold difference: a
candidate is preferred only if its mean gain exceeds ``min_se`` standard
errors of that difference (``adopt_if_gain_exceeds_se``).

Fold scores from repeated CV are positively correlated (folds share most of
their training rows), so the naive SE used here is somewhat optimistic; the
1-SE rule is a guard against chasing noise, not a significance test.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

DEFAULT_N_SPLITS = 5
DEFAULT_N_REPEATS = 3

# Metrics computed on every validation fold: name -> fn(y_true, proba).
FOLD_METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "roc_auc": roc_auc_score,
    "pr_auc": average_precision_score,
    "brier": brier_score_loss,
}


def repeated_cv(
    n_splits: int = DEFAULT_N_SPLITS,
    n_repeats: int = DEFAULT_N_REPEATS,
    random_state: int = 42,
) -> RepeatedStratifiedKFold:
    """The repeated stratified splitter used for every train-only comparison."""
    return RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state,
    )


def summarize_scores(scores: Sequence[float]) -> dict[str, Any]:
    """Mean, sample SD (ddof=1), SE of the mean and the number of folds."""
    arr = np.asarray(scores, dtype=float)
    if arr.size == 0:
        raise ValueError("no scores to summarize")
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        "mean": float(arr.mean()),
        "sd": sd,
        "se": sd / np.sqrt(arr.size),
        "n_folds": int(arr.size),
    }


def adopt_if_gain_exceeds_se(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    min_se: float = 1.0,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Paired comparison of two candidates scored on the same CV folds.

    ``gain`` is candidate - baseline per fold (sign flipped when lower is
    better). The candidate is adopted only when ``mean(gain) > min_se *
    SE(gain)`` *and* the mean gain is positive.
    """
    base = np.asarray(baseline_scores, dtype=float)
    cand = np.asarray(candidate_scores, dtype=float)
    if base.shape != cand.shape:
        raise ValueError("baseline and candidate must be scored on the same folds")
    diff = cand - base if higher_is_better else base - cand
    gain = summarize_scores(diff)
    adopt = bool(gain["mean"] > 0 and gain["mean"] > min_se * gain["se"])
    return {
        "baseline": summarize_scores(base),
        "candidate": summarize_scores(cand),
        "gain_mean": gain["mean"],
        "gain_sd": gain["sd"],
        "gain_se": gain["se"],
        "gain_in_se": _ratio(gain["mean"], gain["se"]),
        "min_se": min_se,
        "adopt": adopt,
    }


def _ratio(num: float, den: float) -> float | None:
    """num / den, or None when the SE is 0 (identical scores on every fold)."""
    return num / den if den > 0 else None


def _splits(cv: Any, X: pd.DataFrame, y: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(cv.split(X, y))


def cv_fold_scores(
    estimator_factory: Callable[[], Any] | Sequence[Callable[[], Any]],
    X: pd.DataFrame,
    y: pd.Series,
    cv: Any,
) -> dict[str, list[float]]:
    """Per-fold ROC-AUC, PR-AUC and Brier of one model or a soft-voting average.

    ``estimator_factory`` builds a fresh unfitted estimator; pass a list of
    factories to score the equal-weight average of their P(churn), i.e. the
    served soft-voting ensemble. Every member is refit on each training fold.
    The same ``cv`` object (with a fixed ``random_state``) yields the same
    folds on every call, which is what makes paired comparisons valid.
    """
    factories = (
        list(estimator_factory)
        if isinstance(estimator_factory, (list, tuple))
        else [estimator_factory]
    )
    X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    y_s = y if isinstance(y, pd.Series) else pd.Series(y)
    out: dict[str, list[float]] = {name: [] for name in FOLD_METRICS}
    for train_idx, val_idx in _splits(cv, X_df, y_s):
        X_tr, X_val = X_df.iloc[train_idx], X_df.iloc[val_idx]
        y_tr, y_val = y_s.iloc[train_idx], y_s.iloc[val_idx]
        probas = []
        for make in factories:
            model = make()
            model.fit(X_tr, y_tr)
            probas.append(model.predict_proba(X_val)[:, 1])
        proba = np.mean(probas, axis=0)
        for name, fn in FOLD_METRICS.items():
            out[name].append(float(fn(y_val, proba)))
    return out


def factory_from_config(cls: type, params: dict[str, Any]) -> Callable[[], Any]:
    """Zero-arg factory for ``cls(**params)`` (a fresh estimator per fold)."""
    return lambda: cls(**params)


def summarize_fold_scores(fold_scores: dict[str, list[float]]) -> dict[str, dict[str, Any]]:
    """``summarize_scores`` for every metric in a ``cv_fold_scores`` result."""
    return {metric: summarize_scores(vals) for metric, vals in fold_scores.items()}
