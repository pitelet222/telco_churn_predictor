"""
Model evaluation utilities for Telco Churn.

Provides functions to compute classification metrics, generate comparison
tables, and print formatted reports. Used by both the training pipeline
(src/train.py) and the notebooks.

With a churn rate of ~26.5%, accuracy is a misleading headline metric (a
trivial "nobody churns" classifier already scores ~73.5%). PR-AUC (average
precision) is reported alongside ROC-AUC because it is more informative for
an imbalanced positive class, and calibration (Brier score) matters because
predicted probabilities are consumed directly by the API and the LLM advisor.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ── Single-model evaluation ─────────────────────────────────────────────────

def evaluate_model(
    model: Any,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute standard classification metrics for a fitted model.

    Parameters
    ----------
    model : fitted sklearn-compatible estimator
    X_test : test features (already scaled)
    y_test : true labels
    threshold : decision threshold for converting probabilities to classes

    Returns
    -------
    dict with keys: Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC, Brier
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_test, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_test, y_proba)),
        "PR-AUC": float(average_precision_score(y_test, y_proba)),
        "Brier": float(brier_score_loss(y_test, y_proba)),
    }


def get_confusion_matrix(
    model: Any,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """Return the confusion matrix for a fitted model."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    return confusion_matrix(y_test, y_pred)


def get_classification_report(
    model: Any,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    threshold: float = 0.5,
) -> str:
    """Return sklearn's classification report as a string."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    return str(classification_report(y_test, y_pred, target_names=["Not Churned", "Churned"], output_dict=False))


def get_roc_curve(
    model: Any,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (fpr, tpr, thresholds) for plotting the ROC curve."""
    y_proba = model.predict_proba(X_test)[:, 1]
    return roc_curve(y_test, y_proba)


def get_pr_curve(
    model: Any,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (precision, recall, thresholds) for plotting the PR curve.

    More informative than the ROC curve here because the positive class
    (Churn=1) is the minority class (~26.5%).
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    return precision_recall_curve(y_test, y_proba)


def get_calibration_curve(
    model: Any,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (prob_true, prob_pred) reliability points for a calibration plot.

    Compare against the diagonal y=x: points below it mean the model is
    over-confident (predicted probability higher than the observed
    frequency), which is common for tree-based models like Gradient
    Boosting / CatBoost.
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    return calibration_curve(y_test, y_proba, n_bins=n_bins)


def find_optimal_threshold(
    y_test: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
) -> dict[str, float]:
    """Find the decision threshold that minimizes business cost.

    A false negative (missed churner) is assumed to be more expensive than
    a false positive (an unnecessary retention offer): industry estimates
    place the cost of acquiring a new customer at 5-25x the cost of
    retaining an existing one, so ``cost_fn`` defaults to the conservative
    low end of that range (5x ``cost_fp``).

    Choose the threshold on data that is *not* used to report final
    performance (in the training pipeline: out-of-fold predictions on the
    training set), otherwise the reported precision/recall/cost are
    optimistically biased.

    Parameters
    ----------
    y_test : true labels (of the selection set; the name is historical)
    y_proba : predicted probabilities of the positive class
    cost_fn : relative cost of a false negative
    cost_fp : relative cost of a false positive

    Returns
    -------
    dict with keys: threshold, total_cost, precision, recall, f1
    """
    thresholds = np.linspace(0.01, 0.99, 99)
    best: dict[str, float] | None = None

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        _tn, fp, fn, _tp = confusion_matrix(y_test, y_pred).ravel()
        total_cost = cost_fn * fn + cost_fp * fp

        if best is None or total_cost < best["total_cost"]:
            best = {
                "threshold": float(t),
                "total_cost": float(total_cost),
                "precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            }

    assert best is not None
    return best


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: pd.Series | np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap confidence interval for ``metric_fn(y_true, y_score)``.

    Rows are resampled with replacement ``n_boot`` times. Resamples that
    contain a single class are skipped (ROC-AUC / PR-AUC are undefined
    there), so ``n_boot_used`` can be slightly below ``n_boot`` on tiny sets.

    Returns
    -------
    dict with keys: estimate (on the full sample), ci_low, ci_high,
    ci_level, n_boot_used
    """
    y_arr = np.asarray(y_true)
    s_arr = np.asarray(y_score)
    if len(y_arr) != len(s_arr):
        raise ValueError("y_true and y_score must have the same length")

    rng = np.random.default_rng(random_state)
    n = len(y_arr)
    stats: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = y_arr[idx]
        if y_b.min() == y_b.max():
            continue
        stats.append(float(metric_fn(y_b, s_arr[idx])))

    if not stats:
        raise ValueError("every bootstrap resample contained a single class")

    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {
        "estimate": float(metric_fn(y_arr, s_arr)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci_level": 1 - alpha,
        "n_boot_used": len(stats),
    }


def evaluate_at_threshold(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
    n_boot: int = 1000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Score probabilities at a *fixed*, previously chosen threshold.

    Intended for the held-out test set: the threshold must have been
    selected elsewhere (out-of-fold training predictions), so these numbers
    are an unbiased estimate of deployed performance. Cost is reported both
    as a total and per customer (``cost_per_customer``, comparable across
    set sizes), each with a percentile bootstrap CI.

    Returns
    -------
    dict with keys: threshold, n, accuracy, precision, recall, f1,
    total_cost, cost_per_customer, tn, fp, fn, tp and ``ci`` (bootstrap
    CIs for cost_per_customer, precision, recall, roc_auc, pr_auc and brier)
    """
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(y_proba)
    y_pred = (p_arr >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    total_cost = cost_fn * fn + cost_fp * fp

    def _cost_per_customer(y: np.ndarray, p: np.ndarray) -> float:
        pred = p >= threshold
        return float((cost_fn * np.sum(~pred & (y == 1)) + cost_fp * np.sum(pred & (y == 0))) / len(y))

    def _precision(y: np.ndarray, p: np.ndarray) -> float:
        return float(precision_score(y, (p >= threshold).astype(int), zero_division=0))

    def _recall(y: np.ndarray, p: np.ndarray) -> float:
        return float(recall_score(y, (p >= threshold).astype(int), zero_division=0))

    boot = {"n_boot": n_boot, "random_state": random_state}
    return {
        "threshold": float(threshold),
        "n": len(y_arr),
        "accuracy": float(accuracy_score(y_arr, y_pred)),
        "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_arr, y_pred, zero_division=0)),
        "total_cost": float(total_cost),
        "cost_per_customer": float(total_cost / len(y_arr)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "ci": {
            "cost_per_customer": bootstrap_ci(_cost_per_customer, y_arr, p_arr, **boot),
            "precision": bootstrap_ci(_precision, y_arr, p_arr, **boot),
            "recall": bootstrap_ci(_recall, y_arr, p_arr, **boot),
            "roc_auc": bootstrap_ci(roc_auc_score, y_arr, p_arr, **boot),
            "pr_auc": bootstrap_ci(average_precision_score, y_arr, p_arr, **boot),
            "brier": bootstrap_ci(brier_score_loss, y_arr, p_arr, **boot),
        },
    }


# ── Calibration, naive baselines and gains ──────────────────────────────────

def reliability_report(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Reliability table, expected calibration error (ECE) and Brier score.

    Bins are equal-width on [0, 1]. ``ece`` is the bin-size-weighted mean of
    |observed churn rate - mean predicted probability|; ``mce`` is the
    largest such gap over non-empty bins. ``calibration_in_the_large`` is
    mean(predicted) - mean(observed): positive means over-prediction.

    Returns
    -------
    dict with keys: n, n_bins, brier, ece, mce, mean_predicted,
    observed_rate, calibration_in_the_large, bins (list of dicts with
    bin_low, bin_high, n, mean_predicted, observed_rate)
    """
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(y_proba, dtype=float)
    if len(y_arr) != len(p_arr):
        raise ValueError("y_true and y_proba must have the same length")
    if len(y_arr) == 0:
        raise ValueError("empty input")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Bins are [lo, hi); the last one also takes p == 1.0.
    idx = np.clip(np.digitize(p_arr, edges[1:-1]), 0, n_bins - 1)

    bins: list[dict[str, float]] = []
    ece = 0.0
    mce = 0.0
    n = len(y_arr)
    for b in range(n_bins):
        mask = idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        mean_p = float(p_arr[mask].mean())
        obs = float(y_arr[mask].mean())
        gap = abs(obs - mean_p)
        ece += gap * count / n
        mce = max(mce, gap)
        bins.append({
            "bin_low": float(edges[b]),
            "bin_high": float(edges[b + 1]),
            "n": count,
            "mean_predicted": mean_p,
            "observed_rate": obs,
        })

    return {
        "n": n,
        "n_bins": n_bins,
        "brier": float(brier_score_loss(y_arr, p_arr)),
        "ece": float(ece),
        "mce": float(mce),
        "mean_predicted": float(p_arr.mean()),
        "observed_rate": float(y_arr.mean()),
        "calibration_in_the_large": float(p_arr.mean() - y_arr.mean()),
        "bins": bins,
    }


def expected_calibration_error(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Equal-width-bin ECE (see ``reliability_report``)."""
    return reliability_report(y_true, y_proba, n_bins=n_bins)["ece"]


def gains_table(
    y_true: pd.Series | np.ndarray,
    y_score: np.ndarray,
    fractions: tuple[float, ...] = (0.1, 0.2, 0.3),
) -> list[dict[str, float]]:
    """Cumulative gains / lift when contacting the top-scored fraction.

    Customers are ranked by descending score (stable, so ties keep input
    order) and the top ``ceil(fraction * n)`` are "contacted". For each
    fraction this reports how many churners are reached (``capture_rate``,
    the share of all churners, i.e. recall), the churn rate among the
    contacted (``precision``) and ``lift`` = precision / base churn rate
    (1.0 = no better than contacting at random).
    """
    y_arr = np.asarray(y_true, dtype=float)
    s_arr = np.asarray(y_score, dtype=float)
    if len(y_arr) != len(s_arr):
        raise ValueError("y_true and y_score must have the same length")
    if len(y_arr) == 0:
        raise ValueError("empty input")
    n = len(y_arr)
    total_pos = float(y_arr.sum())
    base_rate = total_pos / n
    order = np.argsort(-s_arr, kind="stable")
    y_sorted = y_arr[order]

    rows = []
    for frac in fractions:
        if not 0 < frac <= 1:
            raise ValueError(f"fraction must be in (0, 1], got {frac}")
        k = int(np.ceil(frac * n))
        captured = float(y_sorted[:k].sum())
        precision = captured / k
        rows.append({
            "fraction": float(frac),
            "n_contacted": k,
            "churners_captured": int(captured),
            "precision": precision,
            "capture_rate": captured / total_pos if total_pos else 0.0,
            "lift": precision / base_rate if base_rate else 0.0,
            "score_cutoff": float(s_arr[order[k - 1]]),
        })
    return rows


# One-hot Contract columns of the processed features. Month-to-month is the
# dropped reference level, so it is "both columns are 0".
_RULE_CONTRACT_COLUMNS = ("Contract_one year", "Contract_two year")


def month_to_month_short_tenure_rule(
    X: pd.DataFrame,
    tenure_months: float = 12,
) -> np.ndarray:
    """Business-rule baseline: flag month-to-month customers with tenure < 12.

    ``X`` must hold the *unscaled* processed features (``tenure`` in months
    and the one-hot ``Contract_*`` columns). Returns a 0/1 array.
    """
    missing = [c for c in (*_RULE_CONTRACT_COLUMNS, "tenure") if c not in X.columns]
    if missing:
        raise KeyError(f"rule baseline needs columns {missing}")
    m2m = (X[list(_RULE_CONTRACT_COLUMNS)].to_numpy() == 0).all(axis=1)
    short = X["tenure"].to_numpy(dtype=float) < tenure_months
    return (m2m & short).astype(int)


def _policy_cost_per_customer(
    y: np.ndarray, contact: np.ndarray, cost_fn: float, cost_fp: float,
) -> float:
    c = np.asarray(contact).astype(bool)
    return float((cost_fn * np.sum(~c & (y == 1)) + cost_fp * np.sum(c & (y == 0))) / len(y))


def evaluate_policy(
    y_true: pd.Series | np.ndarray,
    contact: np.ndarray,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
    n_boot: int = 1000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Score a fixed 0/1 contact policy (who gets a retention offer).

    Reports contact rate, precision, recall and the expected cost per
    customer (``cost_fn`` per missed churner, ``cost_fp`` per unneeded
    offer), the cost with a percentile bootstrap CI.
    """
    y_arr = np.asarray(y_true).astype(int)
    c_arr = np.asarray(contact).astype(int)
    if len(y_arr) != len(c_arr):
        raise ValueError("y_true and contact must have the same length")
    tp = int(np.sum((c_arr == 1) & (y_arr == 1)))
    fp = int(np.sum((c_arr == 1) & (y_arr == 0)))
    fn = int(np.sum((c_arr == 0) & (y_arr == 1)))
    n_contacted = int(c_arr.sum())

    def _cost(y: np.ndarray, c: np.ndarray) -> float:
        return _policy_cost_per_customer(y, c, cost_fn, cost_fp)

    return {
        "n": len(y_arr),
        "contact_rate": n_contacted / len(y_arr),
        "precision": tp / n_contacted if n_contacted else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
        "cost_per_customer": _cost(y_arr, c_arr),
        "ci": {
            "cost_per_customer": bootstrap_ci(
                _cost, y_arr, c_arr, n_boot=n_boot, random_state=random_state,
            ),
        },
    }


def naive_baselines(
    y_true: pd.Series | np.ndarray,
    model_contact: np.ndarray,
    rule_contact: np.ndarray | None = None,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
    n_boot: int = 1000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compare the model's contact policy with naive policies on one set.

    Policies: ``contact_all`` (offer everyone), ``contact_none`` (offer
    nobody) and, when ``rule_contact`` is given, ``m2m_tenure_lt_12``
    (month-to-month contract and tenure < 12 months). Every baseline also
    gets ``cost_saving_vs_baseline`` = baseline cost - model cost per
    customer with a *paired* bootstrap CI (the same resampled customers for
    both policies): a CI entirely above 0 means the model is cheaper.
    """
    y_arr = np.asarray(y_true).astype(int)
    m_arr = np.asarray(model_contact).astype(int)
    policies: dict[str, np.ndarray] = {
        "contact_all": np.ones_like(y_arr),
        "contact_none": np.zeros_like(y_arr),
    }
    if rule_contact is not None:
        policies["m2m_tenure_lt_12"] = np.asarray(rule_contact).astype(int)

    boot = {"n_boot": n_boot, "random_state": random_state}

    def _saving(y: np.ndarray, pair: np.ndarray) -> float:
        # pair[:, 0] = model policy, pair[:, 1] = baseline policy
        return (_policy_cost_per_customer(y, pair[:, 1], cost_fn, cost_fp)
                - _policy_cost_per_customer(y, pair[:, 0], cost_fn, cost_fp))

    out: dict[str, Any] = {
        "cost_false_negative": cost_fn,
        "cost_false_positive": cost_fp,
        "model": evaluate_policy(y_arr, m_arr, cost_fn, cost_fp, **boot),
    }
    for name, contact in policies.items():
        res = evaluate_policy(y_arr, contact, cost_fn, cost_fp, **boot)
        res["cost_saving_vs_baseline"] = bootstrap_ci(
            _saving, y_arr, np.column_stack([m_arr, contact]), **boot,
        )
        out[name] = res
    return out


# ── Bias-variance / regularization diagnostics ──────────────────────────────

def compute_overfitting_gap(
    model: Any,
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Compare train vs. test ROC-AUC / PR-AUC to flag overfitting.

    A large positive gap (train >> test) indicates the model has memorized
    the training data rather than learning generalizable patterns. With
    5-fold stratified CV already in place, this gap is a cheap additional
    signal to track run-over-run.

    Returns
    -------
    dict with keys: train_roc_auc, test_roc_auc, roc_auc_gap,
    train_pr_auc, test_pr_auc, pr_auc_gap
    """
    proba_train = model.predict_proba(X_train)[:, 1]
    proba_test = model.predict_proba(X_test)[:, 1]

    train_roc_auc = roc_auc_score(y_train, proba_train)
    test_roc_auc = roc_auc_score(y_test, proba_test)
    train_pr_auc = average_precision_score(y_train, proba_train)
    test_pr_auc = average_precision_score(y_test, proba_test)

    return {
        "train_roc_auc": float(train_roc_auc),
        "test_roc_auc": float(test_roc_auc),
        "roc_auc_gap": float(train_roc_auc - test_roc_auc),
        "train_pr_auc": float(train_pr_auc),
        "test_pr_auc": float(test_pr_auc),
        "pr_auc_gap": float(train_pr_auc - test_pr_auc),
    }


def l1_feature_selection_report(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    C: float = 1.0,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit an L1-penalized Logistic Regression to report embedded feature selection.

    L1 regularization drives uninformative coefficients to exactly zero,
    giving a quick read on which of the 35 engineered features are
    redundant. This is a diagnostic only — it does not change the deployed
    Logistic Regression, which is L2 by default (see ``MODEL_CONFIGS`` in
    ``src/train.py``).

    Returns
    -------
    dict with keys: C, n_features_total, n_features_selected,
    selected_features, zeroed_features
    """
    # Standardize first (inside a pipeline) so the L1 penalty treats every
    # feature on the same scale; X_train is the unscaled feature frame.
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            l1_ratio=1.0, solver="liblinear", C=C, max_iter=1000, random_state=random_state,
        )),
    ])
    pipe.fit(X_train, y_train)

    coefs = pipe["clf"].coef_[0]
    zeroed = [col for col, coef in zip(X_train.columns, coefs) if coef == 0.0]
    selected = [col for col in X_train.columns if col not in zeroed]

    return {
        "C": C,
        "n_features_total": X_train.shape[1],
        "n_features_selected": len(selected),
        "selected_features": selected,
        "zeroed_features": zeroed,
    }


# ── Multi-model comparison ──────────────────────────────────────────────────

def compare_models(
    models: dict[str, Any],
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """Evaluate multiple models and return a sorted comparison DataFrame.

    Parameters
    ----------
    models : dict  {model_name: fitted_model}
    X_test : test features (scaled)
    y_test : true labels

    Returns
    -------
    pd.DataFrame sorted by PR-AUC descending (more informative than ROC-AUC
    for the minority churn class).
    """
    rows = []
    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test)
        row = {"Model": name, **metrics}
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df[["Model", "PR-AUC", "ROC-AUC", "Accuracy", "Precision", "Recall", "F1-Score", "Brier"]]
    return df.sort_values("PR-AUC", ascending=False).reset_index(drop=True)


# ── Formatted printing ──────────────────────────────────────────────────────

def print_evaluation_report(
    model: Any,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    model_name: str = "Model",
) -> None:
    """Print a formatted evaluation report for a single model."""
    metrics = evaluate_model(model, X_test, y_test)
    cm = get_confusion_matrix(model, X_test, y_test)

    print(f"\n{'=' * 60}")
    print(f"  {model_name} – Evaluation Report")
    print(f"{'=' * 60}")
    print(f"  Accuracy:   {metrics['Accuracy']:.4f}")
    print(f"  Precision:  {metrics['Precision']:.4f}")
    print(f"  Recall:     {metrics['Recall']:.4f}")
    print(f"  F1-Score:   {metrics['F1-Score']:.4f}")
    print(f"  ROC-AUC:    {metrics['ROC-AUC']:.4f}")
    print(f"  PR-AUC:     {metrics['PR-AUC']:.4f}")
    print(f"  Brier:      {metrics['Brier']:.4f}  (lower = better calibrated)")
    print("\n  Confusion Matrix:")
    print(f"  TN={cm[0][0]:>5}  FP={cm[0][1]:>5}")
    print(f"  FN={cm[1][0]:>5}  TP={cm[1][1]:>5}")
    print(f"{'=' * 60}\n")


def print_comparison_table(comparison_df: pd.DataFrame) -> None:
    """Pretty-print the model comparison DataFrame with ranking medals."""
    print("\n" + "=" * 80)
    print("  MODEL COMPARISON (sorted by PR-AUC)")
    print("=" * 80 + "\n")

    medals = ["🥇", "🥈", "🥉"] + ["  "] * 10
    for i, (_, row) in enumerate(comparison_df.iterrows()):
        print(
            f"  {medals[i]} {row['Model']:25s} | "
            f"PR-AUC: {row['PR-AUC']:.4f} | "
            f"ROC-AUC: {row['ROC-AUC']:.4f} | "
            f"Acc: {row['Accuracy']:.4f} | "
            f"F1: {row['F1-Score']:.4f}"
        )
    print("\n" + "=" * 80)
