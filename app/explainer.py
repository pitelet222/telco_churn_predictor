"""
SHAP explanations for the served soft-voting ensemble, in probability units.

The API serves ``p(x) = sum_k w_k * p_k(x)`` where ``p_k`` is P(churn) from
Logistic Regression, Gradient Boosting and CatBoost (metadata ``weights``).
This module explains exactly that number:

* Gradient Boosting and CatBoost: ``shap.TreeExplainer`` with
  ``model_output="probability"`` and ``feature_perturbation="interventional"``
  against a fixed background sample. These are exact interventional SHAP
  values of each model's predicted probability.
* Logistic Regression: ``shap.LinearExplainer`` is exact only for the
  log-odds, and P(churn) = sigmoid(log-odds) has no closed-form SHAP. Because
  the log-odds are linear, the model output along any feature ordering is a
  cumulative sum, so interventional SHAP of the probability is estimated by
  permutation sampling fully vectorised in numpy (``LR_PERMUTATIONS``
  antithetic pairs, fixed seed). Each permutation telescopes to
  ``p(x) - p(b)``, so the result is exactly additive and deterministic; the
  sampling error is a few tenths of a percentage point.

Component values are combined with the ensemble weights, so for each request

    base_value + sum(values) == served churn probability

where ``base_value`` is the ensemble's mean probability over the background
set. Values are in probability units (multiply by 100 for percentage points).

Each component is a scikit-learn ``Pipeline`` (``scaler -> clf`` for
Logistic Regression, ``clf`` alone for the tree models; see
src/model_bundle.py). The explainer takes *unscaled* feature rows, runs each
pipeline's preprocessing steps on both the rows and the background, and
explains the final estimator. A per-feature affine scaler does not change
interventional SHAP values (each feature's attribution only depends on
whether it takes the row's or the background's value), so the attributions
are reported against the original, unscaled features.

shap is only needed for the two tree components and is imported lazily, so
this module can be imported on hosts where shap's native extension is
blocked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# Size of the background sample stored in the model bundle.
BACKGROUND_SIZE = 100


@dataclass(frozen=True)
class Explanation:
    """SHAP explanation of one served prediction (probability units)."""

    base_value: float               # E[p] over the background set
    values: np.ndarray              # per-feature contribution, shape (n_features,)
    feature_names: list[str]
    probability: float              # ensemble probability being explained

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"feature": self.feature_names, "shap_value": self.values})


def sample_background(
    X: pd.DataFrame, n: int = BACKGROUND_SIZE, random_state: int = 42
) -> pd.DataFrame:
    """Deterministic background sample of (unscaled) training rows."""
    n = min(n, len(X))
    return X.sample(n=n, random_state=random_state).reset_index(drop=True)


def split_pipeline(model: Any) -> tuple[list[Any], Any]:
    """``(preprocessing steps, final estimator)`` of a Pipeline (or a bare model)."""
    steps = getattr(model, "steps", None)
    if steps is None:
        return [], model
    return [step for _, step in steps[:-1]], steps[-1][1]


def _preprocess(steps: list[Any], X: pd.DataFrame) -> pd.DataFrame:
    """Apply fitted preprocessing ``steps`` and keep the column names."""
    out = X
    for step in steps:
        out = pd.DataFrame(step.transform(out), columns=X.columns, index=X.index)
    return out


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


# Antithetic permutation pairs used for the logistic component.
LR_PERMUTATIONS = 128


def _permutations(n_features: int, n_pairs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perms = np.array([rng.permutation(n_features) for _ in range(n_pairs)])
    return np.concatenate([perms, perms[:, ::-1]])  # antithetic: forward + reverse


def logistic_probability_shap(
    model: Any,
    X: np.ndarray,
    background: np.ndarray,
    n_pairs: int = LR_PERMUTATIONS,
    seed: int = 0,
) -> tuple[float, np.ndarray]:
    """Interventional SHAP of P(y=1) for a binary LogisticRegression.

    Returns ``(base_value, values)`` with ``values`` shaped ``(n_rows,
    n_features)``, ``base_value`` the mean probability over ``background``
    and ``base_value + values.sum(1) == predict_proba(X)[:, 1]`` exactly.

    For a background row ``b`` and a feature ordering, switching features
    from ``b`` to ``x`` one at a time moves the log-odds by
    ``w_i * (x_i - b_i)``; the probability change at each step is that
    feature's marginal contribution. Averaging over orderings and background
    rows is the permutation estimate of the Shapley value.
    """
    w = np.asarray(model.coef_, dtype=float).ravel()
    b0 = float(np.ravel(model.intercept_)[0])
    n_features = w.shape[0]
    perms = _permutations(n_features, n_pairs, seed)       # (K, M)
    inverse = np.argsort(perms, axis=1)                    # position of each feature
    rows = np.arange(perms.shape[0])[:, None]

    zb = background @ w + b0                               # (N,)
    pb = _sigmoid(zb)
    values = np.empty((X.shape[0], n_features))
    for r, x in enumerate(X):
        steps = (w * (x - background))[:, perms]            # (N, K, M) log-odds steps
        path = _sigmoid(zb[:, None, None] + np.cumsum(steps, axis=2))
        start = np.broadcast_to(pb[:, None, None], (path.shape[0], path.shape[1], 1))
        marginal = np.diff(path, axis=2, prepend=start).mean(axis=0)  # (K, M)
        values[r] = marginal[rows, inverse].mean(axis=0)   # back to feature order
    return float(pb.mean()), values


class EnsembleExplainer:
    """Explains the weighted soft-voting ensemble in probability units.

    Parameters
    ----------
    models     : ``{"lr": Pipeline, "gb": Pipeline, "cat": Pipeline}`` (the
                 served components; bare estimators also work). The ``lr``
                 component's final estimator must be a LogisticRegression.
    weights    : ``{name: weight}``; must cover every model and sum to 1
    background : unscaled background rows (columns = model feature order)
    """

    def __init__(
        self,
        models: dict[str, Any],
        weights: dict[str, float],
        background: pd.DataFrame,
    ) -> None:
        import shap  # lazy: native extension may be blocked on some hosts

        if set(weights) != set(models):
            raise ValueError(f"weights {sorted(weights)} do not match models {sorted(models)}")
        if not np.isclose(sum(weights.values()), 1.0, atol=1e-4):
            raise ValueError(f"ensemble weights must sum to 1, got {sum(weights.values())}")

        self.models = models
        self.weights = weights
        self.feature_names = list(background.columns)
        self._parts = {name: split_pipeline(model) for name, model in models.items()}
        self._backgrounds = {
            name: _preprocess(steps, background) for name, (steps, _) in self._parts.items()
        }
        self._tree_explainers = {
            name: shap.TreeExplainer(
                estimator,
                data=self._backgrounds[name],
                model_output="probability",
                feature_perturbation="interventional",
            )
            for name, (_, estimator) in self._parts.items()
            if name != "lr"
        }

    def explain(self, X: pd.DataFrame) -> list[Explanation]:
        """SHAP explanation for each row of the unscaled feature frame ``X``."""
        X = X[self.feature_names]
        base = 0.0
        values = np.zeros(X.shape, dtype=float)
        proba = np.zeros(X.shape[0])

        for name, model in self.models.items():
            w = self.weights[name]
            steps, estimator = self._parts[name]
            X_in = _preprocess(steps, X)
            if name == "lr":
                b, v = logistic_probability_shap(
                    estimator, X_in.to_numpy(dtype=float),
                    self._backgrounds[name].to_numpy(dtype=float),
                )
            else:
                exp = self._tree_explainers[name](X_in)
                v = np.asarray(exp.values, dtype=float)
                if v.ndim == 3:          # (n, M, classes): keep P(churn)
                    v = v[..., 1]
                b = float(np.ravel(exp.base_values)[0])
            base += w * b
            values += w * v
            proba += w * model.predict_proba(X)[:, 1]

        return [
            Explanation(
                base_value=float(base),
                values=values[i],
                feature_names=self.feature_names,
                probability=float(proba[i]),
            )
            for i in range(X.shape[0])
        ]
