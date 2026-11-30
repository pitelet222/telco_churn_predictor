"""
Training parameters from ``params.yaml`` (the DVC-tracked source of truth).

    from src.params import load_params
    params = load_params()            # params.yaml at the project root
    params["seed"], params["split"]["test_size"], params["cost"]["false_negative"]

Every key has a default (config.py settings), so a missing or partial
params.yaml still yields a complete dict. ``model_configs`` merges the
``models`` section over a ``{name: (cls, params)}`` mapping and stamps the
seed as ``random_state``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from config import settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARAMS_PATH = PROJECT_ROOT / "params.yaml"


def default_params() -> dict[str, Any]:
    """Defaults used for every key params.yaml does not set."""
    return {
        "seed": settings.RANDOM_STATE,
        "split": {"test_size": settings.TEST_SIZE},
        "cost": {
            "false_negative": settings.COST_FALSE_NEGATIVE,
            "false_positive": settings.COST_FALSE_POSITIVE,
        },
        "cv": {"folds": settings.CV_FOLDS, "n_repeats": 3},
        "tune": {"n_trials": 30},
        "models": {},
    }


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_params(path: Path | str | None = None) -> dict[str, Any]:
    """Defaults deep-merged with ``path`` (default: ``params.yaml``) if it exists."""
    path = Path(path) if path is not None else PARAMS_PATH
    params = default_params()
    if not path.exists():
        return params
    import yaml  # local: the API image does not need PyYAML

    with open(path, encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"{path} must contain a YAML mapping, got {type(loaded).__name__}")
    params = _deep_merge(params, loaded)
    _validate(params)
    return params


def _validate(params: dict[str, Any]) -> None:
    if not 0.0 < float(params["split"]["test_size"]) < 1.0:
        raise ValueError("split.test_size must be strictly between 0 and 1")
    if int(params["cv"]["folds"]) < 2:
        raise ValueError("cv.folds must be >= 2")
    if int(params["cv"]["n_repeats"]) < 1:
        raise ValueError("cv.n_repeats must be >= 1")
    for key in ("false_negative", "false_positive"):
        if float(params["cost"][key]) <= 0:
            raise ValueError(f"cost.{key} must be positive")


def model_configs(
    base: dict[str, tuple], params: dict[str, Any]
) -> dict[str, tuple]:
    """``base`` with ``params["models"][name]`` merged in and ``random_state=seed``."""
    overrides = params.get("models") or {}
    unknown = set(overrides) - set(base)
    if unknown:
        raise ValueError(f"params.yaml models: unknown model(s) {sorted(unknown)}")
    configs = {}
    for name, (cls, defaults) in base.items():
        merged = {**defaults, **(overrides.get(name) or {})}
        if "random_state" in merged:
            merged["random_state"] = int(params["seed"])
        configs[name] = (cls, merged)
    return configs


def flatten(params: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """``{"cv": {"folds": 5}}`` -> ``{"cv.folds": 5}`` (for MLflow ``log_params``)."""
    flat: dict[str, Any] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat
