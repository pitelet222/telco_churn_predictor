"""
Optional MLflow experiment tracking for training and tuning.

Runs go to a local store under ``mlruns/`` at the project root (gitignored):
run metadata in ``mlruns/mlflow.db`` (SQLite; MLflow 3 put the plain
``./mlruns`` file backend in maintenance mode and refuses it by default) and
artifacts in ``mlruns/artifacts/``. ``MLFLOW_TRACKING_URI`` overrides this
(e.g. a team tracking server). Browse local runs with:

    mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

Tracking is skipped (a no-op run) when mlflow is not installed (e.g. the
API-only image) or when ``MLFLOW_DISABLED=1``; training never fails because
of tracking.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from log_config import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACKING_DIR = PROJECT_ROOT / "mlruns"
EXPERIMENT_NAME = "telco-churn"


def _mlflow():
    """The mlflow module, or None when unavailable or disabled."""
    if os.environ.get("MLFLOW_DISABLED", "").strip().lower() in {"1", "true", "yes"}:
        return None
    try:
        import mlflow
    except ImportError:
        return None
    return mlflow


def local_tracking_uri(tracking_dir: Path) -> str:
    """SQLite backend store inside ``tracking_dir``."""
    return f"sqlite:///{(Path(tracking_dir).resolve() / 'mlflow.db').as_posix()}"


def _set_experiment(mlflow: Any, experiment: str, artifact_dir: Path | None) -> None:
    if artifact_dir is not None and mlflow.get_experiment_by_name(experiment) is None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(experiment, artifact_location=artifact_dir.resolve().as_uri())
    mlflow.set_experiment(experiment)


class Run:
    """Thin wrapper so callers don't branch on whether MLflow is active."""

    def __init__(self, mlflow: Any | None) -> None:
        self._mlflow = mlflow
        self.run_id: str | None = None

    @property
    def active(self) -> bool:
        return self._mlflow is not None

    def log_params(self, params: dict[str, Any]) -> None:
        if self._mlflow is None:
            return
        # MLflow caps param values at 6000 chars; stringify for nested/None values.
        self._mlflow.log_params({k: str(v)[:6000] for k, v in params.items()})

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if self._mlflow is None:
            return
        clean = {
            k: float(v) for k, v in metrics.items()
            if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
        }
        if clean:
            self._mlflow.log_metrics(clean, step=step)

    def set_tags(self, tags: dict[str, Any]) -> None:
        if self._mlflow is None:
            return
        self._mlflow.set_tags({k: str(v) for k, v in tags.items() if v is not None})

    def log_artifact(self, path: Path | str, artifact_path: str | None = None) -> None:
        if self._mlflow is None or not Path(path).exists():
            return
        self._mlflow.log_artifact(str(path), artifact_path=artifact_path)


@contextmanager
def start_run(
    run_name: str,
    tracking_dir: Path | None = None,
    experiment: str = EXPERIMENT_NAME,
    nested: bool = False,
) -> Iterator[Run]:
    """``mlflow.start_run`` on the local store, or a no-op ``Run``.

    ``tracking_dir`` (default ``mlruns/``) holds the SQLite store and the
    artifacts; it is ignored when ``MLFLOW_TRACKING_URI`` is set.
    """
    mlflow = _mlflow()
    if mlflow is None:
        logger.info("MLflow tracking disabled or not installed; run %r is not logged", run_name)
        yield Run(None)
        return
    if not nested:
        env_uri = os.environ.get("MLFLOW_TRACKING_URI")
        if env_uri:
            mlflow.set_tracking_uri(env_uri)
            _set_experiment(mlflow, experiment, None)
        else:
            tracking_dir = Path(tracking_dir) if tracking_dir is not None else DEFAULT_TRACKING_DIR
            tracking_dir.mkdir(parents=True, exist_ok=True)
            mlflow.set_tracking_uri(local_tracking_uri(tracking_dir))
            _set_experiment(mlflow, experiment, tracking_dir / "artifacts")
    with mlflow.start_run(run_name=run_name, nested=nested) as active:
        run = Run(mlflow)
        run.run_id = active.info.run_id
        logger.info("MLflow run %s (%s) at %s", run.run_id, run_name, mlflow.get_tracking_uri())
        yield run


def optuna_callback(model_name: str):
    """Optuna callback that logs each finished trial as a nested MLflow run.

    Returns None when MLflow is unavailable (pass ``callbacks=[cb] if cb``).
    Must be used inside an active parent run (``start_run``).
    """
    mlflow = _mlflow()
    if mlflow is None:
        return None

    def _callback(study: Any, trial: Any) -> None:
        if trial.value is None:
            return
        with mlflow.start_run(run_name=f"{model_name} trial {trial.number}", nested=True):
            mlflow.set_tags({"model": model_name, "trial": trial.number, "state": trial.state.name})
            mlflow.log_params({k: str(v) for k, v in trial.params.items()})
            mlflow.log_metric("cv_pr_auc", float(trial.value))

    return _callback
