"""
End-to-end training smoke test on a 300-row stratified sample.

Runs the real ``run_training_pipeline`` (repeated-CV comparison, OOF
threshold/calibration, test evaluation, bundle export, MLflow logging into
a tmp store) with cheap CV settings, then checks the saved bundle
round-trips and the ensemble clears a modest PR-AUC floor (the churn base
rate is ~0.27, so 0.40 means the model ranks churners clearly better than
chance even on 90 test rows).

    pytest -m smoke
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from config import settings
from src.model_bundle import (
    BUNDLE_FILENAME,
    METADATA_FILENAME,
    ensemble_proba,
    load_bundle,
)
from src.params import load_params

pytestmark = pytest.mark.smoke

N_ROWS = 300
PR_AUC_FLOOR = 0.40


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    import src.train as train_mod

    tmp = tmp_path_factory.mktemp("smoke")
    df = pd.read_csv(settings.DATA_PATH)
    sample, _ = train_test_split(
        df, train_size=N_ROWS, stratify=df["Churn"], random_state=0,
    )
    data_path = tmp / "sample.csv"
    sample.to_csv(data_path, index=False)

    params = load_params()
    params["cv"] = {"folds": 3, "n_repeats": 1}
    out = tmp / "models"
    tracking_dir = tmp / "mlruns"

    mp = pytest.MonkeyPatch()
    mp.delenv("MLFLOW_DISABLED", raising=False)
    mp.delenv("MLFLOW_TRACKING_URI", raising=False)
    try:
        bundle = train_mod.run_training_pipeline(
            tuned_params_path=tmp / "no_tuning.json",  # defaults only
            params=params,
            data_path=data_path,
            output_dir=out,
            tracking_dir=tracking_dir,
        )
    finally:
        mp.undo()

    X, y = train_mod.load_data(data_path)
    _, X_test, _, y_test = train_mod.split_data(
        X, y, test_size=params["split"]["test_size"], random_state=params["seed"],
    )
    return {"bundle": bundle, "out": out, "X_test": X_test, "y_test": y_test,
            "tracking_dir": tracking_dir, "params": params}


def test_bundle_and_sidecar_written(smoke_run):
    out = smoke_run["out"]
    assert (out / BUNDLE_FILENAME).exists()
    sidecar = json.loads((out / METADATA_FILENAME).read_text())
    assert sidecar["model_version"] == smoke_run["bundle"]["model_version"]
    assert sidecar["train_set_size"] + sidecar["test_set_size"] == N_ROWS
    assert sidecar["threshold_analysis"]["cost_false_negative"] == smoke_run["params"]["cost"]["false_negative"]


def test_bundle_round_trips(smoke_run):
    X_test = smoke_run["X_test"]
    loaded = load_bundle(smoke_run["out"] / BUNDLE_FILENAME, expected_features=list(X_test.columns))
    assert loaded["model_version"] == smoke_run["bundle"]["model_version"]
    assert loaded["decision_threshold"] == smoke_run["bundle"]["decision_threshold"]
    np.testing.assert_allclose(
        ensemble_proba(loaded, X_test), ensemble_proba(smoke_run["bundle"], X_test),
    )


def test_pr_auc_above_floor(smoke_run):
    meta = smoke_run["bundle"]["metadata"]
    assert meta["test_pr_auc"] > PR_AUC_FLOOR, meta["test_pr_auc"]
    assert meta["test_pr_auc"] > smoke_run["y_test"].mean()  # beats the base rate


def test_mlflow_run_logged(smoke_run):
    mlflow = pytest.importorskip("mlflow")
    from src.tracking import local_tracking_uri
    client = mlflow.tracking.MlflowClient(tracking_uri=local_tracking_uri(smoke_run["tracking_dir"]))
    exp = client.get_experiment_by_name("telco-churn")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.status == "FINISHED"
    assert run.data.params["seed"] == str(smoke_run["params"]["seed"])
    assert run.data.params["cv.folds"] == "3"
    assert run.data.metrics["decision_threshold"] == pytest.approx(
        smoke_run["bundle"]["decision_threshold"]
    )
    assert run.data.tags["model_version"] == smoke_run["bundle"]["model_version"]
    artifacts = {a.path for a in client.list_artifacts(run.info.run_id, "model")}
    assert {f"model/{BUNDLE_FILENAME}", f"model/{METADATA_FILENAME}"} <= artifacts
