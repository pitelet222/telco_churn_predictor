"""Tests for src/params.py (params.yaml loading) and src/tracking.py (MLflow wrapper)."""

from __future__ import annotations

import pytest

from config import settings
from src.params import PARAMS_PATH, flatten, load_params, model_configs


class _Dummy:
    pass


BASE = {
    "A": (_Dummy, {"x": 1, "random_state": 42}),
    "B": (_Dummy, {"y": 2}),
}


class TestLoadParams:
    def test_missing_file_gives_settings_defaults(self, tmp_path):
        p = load_params(tmp_path / "nope.yaml")
        assert p["seed"] == settings.RANDOM_STATE
        assert p["split"]["test_size"] == settings.TEST_SIZE
        assert p["cost"]["false_negative"] == settings.COST_FALSE_NEGATIVE
        assert p["cv"]["folds"] == settings.CV_FOLDS

    def test_partial_file_is_deep_merged(self, tmp_path):
        f = tmp_path / "params.yaml"
        f.write_text("seed: 7\ncost:\n  false_negative: 9\n")
        p = load_params(f)
        assert p["seed"] == 7
        assert p["cost"]["false_negative"] == 9
        assert p["cost"]["false_positive"] == settings.COST_FALSE_POSITIVE

    @pytest.mark.parametrize("body", [
        "split:\n  test_size: 1.5\n",
        "cv:\n  folds: 1\n",
        "cost:\n  false_positive: 0\n",
    ])
    def test_invalid_values_rejected(self, tmp_path, body):
        f = tmp_path / "params.yaml"
        f.write_text(body)
        with pytest.raises(ValueError):
            load_params(f)

    def test_non_mapping_rejected(self, tmp_path):
        f = tmp_path / "params.yaml"
        f.write_text("- a\n- b\n")
        with pytest.raises(TypeError):
            load_params(f)

    def test_repo_params_file_loads(self):
        assert PARAMS_PATH.exists()
        p = load_params()
        assert {"seed", "split", "cost", "cv", "tune", "models"} <= set(p)


class TestModelConfigs:
    def test_overrides_merged_and_seed_applied(self):
        configs = model_configs(BASE, {"seed": 3, "models": {"A": {"x": 5}}})
        assert configs["A"] == (_Dummy, {"x": 5, "random_state": 3})
        assert configs["B"] == (_Dummy, {"y": 2})  # no random_state added

    def test_unknown_model_rejected(self):
        with pytest.raises(ValueError, match="unknown"):
            model_configs(BASE, {"seed": 1, "models": {"Nope": {}}})

    def test_repo_params_match_training_defaults(self):
        """params.yaml must reproduce the defaults tuning compared against."""
        import src.train as train_mod
        assert train_mod.MODEL_CONFIGS == model_configs(train_mod.BASE_MODEL_CONFIGS, load_params())


def test_flatten():
    assert flatten({"a": 1, "b": {"c": 2, "d": {"e": 3}}}) == {"a": 1, "b.c": 2, "b.d.e": 3}


class TestTracking:
    def test_disabled_run_is_noop(self, monkeypatch, tmp_path):
        from src.tracking import start_run
        monkeypatch.setenv("MLFLOW_DISABLED", "1")
        with start_run("x", tracking_dir=tmp_path) as run:
            assert not run.active
            run.log_params({"a": 1})
            run.log_metrics({"m": 1.0})
        assert not any(tmp_path.iterdir())

    def test_logs_params_metrics_and_trials(self, monkeypatch, tmp_path):
        mlflow = pytest.importorskip("mlflow")
        optuna = pytest.importorskip("optuna")
        from src.tracking import local_tracking_uri, optuna_callback, start_run
        monkeypatch.delenv("MLFLOW_DISABLED", raising=False)
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        uri = local_tracking_uri(tmp_path)
        with start_run("unit", tracking_dir=tmp_path, experiment="unit-test") as run:
            assert run.active
            run.log_params({"a": 1, "nested": {"b": 2}})
            run.log_metrics({"good": 0.5, "nan": float("nan"), "text": "skip"})
            study = optuna.create_study(direction="maximize")
            study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=2,
                           callbacks=[optuna_callback("toy")])
            parent_id = run.run_id
        client = mlflow.tracking.MlflowClient(tracking_uri=uri)
        parent = client.get_run(parent_id)
        assert parent.data.params["a"] == "1"
        assert parent.data.metrics == {"good": 0.5}
        exp = client.get_experiment_by_name("unit-test")
        children = client.search_runs(
            [exp.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{parent_id}'",
        )
        assert len(children) == 2
        assert all("cv_pr_auc" in c.data.metrics for c in children)
