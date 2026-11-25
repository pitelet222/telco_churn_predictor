"""
Tests for the serving decision threshold (app/churn_service.py).

The cutoff comes from model_metadata.json -> decision_threshold (chosen on
out-of-fold training predictions); settings.CHURN_THRESHOLD is an optional
override that logs a warning on mismatch. None of these tests need SHAP.
"""

import logging

import pytest

import app.churn_service as svc
from app.churn_service import get_decision_threshold, resolve_decision_threshold
from config import Settings, settings


@pytest.fixture
def svc_logs(caplog):
    caplog.set_level(logging.WARNING, logger=svc.logger.name)
    return caplog


class TestResolveDecisionThreshold:
    def test_uses_metadata_value(self, svc_logs):
        assert resolve_decision_threshold({"decision_threshold": 0.23}, None) == 0.23
        assert not svc_logs.records

    def test_override_wins_and_warns_on_mismatch(self, svc_logs):
        assert resolve_decision_threshold({"decision_threshold": 0.23}, 0.4) == 0.4
        assert any("overrides" in r.getMessage() for r in svc_logs.records)

    def test_matching_override_does_not_warn(self, svc_logs):
        assert resolve_decision_threshold({"decision_threshold": 0.23}, 0.23) == 0.23
        assert not svc_logs.records

    def test_legacy_metadata_falls_back_with_warning(self, svc_logs):
        meta = {"threshold_analysis": {"threshold": 0.17}}
        assert resolve_decision_threshold(meta, None) == 0.17
        assert any("legacy" in r.getMessage() for r in svc_logs.records)

    def test_override_without_metadata_value(self, svc_logs):
        assert resolve_decision_threshold({}, 0.3) == 0.3
        assert svc_logs.records

    def test_missing_everywhere_raises(self):
        with pytest.raises(RuntimeError, match="decision_threshold"):
            resolve_decision_threshold({}, None)


class TestGetDecisionThreshold:
    def test_reads_from_loaded_metadata(self, monkeypatch):
        meta = {"decision_threshold": 0.31}
        monkeypatch.setattr(svc, "_load_artifacts", lambda: ({}, None, meta))
        monkeypatch.setattr(svc, "_threshold_cache", None)
        monkeypatch.setattr(settings, "CHURN_THRESHOLD", None)
        assert get_decision_threshold() == 0.31

    def test_env_override_applies(self, monkeypatch):
        meta = {"decision_threshold": 0.31}
        monkeypatch.setattr(svc, "_load_artifacts", lambda: ({}, None, meta))
        monkeypatch.setattr(svc, "_threshold_cache", None)
        monkeypatch.setattr(settings, "CHURN_THRESHOLD", 0.5)
        assert get_decision_threshold() == 0.5


class TestChurnThresholdSetting:
    def test_default_is_unset(self, monkeypatch):
        monkeypatch.delenv("CHURN_THRESHOLD", raising=False)
        assert Settings(_env_file=None).CHURN_THRESHOLD is None

    def test_env_value_parsed(self, monkeypatch):
        monkeypatch.setenv("CHURN_THRESHOLD", "0.25")
        assert Settings(_env_file=None).CHURN_THRESHOLD == 0.25

    def test_blank_env_means_unset(self, monkeypatch):
        monkeypatch.setenv("CHURN_THRESHOLD", "")
        assert Settings(_env_file=None).CHURN_THRESHOLD is None

    @pytest.mark.parametrize("bad", ["0", "1", "1.5", "-0.1"])
    def test_out_of_range_rejected(self, monkeypatch, bad):
        monkeypatch.setenv("CHURN_THRESHOLD", bad)
        with pytest.raises(ValueError):
            Settings(_env_file=None)
