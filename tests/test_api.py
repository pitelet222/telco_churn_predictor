"""
Tests for the FastAPI REST API (api/).

Covers:
    - GET  /health           → liveness check
    - GET  /model/metadata   → model info
    - POST /predict          → churn prediction
    - POST /advice           → prediction + LLM retention advice
    - Input validation       → Pydantic rejects bad payloads (422),
                               including phone/internet consistency and
                               implausible TotalCharges
    - Errors                 → generic 500/502 bodies, details only in logs
"""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app

# ── Test client fixture ─────────────────────────────────────────────────────

@pytest.fixture
def client():
    """FastAPI test client — no real HTTP, runs in-process."""
    return TestClient(app)


# ═══════════════════════════════════════════════════════════════════════════
#  HEALTH ENDPOINT
# ═══════════════════════════════════════════════════════════════════════════


class TestHealthEndpoint:
    """GET /health — liveness probe."""

    def test_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_status_is_ok(self, client):
        data = client.get("/health").json()
        assert data["status"] == "ok"

    def test_version_is_present(self, client):
        data = client.get("/health").json()
        assert "version" in data
        assert isinstance(data["version"], str)
        assert len(data["version"]) > 0

    def test_model_version_is_present(self, client):
        from app.churn_service import get_model_version

        data = client.get("/health").json()
        assert data["model_version"] == get_model_version()

    def test_degraded_when_model_unavailable(self, client):
        with patch(
            "api.routers.health.get_model_version",
            side_effect=FileNotFoundError("C:/secret/path/model_bundle.joblib"),
        ):
            response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "degraded"
        assert data["model_version"] is None
        assert "secret" not in response.text


# ═══════════════════════════════════════════════════════════════════════════
#  MODEL METADATA ENDPOINT
# ═══════════════════════════════════════════════════════════════════════════


class TestModelMetadataEndpoint:
    """GET /model/metadata — model training info."""

    def test_returns_200(self, client):
        response = client.get("/model/metadata")
        assert response.status_code == 200

    def test_contains_key_fields(self, client):
        data = client.get("/model/metadata").json()
        expected_keys = [
            "model_name", "model_type", "test_roc_auc",
            "test_accuracy", "training_date", "model_version",
        ]
        for key in expected_keys:
            assert key in data, f"Missing key: {key}"

    def test_roc_auc_is_reasonable(self, client):
        data = client.get("/model/metadata").json()
        auc = data["test_roc_auc"]
        assert 0.5 < auc < 1.0, f"ROC AUC {auc} is out of expected range"


# ═══════════════════════════════════════════════════════════════════════════
#  PREDICT ENDPOINT
# ═══════════════════════════════════════════════════════════════════════════


class TestPredictEndpoint:
    """POST /predict — churn prediction."""

    def test_high_risk_returns_200(self, client, high_risk_customer):
        response = client.post("/predict", json=high_risk_customer)
        assert response.status_code == 200

    def test_low_risk_returns_200(self, client, low_risk_customer):
        response = client.post("/predict", json=low_risk_customer)
        assert response.status_code == 200

    def test_response_has_required_fields(self, client, high_risk_customer):
        data = client.post("/predict", json=high_risk_customer).json()
        required = [
            "churn_probability", "risk_level", "retention_flag", "decision_threshold",
            "risk_factors", "risk_source", "model_what_if", "customer_summary",
            "model_version",
        ]
        for field in required:
            assert field in data, f"Missing field: {field}"

    def test_model_version_matches_health(self, client, high_risk_customer):
        predicted = client.post("/predict", json=high_risk_customer).json()["model_version"]
        assert predicted == client.get("/health").json()["model_version"]

    def test_retention_flag_uses_decision_threshold(self, client, high_risk_customer):
        data = client.post("/predict", json=high_risk_customer).json()
        assert data["retention_flag"] == (data["churn_probability"] >= data["decision_threshold"])

    def test_what_if_is_labelled_not_causal(self, client, high_risk_customer):
        data = client.post("/predict", json=high_risk_customer).json()
        assert data["model_what_if"], "expected contract what-if scenarios"
        for scenario in data["model_what_if"]:
            assert scenario["label"] == "model what-if (not causal)"
            assert scenario["field"] == "Contract"

    def test_churn_probability_range(self, client, high_risk_customer):
        data = client.post("/predict", json=high_risk_customer).json()
        prob = data["churn_probability"]
        assert 0.0 <= prob <= 1.0, f"Probability {prob} out of [0, 1]"

    def test_risk_level_is_valid(self, client, high_risk_customer):
        data = client.post("/predict", json=high_risk_customer).json()
        valid_levels = {"Low", "Medium", "High", "Very High"}
        assert data["risk_level"] in valid_levels

    def test_risk_source_is_valid(self, client, high_risk_customer):
        data = client.post("/predict", json=high_risk_customer).json()
        assert data["risk_source"] in {"shap", "manual"}

    def test_risk_factors_is_list(self, client, high_risk_customer):
        data = client.post("/predict", json=high_risk_customer).json()
        assert isinstance(data["risk_factors"], list)

    def test_high_risk_customer_has_elevated_probability(self, client, high_risk_customer):
        """A known high-risk profile should produce probability > 0.5."""
        data = client.post("/predict", json=high_risk_customer).json()
        assert data["churn_probability"] > 0.5

    def test_low_risk_customer_has_low_probability(self, client, low_risk_customer):
        """A known low-risk profile should produce probability < 0.5."""
        data = client.post("/predict", json=low_risk_customer).json()
        assert data["churn_probability"] < 0.5

    def test_high_risk_level_label(self, client, high_risk_customer):
        data = client.post("/predict", json=high_risk_customer).json()
        assert data["risk_level"] in {"High", "Very High"}

    def test_low_risk_level_label(self, client, low_risk_customer):
        data = client.post("/predict", json=low_risk_customer).json()
        assert data["risk_level"] in {"Low", "Medium"}

    def test_customer_summary_contains_key_info(self, client, high_risk_customer):
        data = client.post("/predict", json=high_risk_customer).json()
        summary = data["customer_summary"]
        assert "tenure" in summary
        assert "contract" in summary.lower() or "Contract" in summary


# ═══════════════════════════════════════════════════════════════════════════
#  PREDICT — INPUT VALIDATION (422 errors)
# ═══════════════════════════════════════════════════════════════════════════


class TestPredictValidation:
    """POST /predict with invalid payloads should return 422."""

    def test_empty_body_returns_422(self, client):
        response = client.post("/predict", json={})
        assert response.status_code == 422

    def test_missing_field_returns_422(self, client, high_risk_customer):
        """Remove a required field → 422."""
        incomplete = {k: v for k, v in high_risk_customer.items() if k != "tenure"}
        response = client.post("/predict", json=incomplete)
        assert response.status_code == 422

    def test_invalid_gender_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "gender": "Unknown"}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422

    def test_invalid_contract_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "Contract": "Weekly"}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422

    def test_tenure_negative_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "tenure": -5}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422

    def test_tenure_too_high_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "tenure": 100}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422

    def test_monthly_charges_negative_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "MonthlyCharges": -10}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422

    def test_total_charges_too_high_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "TotalCharges": 99999}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422

    def test_invalid_internet_service_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "InternetService": "5G"}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422

    def test_invalid_payment_method_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "PaymentMethod": "Bitcoin"}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422


_NO_INTERNET = {
    field: "No internet service"
    for field in (
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    )
}


class TestPredictConsistencyValidation:
    """Cross-field rules every training row satisfies → 422 when broken."""

    def test_no_phone_service_with_multiple_lines_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "PhoneService": "No", "MultipleLines": "Yes"}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422
        assert "MultipleLines" in response.text

    def test_phone_service_with_no_phone_service_lines_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "PhoneService": "Yes", "MultipleLines": "No phone service"}
        assert client.post("/predict", json=bad).status_code == 422

    def test_consistent_no_phone_service_is_accepted(self, client, high_risk_customer):
        ok = {**high_risk_customer, "PhoneService": "No", "MultipleLines": "No phone service"}
        assert client.post("/predict", json=ok).status_code == 200

    def test_no_internet_with_addon_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "InternetService": "No", "OnlineSecurity": "Yes"}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422
        assert "OnlineSecurity" in response.text

    def test_internet_with_no_internet_addon_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "InternetService": "DSL", "StreamingTV": "No internet service"}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422
        assert "StreamingTV" in response.text

    def test_consistent_no_internet_is_accepted(self, client, high_risk_customer):
        ok = {
            **high_risk_customer, **_NO_INTERNET,
            "InternetService": "No", "MonthlyCharges": 20.0, "TotalCharges": 60.0,
        }
        assert client.post("/predict", json=ok).status_code == 200

    def test_total_charges_far_above_history_returns_422(self, client, high_risk_customer):
        # tenure 3 x $75/month = $225; $5,000 cannot be a 3-month bill history
        bad = {**high_risk_customer, "TotalCharges": 5000.0}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422
        assert "TotalCharges" in response.text

    def test_total_charges_far_below_history_returns_422(self, client, low_risk_customer):
        # tenure 60 x $85/month = $5,100; $100 is implausible
        bad = {**low_risk_customer, "TotalCharges": 100.0}
        assert client.post("/predict", json=bad).status_code == 422

    def test_new_customer_with_zero_total_is_accepted(self, client, high_risk_customer):
        ok = {**high_risk_customer, "tenure": 0, "TotalCharges": 0.0}
        assert client.post("/predict", json=ok).status_code == 200

    def test_new_customer_with_large_total_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "tenure": 0, "TotalCharges": 1000.0}
        assert client.post("/predict", json=bad).status_code == 422

    def test_total_charges_within_tolerance_is_accepted(self, client, low_risk_customer):
        # Charges change over time: 1.3x the flat estimate is plausible
        ok = {**low_risk_customer, "TotalCharges": 5100.0 * 1.3}
        assert client.post("/predict", json=ok).status_code == 200

    def test_advice_applies_the_same_rules(self, client, high_risk_customer):
        bad = {**high_risk_customer, "PhoneService": "No", "MultipleLines": "No"}
        response = client.post("/advice", json={"customer": bad})
        assert response.status_code == 422


class TestGenericErrors:
    """Internal failures return a generic body; details stay in the logs."""

    SECRET = "C:/internal/path/model_bundle.joblib is corrupt"

    def test_predict_failure_returns_generic_500(self, client, high_risk_customer):
        with patch("api.routers.predict.predict_churn", side_effect=RuntimeError(self.SECRET)):
            response = client.post("/predict", json=high_risk_customer)
        assert response.status_code == 500
        assert response.json() == {"detail": "Internal error during prediction"}
        assert "internal/path" not in response.text

    def test_advice_prediction_failure_returns_generic_500(self, client, high_risk_customer):
        with patch("api.routers.advice.predict_churn", side_effect=RuntimeError(self.SECRET)):
            response = client.post("/advice", json={"customer": high_risk_customer})
        assert response.status_code == 500
        assert "internal/path" not in response.text

    def test_llm_failure_does_not_leak_details(self, client, high_risk_customer):
        with patch(
            "api.routers.advice.aget_retention_advice",
            new_callable=AsyncMock,
            side_effect=Exception("api key sk-123 rejected"),
        ):
            response = client.post("/advice", json={"customer": high_risk_customer})
        assert response.status_code == 502
        assert "sk-123" not in response.text

    def test_metadata_failure_returns_generic_503(self, client):
        with patch("api.routers.health.get_model_metadata", side_effect=RuntimeError(self.SECRET)):
            response = client.get("/model/metadata")
        assert response.status_code == 503
        assert "internal/path" not in response.text

    def test_unhandled_exception_handler_is_generic(self):
        """The app-level handler for anything a router does not catch."""
        import asyncio

        from starlette.requests import Request

        from api.main import unhandled_exception_handler

        request = Request({"type": "http", "method": "POST", "path": "/predict", "headers": []})
        response = asyncio.run(unhandled_exception_handler(request, RuntimeError(self.SECRET)))
        assert response.status_code == 500
        assert b"internal/path" not in response.body
        assert b"Internal server error" in response.body


# ═══════════════════════════════════════════════════════════════════════════
#  ADVICE ENDPOINT
# ═══════════════════════════════════════════════════════════════════════════


class TestAdviceEndpoint:
    """POST /advice — prediction + LLM retention advice."""

    @pytest.fixture
    def _mock_llm(self):
        """Patch the async LLM call so tests don't hit OpenAI."""
        with patch(
            "api.routers.advice.aget_retention_advice",
            new_callable=AsyncMock,
            return_value="## Mocked advice\n- Offer a discount\n- Upgrade contract",
        ) as mock:
            yield mock

    def test_returns_200(self, client, high_risk_customer, _mock_llm):
        payload = {"customer": high_risk_customer, "question": ""}
        response = client.post("/advice", json=payload)
        assert response.status_code == 200

    def test_response_has_prediction_and_advice(self, client, high_risk_customer, _mock_llm):
        payload = {"customer": high_risk_customer}
        data = client.post("/advice", json=payload).json()
        assert "prediction" in data
        assert "advice" in data

    def test_prediction_fields_present(self, client, high_risk_customer, _mock_llm):
        payload = {"customer": high_risk_customer}
        prediction = client.post("/advice", json=payload).json()["prediction"]
        for field in ["churn_probability", "risk_level", "risk_factors"]:
            assert field in prediction

    def test_advice_is_nonempty_string(self, client, high_risk_customer, _mock_llm):
        payload = {"customer": high_risk_customer}
        data = client.post("/advice", json=payload).json()
        assert isinstance(data["advice"], str)
        assert len(data["advice"]) > 0

    def test_with_question(self, client, low_risk_customer, _mock_llm):
        payload = {
            "customer": low_risk_customer,
            "question": "What discount should we offer?",
        }
        response = client.post("/advice", json=payload)
        assert response.status_code == 200

    def test_llm_called_with_churn_result(self, client, high_risk_customer, _mock_llm):
        """Verify the LLM receives the prediction output."""
        payload = {"customer": high_risk_customer, "question": "Help"}
        client.post("/advice", json=payload)
        _mock_llm.assert_called_once()
        call_kwargs = _mock_llm.call_args
        assert "churn_result" in call_kwargs.kwargs or len(call_kwargs.args) > 0

    def test_llm_failure_returns_502(self, client, high_risk_customer):
        """If the LLM call fails, the API should return 502."""
        with patch(
            "api.routers.advice.aget_retention_advice",
            new_callable=AsyncMock,
            side_effect=Exception("OpenAI is down"),
        ):
            payload = {"customer": high_risk_customer}
            response = client.post("/advice", json=payload)
            assert response.status_code == 502

    def test_invalid_customer_in_advice_returns_422(self, client):
        """Bad customer data in /advice should also be rejected."""
        payload = {"customer": {"gender": "Alien"}, "question": ""}
        response = client.post("/advice", json=payload)
        assert response.status_code == 422


# ═══════════════════════════════════════════════════════════════════════════
#  EDGE CASES & CROSS-CUTTING
# ═══════════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    """Miscellaneous API-level edge cases."""

    def test_unknown_route_returns_404(self, client):
        response = client.get("/nonexistent")
        assert response.status_code == 404

    def test_wrong_method_returns_405(self, client):
        """GET on a POST-only endpoint should fail."""
        response = client.get("/predict")
        assert response.status_code == 405

    def test_predict_with_string_tenure_returns_422(self, client, high_risk_customer):
        bad = {**high_risk_customer, "tenure": "three"}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422

    def test_predict_returns_json_content_type(self, client, high_risk_customer):
        response = client.post("/predict", json=high_risk_customer)
        assert "application/json" in response.headers["content-type"]


# ═══════════════════════════════════════════════════════════════════════════
#  API KEY CHECK
# ═══════════════════════════════════════════════════════════════════════════


class TestApiKeyIsValid:
    """The key comparison is constant-time (secrets.compare_digest)."""

    def test_matching_key(self):
        from api.main import api_key_is_valid
        assert api_key_is_valid("s3cret-key", "s3cret-key")

    @pytest.mark.parametrize("provided", ["", None, "s3cret-kez", "s3cret-key ", "S3CRET-KEY"])
    def test_rejects_wrong_or_missing_key(self, provided):
        from api.main import api_key_is_valid
        assert not api_key_is_valid(provided, "s3cret-key")

    def test_empty_expected_never_matches(self):
        from api.main import api_key_is_valid
        assert not api_key_is_valid("", "")

    def test_non_ascii_key(self):
        from api.main import api_key_is_valid
        assert api_key_is_valid("clé-ñ", "clé-ñ")
        assert not api_key_is_valid("cle-n", "clé-ñ")
