"""
Tests for app/churn_service.py — the core prediction engine.

Covers:
    - Feature encoding (_encode_customer)
    - Full prediction pipeline (predict_churn)
    - Risk level classification
    - SHAP-based risk factors
    - Fallback manual risk factors
    - Customer summary generation
    - Model metadata loading
"""

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from app.churn_service import (
    FEATURE_COLUMNS,
    _build_customer_summary,
    _detect_risk_factors,
    _encode_customer,
    _format_shap_factor,
    get_decision_threshold,
    get_model_metadata,
    get_model_version,
    model_what_if,
    predict_churn,
    risk_level_for,
)

# ═══════════════════════════════════════════════════════════════════════════
#  ENCODING TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestEncodeCustomer:
    """Tests for _encode_customer(): converts user input → 35-feature vector."""

    def test_output_is_dataframe(self, high_risk_customer):
        """Encoding must return a pandas DataFrame."""
        result = _encode_customer(high_risk_customer)
        assert isinstance(result, pd.DataFrame)

    def test_produces_35_features(self, high_risk_customer):
        """The encoded output must have exactly 35 columns (matching training)."""
        result = _encode_customer(high_risk_customer)
        assert result.shape == (1, 35), (
            f"Expected (1, 35) but got {result.shape}"
        )

    def test_column_order_matches_training(self, high_risk_customer):
        """Columns must be in the exact order defined in FEATURE_COLUMNS."""
        result = _encode_customer(high_risk_customer)
        assert list(result.columns) == FEATURE_COLUMNS

    def test_gender_encoding(self):
        """Male → 1, Female → 0."""
        male = _encode_customer({"gender": "Male"})
        female = _encode_customer({"gender": "Female"})
        assert male["gender"].iloc[0] == 1
        assert female["gender"].iloc[0] == 0

    def test_yes_no_binary_encoding(self):
        """'Yes' → 1, 'No' → 0 for binary fields."""
        yes = _encode_customer({"Partner": "Yes"})
        no = _encode_customer({"Partner": "No"})
        assert yes["Partner"].iloc[0] == 1
        assert no["Partner"].iloc[0] == 0

    def test_one_hot_internet_service(self):
        """InternetService one-hot encoding for all 3 options."""
        fiber = _encode_customer({"InternetService": "Fiber optic"})
        assert fiber["InternetService_fiber optic"].iloc[0] == 1
        assert fiber["InternetService_no"].iloc[0] == 0

        dsl = _encode_customer({"InternetService": "DSL"})
        assert dsl["InternetService_fiber optic"].iloc[0] == 0
        assert dsl["InternetService_no"].iloc[0] == 0

        no_inet = _encode_customer({"InternetService": "No"})
        assert no_inet["InternetService_fiber optic"].iloc[0] == 0
        assert no_inet["InternetService_no"].iloc[0] == 1

    def test_one_hot_contract(self):
        """Contract one-hot encoding: Month-to-month is the dropped base."""
        m2m = _encode_customer({"Contract": "Month-to-month"})
        assert m2m["Contract_one year"].iloc[0] == 0
        assert m2m["Contract_two year"].iloc[0] == 0

        one_yr = _encode_customer({"Contract": "One year"})
        assert one_yr["Contract_one year"].iloc[0] == 1
        assert one_yr["Contract_two year"].iloc[0] == 0

        two_yr = _encode_customer({"Contract": "Two year"})
        assert two_yr["Contract_one year"].iloc[0] == 0
        assert two_yr["Contract_two year"].iloc[0] == 1

    def test_one_hot_payment_method(self):
        """PaymentMethod one-hot encoding (bank transfer is the dropped base)."""
        echeck = _encode_customer({"PaymentMethod": "Electronic check"})
        assert echeck["PaymentMethod_electronic check"].iloc[0] == 1
        assert echeck["PaymentMethod_mailed check"].iloc[0] == 0
        assert echeck["PaymentMethod_credit card (automatic)"].iloc[0] == 0

    def test_avg_monthly_charges_calculation(self):
        """AvgMonthlyCharges = TotalCharges / tenure (tenure 0 treated as 1)."""
        result = _encode_customer({
            "tenure": 10,
            "TotalCharges": 500.0,
        })
        assert result["AvgMonthlyCharges"].iloc[0] == pytest.approx(50.0)

    def test_avg_monthly_charges_zero_tenure(self):
        """When tenure=0, we divide by 1 to avoid division by zero."""
        result = _encode_customer({
            "tenure": 0,
            "TotalCharges": 100.0,
        })
        assert result["AvgMonthlyCharges"].iloc[0] == pytest.approx(100.0)

    def test_tenure_group_buckets(self):
        """Tenure group one-hot encoding for different tenure values."""
        # (0, 12] months (and 0): all groups = 0
        short = _encode_customer({"tenure": 6})
        assert short["TenureGroup_1-2yr"].iloc[0] == 0
        assert short["TenureGroup_2-4yr"].iloc[0] == 0
        assert short["TenureGroup_4-6yr"].iloc[0] == 0

        # (12, 24] months: 1-2yr = 1
        mid1 = _encode_customer({"tenure": 18})
        assert mid1["TenureGroup_1-2yr"].iloc[0] == 1
        assert mid1["TenureGroup_2-4yr"].iloc[0] == 0

        # (24, 48] months: 2-4yr = 1
        mid2 = _encode_customer({"tenure": 36})
        assert mid2["TenureGroup_2-4yr"].iloc[0] == 1
        assert mid2["TenureGroup_4-6yr"].iloc[0] == 0

        # > 48 months: 4-6yr = 1
        long = _encode_customer({"tenure": 60})
        assert long["TenureGroup_4-6yr"].iloc[0] == 1

    def test_total_services_count(self, high_risk_customer):
        """TotalServices counts the 7 add-on '_yes' services, not PhoneService.

        This is the training definition (the processed CSV); counting
        PhoneService was a train/serve skew bug.
        """
        # high_risk_customer has PhoneService=Yes but no add-on services
        result = _encode_customer(high_risk_customer)
        assert result["TotalServices"].iloc[0] == 0

    def test_total_services_many(self, low_risk_customer):
        """Low-risk customer has all 7 add-on services (MultipleLines + 6 internet)."""
        result = _encode_customer(low_risk_customer)
        assert result["TotalServices"].iloc[0] == 7

    def test_no_internet_sets_service_columns(self):
        """When InternetService='No', all internet-dependent services → 'no internet service'."""
        result = _encode_customer({"InternetService": "No"})
        for svc in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                     "TechSupport", "StreamingTV", "StreamingMovies"]:
            assert result[f"{svc}_no internet service"].iloc[0] == 1
            assert result[f"{svc}_yes"].iloc[0] == 0

    def test_all_values_are_numeric(self, high_risk_customer):
        """Every feature value must be numeric (int or float)."""
        result = _encode_customer(high_risk_customer)
        assert result.dtypes.apply(lambda dt: np.issubdtype(dt, np.number)).all()

    def test_handles_minimal_input(self, minimal_customer):
        """Should work with minimal fields, filling defaults for the rest."""
        result = _encode_customer(minimal_customer)
        assert result.shape == (1, 35)
        assert not result.isnull().any().any(), "No NaN values should be present"


# ═══════════════════════════════════════════════════════════════════════════
#  PREDICTION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestPredictChurn:
    """Tests for predict_churn(): the main public API."""

    def test_returns_required_keys(self, high_risk_customer):
        """Output dict must contain all expected keys."""
        result = predict_churn(high_risk_customer)
        expected_keys = {
            "churn_probability",
            "risk_level",
            "retention_flag",
            "decision_threshold",
            "risk_factors",
            "risk_source",
            "model_what_if",
            "customer_summary",
            "model_version",
        }
        assert set(result.keys()) == expected_keys

    def test_model_version_matches_bundle(self, high_risk_customer):
        assert predict_churn(high_risk_customer)["model_version"] == get_model_version()

    def test_probability_in_valid_range(self, high_risk_customer):
        """Churn probability must be between 0 and 1."""
        result = predict_churn(high_risk_customer)
        assert 0.0 <= result["churn_probability"] <= 1.0

    def test_risk_level_is_valid(self, high_risk_customer):
        """Risk level must be one of the four defined categories."""
        result = predict_churn(high_risk_customer)
        assert result["risk_level"] in {"Low", "Medium", "High", "Very High"}

    def test_high_risk_customer_has_high_probability(self, high_risk_customer):
        """A clearly risky profile should have churn probability > 0.5."""
        result = predict_churn(high_risk_customer)
        assert result["churn_probability"] > 0.5, (
            f"Expected > 0.5, got {result['churn_probability']}"
        )

    def test_low_risk_customer_has_low_probability(self, low_risk_customer):
        """A clearly safe profile should have churn probability < 0.25."""
        result = predict_churn(low_risk_customer)
        assert result["churn_probability"] < 0.25, (
            f"Expected < 0.25, got {result['churn_probability']}"
        )

    def test_risk_factors_is_list(self, high_risk_customer):
        """Risk factors must be a non-empty list of strings."""
        result = predict_churn(high_risk_customer)
        assert isinstance(result["risk_factors"], list)
        assert len(result["risk_factors"]) > 0
        assert all(isinstance(f, str) for f in result["risk_factors"])

    def test_risk_source_is_shap_or_manual(self, high_risk_customer):
        """Risk source must indicate which detection method was used."""
        result = predict_churn(high_risk_customer)
        assert result["risk_source"] in {"shap", "manual"}

    def test_customer_summary_is_string(self, high_risk_customer):
        """Customer summary must be a non-empty string."""
        result = predict_churn(high_risk_customer)
        assert isinstance(result["customer_summary"], str)
        assert len(result["customer_summary"]) > 0

    def test_minimal_input_does_not_crash(self, minimal_customer):
        """Even a minimal customer dict should return a valid prediction."""
        result = predict_churn(minimal_customer)
        assert 0.0 <= result["churn_probability"] <= 1.0
        assert result["risk_level"] in {"Low", "Medium", "High", "Very High"}

    def test_probability_changes_with_contract(self, high_risk_customer):
        """Switching from month-to-month to two-year should lower churn risk."""
        risky = predict_churn(high_risk_customer)

        safe_version = high_risk_customer.copy()
        safe_version["Contract"] = "Two year"
        safer = predict_churn(safe_version)

        assert safer["churn_probability"] < risky["churn_probability"], (
            "Two-year contract should reduce churn probability"
        )


# ═══════════════════════════════════════════════════════════════════════════
#  RISK LEVEL CLASSIFICATION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestRiskLevels:
    """risk_level is a relative band (OOF score quantiles); retention_flag is
    the decision at the threshold. The two are returned separately."""

    BANDS: ClassVar[dict] = {
        "labels": ["Low", "Medium", "High", "Very High"],
        "cutoffs": [0.12, 0.35, 0.60],
    }

    @pytest.mark.parametrize("proba,expected_level", [
        (0.05, "Low"),
        (0.12, "Medium"),      # a score equal to a cutoff goes to the upper band
        (0.30, "Medium"),
        (0.35, "High"),
        (0.59, "High"),
        (0.60, "Very High"),
        (0.99, "Very High"),
    ])
    def test_bands_come_from_metadata_cutoffs(self, proba, expected_level):
        assert risk_level_for(proba, 0.5, self.BANDS) == expected_level

    def test_band_does_not_depend_on_threshold(self):
        assert risk_level_for(0.30, 0.1, self.BANDS) == risk_level_for(0.30, 0.9, self.BANDS)

    @pytest.mark.parametrize("proba_factor,expected_level", [
        (0.25, "Low"),
        (0.75, "Medium"),
        (1.25, "High"),
        (1.75, "Very High"),
    ])
    def test_legacy_fallback_without_risk_bands(self, proba_factor, expected_level):
        threshold = 0.2
        assert risk_level_for(threshold * proba_factor, threshold, None) == expected_level

    def test_retention_flag_matches_threshold(self, high_risk_customer, low_risk_customer):
        for customer in (high_risk_customer, low_risk_customer):
            result = predict_churn(customer)
            threshold = get_decision_threshold()
            assert result["decision_threshold"] == pytest.approx(threshold, abs=1e-4)
            assert result["retention_flag"] == (result["churn_probability"] >= threshold - 1e-4)
        assert predict_churn(high_risk_customer)["retention_flag"] is True

    def test_predict_uses_metadata_bands(self, high_risk_customer, monkeypatch):
        import app.churn_service as svc

        everything_low = {"labels": ["Low", "Medium", "High", "Very High"],
                          "cutoffs": [0.999, 0.9995, 0.9999]}
        monkeypatch.setattr(svc, "get_risk_bands", lambda: everything_low)
        result = predict_churn(high_risk_customer)
        assert result["risk_level"] == "Low"
        # The band is descriptive only: the action flag still follows the threshold.
        assert result["retention_flag"] is True


class TestModelWhatIf:
    """model_what_if re-scores with one field changed; labelled not causal."""

    def test_scenarios_cover_other_contracts(self, high_risk_customer):
        scenarios = model_what_if(high_risk_customer)
        assert {s["to_value"] for s in scenarios} == {"One year", "Two year"}
        assert all(s["from_value"] == "Month-to-month" for s in scenarios)
        assert all(s["label"] == "model what-if (not causal)" for s in scenarios)

    def test_delta_matches_rescore(self, high_risk_customer):
        base = predict_churn(high_risk_customer)["churn_probability"]
        for s in model_what_if(high_risk_customer):
            rescored = predict_churn({**high_risk_customer, s["field"]: s["to_value"]})
            assert s["churn_probability"] == pytest.approx(rescored["churn_probability"], abs=1e-4)
            assert s["delta_pp"] == pytest.approx((rescored["churn_probability"] - base) * 100, abs=0.06)

    def test_included_in_prediction(self, low_risk_customer):
        result = predict_churn(low_risk_customer)
        assert {s["to_value"] for s in result["model_what_if"]} == {"Month-to-month", "One year"}


# ═══════════════════════════════════════════════════════════════════════════
#  MANUAL RISK FACTOR TESTS (fallback)
# ═══════════════════════════════════════════════════════════════════════════


class TestManualRiskFactors:
    """Tests for _detect_risk_factors() — the EDA-based fallback."""

    def test_month_to_month_flagged(self):
        """Month-to-month contract should be flagged."""
        factors = _detect_risk_factors({"Contract": "Month-to-month"}, 0.7)
        assert any("Month-to-month" in f for f in factors)

    def test_two_year_not_flagged(self):
        """Two-year contract should NOT trigger the contract risk factor."""
        factors = _detect_risk_factors({"Contract": "Two year"}, 0.7)
        assert not any("Month-to-month" in f for f in factors)

    def test_fiber_optic_flagged(self):
        """Fiber optic internet should be flagged."""
        factors = _detect_risk_factors({"InternetService": "Fiber optic"}, 0.7)
        assert any("Fiber optic" in f for f in factors)

    def test_electronic_check_flagged(self):
        """Electronic check payment should be flagged."""
        factors = _detect_risk_factors({"PaymentMethod": "Electronic check"}, 0.7)
        assert any("Electronic check" in f for f in factors)

    def test_short_tenure_flagged(self):
        """Tenure < 12 months should be flagged."""
        factors = _detect_risk_factors({"tenure": 5}, 0.7)
        assert any("tenure" in f.lower() for f in factors)

    def test_long_tenure_not_flagged(self):
        """Tenure >= 12 months should NOT trigger the tenure risk factor."""
        factors = _detect_risk_factors({"tenure": 24}, 0.3)
        assert not any("Short tenure" in f for f in factors)

    def test_high_charges_flagged(self):
        """MonthlyCharges > 70 should be flagged."""
        factors = _detect_risk_factors({"MonthlyCharges": 85}, 0.7)
        assert any("charges" in f.lower() for f in factors)

    def test_low_charges_not_flagged(self):
        """MonthlyCharges <= 70 should NOT trigger the charges risk factor."""
        factors = _detect_risk_factors({"MonthlyCharges": 50}, 0.3)
        assert not any("High monthly charges" in f for f in factors)

    def test_no_tech_support_flagged(self):
        """No tech support with internet service should be flagged."""
        factors = _detect_risk_factors(
            {"TechSupport": "No", "InternetService": "DSL"}, 0.7
        )
        assert any("tech support" in f.lower() for f in factors)

    def test_no_tech_support_without_internet_not_flagged(self):
        """No tech support WITHOUT internet should NOT be flagged."""
        factors = _detect_risk_factors(
            {"TechSupport": "No", "InternetService": "No"}, 0.7
        )
        assert not any("tech support" in f.lower() for f in factors)

    def test_returns_empty_for_safe_customer(self):
        """A safe customer profile should return no risk factors."""
        factors = _detect_risk_factors({
            "Contract": "Two year",
            "InternetService": "No",
            "PaymentMethod": "Bank transfer (automatic)",
            "tenure": 60,
            "MonthlyCharges": 30,
            "TechSupport": "Yes",
            "OnlineSecurity": "Yes",
            "PaperlessBilling": "No",
            "Dependents": "Yes",
            "Partner": "Yes",
        }, 0.1)
        assert factors == []


# ═══════════════════════════════════════════════════════════════════════════
#  SHAP FORMATTER TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestFormatShapFactor:
    """Tests for _format_shap_factor(): human-readable SHAP descriptions."""

    def test_binary_feature_yes(self):
        """Binary feature with value 1 should show 'Yes'."""
        result = _format_shap_factor("InternetService_fiber optic", 0.15, 1.0)
        assert "Yes" in result
        assert "increases" in result

    def test_binary_feature_no(self):
        """Binary feature with value 0 should show 'No'."""
        result = _format_shap_factor("Contract_two year", -0.20, 0.0)
        assert "No" in result
        assert "decreases" in result

    def test_tenure_shows_months(self):
        """Tenure should display value in months."""
        result = _format_shap_factor("tenure", 0.10, 6.0)
        assert "6 months" in result

    def test_charges_show_dollar(self):
        """MonthlyCharges should display a dollar sign."""
        result = _format_shap_factor("MonthlyCharges", 0.05, 85.0)
        assert "$" in result

    def test_positive_shap_says_increases(self):
        """Positive SHAP value should say 'increases risk'."""
        result = _format_shap_factor("tenure", 0.10, 3.0)
        assert "increases" in result

    def test_negative_shap_says_decreases(self):
        """Negative SHAP value should say 'decreases risk'."""
        result = _format_shap_factor("tenure", -0.15, 60.0)
        assert "decreases" in result

    def test_percentage_points_are_included(self):
        """SHAP values are probability units, shown as percentage points."""
        result = _format_shap_factor("tenure", 0.123, 12.0)
        assert "12.3 percentage points" in result
        assert "%" not in result

    def test_worded_as_model_attribution(self):
        """Factors describe the model's score, not a causal effect on churn."""
        result = _format_shap_factor("tenure", 0.123, 12.0)
        assert "model's churn score" in result
        assert "vs. the average customer" in result
        assert "churn probability by" not in result

    def test_uses_human_label(self):
        """Should use the human-readable label, not the technical column name."""
        result = _format_shap_factor("InternetService_fiber optic", 0.1, 1.0)
        assert "Fiber optic internet" in result

    def test_total_services_shows_count(self):
        """TotalServices should display as an integer count."""
        result = _format_shap_factor("TotalServices", -0.05, 6.0)
        assert "6" in result
        assert "Total active services" in result


# ═══════════════════════════════════════════════════════════════════════════
#  CUSTOMER SUMMARY TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestBuildCustomerSummary:
    """Tests for _build_customer_summary(): text for GPT context."""

    def test_returns_string(self, high_risk_customer):
        """Summary must be a non-empty string."""
        result = _build_customer_summary(high_risk_customer)
        assert isinstance(result, str)
        assert len(result) > 50

    def test_contains_key_fields(self, high_risk_customer):
        """Summary should mention tenure, contract, and charges."""
        result = _build_customer_summary(high_risk_customer)
        assert "tenure" in result
        assert "contract" in result
        assert "monthly" in result.lower()

    def test_contains_customer_values(self, high_risk_customer):
        """Summary should include the actual customer values."""
        result = _build_customer_summary(high_risk_customer)
        assert "3" in result         # tenure
        assert "75" in result        # monthly charges
        assert "Month-to-month" in result


# ═══════════════════════════════════════════════════════════════════════════
#  MODEL METADATA TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestModelMetadata:
    """Tests for get_model_metadata(): loads saved performance info."""

    def test_returns_dict(self):
        """Metadata must be a dictionary."""
        meta = get_model_metadata()
        assert isinstance(meta, dict)

    def test_contains_required_keys(self):
        """Metadata should include model type, components, and metrics."""
        meta = get_model_metadata()
        assert "model_type" in meta
        assert "ensemble_components" in meta
        assert "test_roc_auc" in meta

    def test_roc_auc_is_reasonable(self):
        """Stored ROC-AUC should be between 0.5 and 1.0 (better than random)."""
        meta = get_model_metadata()
        assert 0.5 < meta["test_roc_auc"] <= 1.0

    def test_contains_lineage(self):
        """The bundle's lineage is part of the served metadata."""
        meta = get_model_metadata()
        for key in ("model_version", "training_date", "git_sha", "data_sha256",
                    "library_versions", "feature_names"):
            assert key in meta, key
        assert meta["model_version"] == get_model_version()
        assert meta["feature_names"] == FEATURE_COLUMNS
