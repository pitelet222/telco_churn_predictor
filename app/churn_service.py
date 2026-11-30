"""
Churn Prediction Service
Loads the trained ensemble model + scaler and exposes a predict function
that returns churn probability, a relative risk band and the binary retention
flag for a single customer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.explainer import BACKGROUND_FILENAME, EnsembleExplainer, Explanation
from config import settings
from log_config import get_logger
from src.calibration import apply_calibration
from src.data_preprocessing import FEATURE_COLUMNS, transform_record
from src.risk_bands import assign_risk_level, legacy_risk_level

logger = get_logger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = settings.MODELS_DIR

# ── Feature schema ──────────────────────────────────────────────────────────
# FEATURE_COLUMNS is defined once in src.data_preprocessing (shared with the
# training pipeline) and re-exported here.

# Values used for any field a caller omits (the API schema requires all of
# them; the Streamlit chatbot may send partial profiles).
DEFAULT_CUSTOMER: dict[str, Any] = {
    "gender": "Male",
    "SeniorCitizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "tenure": 0,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaymentMethod": "Electronic check",
    "PaperlessBilling": "No",
    "MonthlyCharges": 0.0,
    "TotalCharges": 0.0,
}

# ── Human-readable input fields (what the chatbot collects) ─────────────────
CUSTOMER_FIELDS = {
    "gender":            {"type": "select",  "options": ["Male", "Female"], "label": "Gender"},
    "SeniorCitizen":     {"type": "select",  "options": ["No", "Yes"],     "label": "Senior Citizen"},
    "Partner":           {"type": "select",  "options": ["No", "Yes"],     "label": "Has Partner"},
    "Dependents":        {"type": "select",  "options": ["No", "Yes"],     "label": "Has Dependents"},
    "tenure":            {"type": "number",  "min": 0, "max": 72,         "label": "Tenure (months)"},
    "PhoneService":      {"type": "select",  "options": ["No", "Yes"],     "label": "Phone Service"},
    "MultipleLines":     {"type": "select",  "options": ["No", "Yes", "No phone service"], "label": "Multiple Lines"},
    "InternetService":   {"type": "select",  "options": ["DSL", "Fiber optic", "No"], "label": "Internet Service"},
    "OnlineSecurity":    {"type": "select",  "options": ["No", "Yes", "No internet service"], "label": "Online Security"},
    "OnlineBackup":      {"type": "select",  "options": ["No", "Yes", "No internet service"], "label": "Online Backup"},
    "DeviceProtection":  {"type": "select",  "options": ["No", "Yes", "No internet service"], "label": "Device Protection"},
    "TechSupport":       {"type": "select",  "options": ["No", "Yes", "No internet service"], "label": "Tech Support"},
    "StreamingTV":       {"type": "select",  "options": ["No", "Yes", "No internet service"], "label": "Streaming TV"},
    "StreamingMovies":   {"type": "select",  "options": ["No", "Yes", "No internet service"], "label": "Streaming Movies"},
    "Contract":          {"type": "select",  "options": ["Month-to-month", "One year", "Two year"], "label": "Contract Type"},
    "PaymentMethod":     {"type": "select",  "options": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], "label": "Payment Method"},
    "PaperlessBilling":  {"type": "select",  "options": ["No", "Yes"],     "label": "Paperless Billing"},
    "MonthlyCharges":    {"type": "number",  "min": 0, "max": 200,        "label": "Monthly Charges ($)"},
    "TotalCharges":      {"type": "number",  "min": 0, "max": 10000,      "label": "Total Charges ($)"},
}


# ── Singleton model loader ──────────────────────────────────────────────────
_models = None
_scaler = None
_metadata = None
_explainer = None


def _load_artifacts():
    """Load individual models, scaler, and metadata once (cached).
    We load the 3 component models separately instead of the VotingClassifier
    to avoid scikit-learn version mismatch issues.
    """
    global _models, _scaler, _metadata
    if _models is None:
        logger.info("Loading model artifacts from %s", MODELS_DIR)
        _models = {
            "lr": joblib.load(MODELS_DIR / "logistic_regression.pkl"),
            "gb": joblib.load(MODELS_DIR / "gradient_boosting.pkl"),
            "cat": joblib.load(MODELS_DIR / "catboost_model.pkl"),
        }
        _scaler = joblib.load(MODELS_DIR / "scaler.pkl")
        with open(MODELS_DIR / "model_metadata.json") as f:
            _metadata = json.load(f)
        logger.info("All artifacts loaded successfully")
    return _models, _scaler, _metadata


# ── Decision threshold ──────────────────────────────────────────────────────
_threshold_cache: tuple[float | None, float] | None = None  # (override, resolved)


def resolve_decision_threshold(metadata: dict[str, Any] | None, override: float | None) -> float:
    """Return the serving cutoff: the trained value, unless explicitly overridden.

    ``metadata["decision_threshold"]`` is written by src/train.py (cost-optimal
    on out-of-fold training predictions). ``override`` is
    ``settings.CHURN_THRESHOLD``; when set it wins, and a warning is logged if
    it differs from the trained value. Metadata written before
    ``decision_threshold`` existed falls back to
    ``threshold_analysis["threshold"]`` with a warning (that value was tuned
    on the test set; retrain to replace it).
    """
    metadata = metadata or {}
    trained = metadata.get("decision_threshold")
    if trained is None:
        legacy = (metadata.get("threshold_analysis") or {}).get("threshold")
        if legacy is not None:
            logger.warning(
                "model_metadata.json has no decision_threshold; using legacy "
                "threshold_analysis.threshold=%.4f. Retrain (python -m src.train) "
                "to get an out-of-fold threshold.", legacy,
            )
            trained = legacy

    if override is not None:
        if trained is None:
            logger.warning(
                "CHURN_THRESHOLD=%.4f is set and the model metadata has no "
                "decision_threshold; using the override.", override,
            )
        elif not np.isclose(override, trained):
            logger.warning(
                "CHURN_THRESHOLD=%.4f overrides the trained decision_threshold=%.4f "
                "from model_metadata.json.", override, trained,
            )
        return float(override)

    if trained is None:
        raise RuntimeError(
            "No decision threshold: model_metadata.json lacks decision_threshold. "
            "Retrain with `python -m src.train` or set CHURN_THRESHOLD."
        )
    return float(trained)


def get_decision_threshold() -> float:
    """Serving decision threshold (metadata, or the CHURN_THRESHOLD override).

    Resolved once per override value so the mismatch warning is logged once,
    not on every prediction.
    """
    global _threshold_cache
    override = settings.CHURN_THRESHOLD
    if _threshold_cache is None or _threshold_cache[0] != override:
        _, _, metadata = _load_artifacts()
        _threshold_cache = (override, resolve_decision_threshold(metadata, override))
    return _threshold_cache[1]


# ── Risk bands ──────────────────────────────────────────────────────────────
_legacy_band_warned = False


def get_risk_bands() -> dict[str, Any] | None:
    """OOF score-quantile band cutoffs from model_metadata.json, or None."""
    _, _, metadata = _load_artifacts()
    bands = (metadata or {}).get("risk_bands") or None
    if bands and bands.get("labels") and bands.get("cutoffs"):
        return bands
    return None


def risk_level_for(proba: float, threshold: float, risk_bands: dict[str, Any] | None) -> str:
    """Relative risk band for a served probability.

    Uses the out-of-fold score quantiles stored by src/train.py
    (``risk_bands``). Metadata written before those existed falls back to the
    old multiples-of-threshold rule, with a one-time warning.
    """
    global _legacy_band_warned
    if risk_bands is not None:
        return assign_risk_level(proba, risk_bands)
    if not _legacy_band_warned:
        logger.warning(
            "model_metadata.json has no risk_bands; using legacy threshold-multiple "
            "bands. Retrain (python -m src.train) to get OOF quantile bands."
        )
        _legacy_band_warned = True
    return legacy_risk_level(proba, threshold)


# Order of the served components and their names in model_metadata.json.
_COMPONENT_NAMES = {
    "lr": "Logistic Regression",
    "gb": "Gradient Boosting",
    "cat": "CatBoost",
}


def get_ensemble_weights() -> dict[str, float]:
    """Soft-voting weights per component, from model_metadata.json.

    Falls back to equal weights when the metadata does not list them.
    """
    models, _, metadata = _load_artifacts()
    names = (metadata or {}).get("ensemble_components")
    weights = (metadata or {}).get("weights")
    if names and weights and len(names) == len(weights):
        by_name = dict(zip(names, weights, strict=True))
        raw = {key: float(by_name[name]) for key, name in _COMPONENT_NAMES.items() if name in by_name}
        if set(raw) == set(models):
            total = sum(raw.values())
            return {key: w / total for key, w in raw.items()}
    return {key: 1.0 / len(models) for key in models}


def _load_background() -> pd.DataFrame:
    """Scaled SHAP background rows persisted by src/train.py."""
    path = MODELS_DIR / BACKGROUND_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; retrain (python -m src.train) to write the SHAP background set"
        )
    background = pd.read_csv(path)
    missing = set(FEATURE_COLUMNS) - set(background.columns)
    if missing:
        raise ValueError(f"{path} lacks feature columns: {sorted(missing)}")
    return background[FEATURE_COLUMNS]


def get_explainer() -> EnsembleExplainer:
    """SHAP explainer for the served ensemble (built once, then cached).

    The API builds it at startup (api/main.py lifespan). It raises if shap
    cannot be imported (e.g. Windows Application Control blocks its native
    extension) or the background file is missing; predict_churn then falls
    back to the manual risk rules.
    """
    global _explainer
    if _explainer is None:
        logger.info("Initialising SHAP ensemble explainer...")
        models, _, _ = _load_artifacts()
        _explainer = EnsembleExplainer(models, get_ensemble_weights(), _load_background())
        logger.info("SHAP explainer ready")
    return _explainer


# ── Feature encoding (shared with training) ─────────────────────────────────
def _encode_customer(raw: dict) -> pd.DataFrame:
    """
    Convert a human-readable customer dict into the model feature vector.

    Missing fields are filled from DEFAULT_CUSTOMER, then the record goes
    through src.data_preprocessing.transform_record, the same transform that
    builds the training data, so there is no separate serving encoder to
    drift from training.
    """
    record = {**DEFAULT_CUSTOMER, **{k: v for k, v in raw.items() if v is not None}}
    return transform_record(record)


# ── Scoring ─────────────────────────────────────────────────────────────────
def _score(customer_data: dict) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    """Served ensemble P(churn) plus the unscaled and scaled feature rows."""
    models, scaler, metadata = _load_artifacts()
    if scaler is None:
        raise RuntimeError("Scaler failed to load from artifacts")
    features = _encode_customer(customer_data)
    features_scaled = pd.DataFrame(
        scaler.transform(features), columns=features.columns
    )
    # Soft voting: weighted average of the components' P(churn)
    weights = get_ensemble_weights()
    proba = float(sum(
        weights[name] * m.predict_proba(features_scaled)[0][1]
        for name, m in models.items()
    ))
    # Single post-averaging calibrator, only if training found one was needed
    # (model_metadata.json -> calibration.applied; see src/calibration.py).
    proba = float(apply_calibration(proba, (metadata or {}).get("calibration")))
    return proba, features, features_scaled


# Fields re-scored by model_what_if, and the alternative values tried.
WHAT_IF_FIELDS: dict[str, list[str]] = {
    "Contract": ["Month-to-month", "One year", "Two year"],
}

WHAT_IF_LABEL = "model what-if (not causal)"


def model_what_if(customer_data: dict, base_proba: float | None = None) -> list[dict[str, Any]]:
    """Re-score the customer with one field changed at a time.

    This is a property of the predictive model, NOT a causal effect: every
    other field (tenure, charges, ...) is held fixed, and the model learned
    associations from observational data (customers who chose longer
    contracts differ in many unrecorded ways). Measuring the real effect of
    an offer needs an A/B test or an uplift model trained on treatment data.
    """
    record = {**DEFAULT_CUSTOMER, **{k: v for k, v in customer_data.items() if v is not None}}
    if base_proba is None:
        base_proba, _, _ = _score(record)
    scenarios = []
    for field, options in WHAT_IF_FIELDS.items():
        current = record.get(field)
        for value in options:
            if value == current:
                continue
            proba, _, _ = _score({**record, field: value})
            scenarios.append({
                "field": field,
                "from_value": str(current),
                "to_value": value,
                "churn_probability": round(proba, 4),
                "delta_pp": round((proba - base_proba) * 100, 1),
                "label": WHAT_IF_LABEL,
            })
    return scenarios


# ── Public API ──────────────────────────────────────────────────────────────
def predict_churn(customer_data: dict) -> dict:
    """
    Predict churn probability for a single customer.

    Parameters
    ----------
    customer_data : dict
        Human-readable customer attributes (see CUSTOMER_FIELDS).

    Returns
    -------
    dict with keys:
        churn_probability  – float 0-1 (served ensemble score)
        risk_level         – "Low" / "Medium" / "High" / "Very High": band of
                             the score within the out-of-fold training score
                             distribution (model_metadata.json -> risk_bands)
        retention_flag     – bool, churn_probability >= decision_threshold
                             (the cost-optimal action cutoff)
        decision_threshold – float, the cutoff used for retention_flag
        risk_factors       – list[str] SHAP attributions (associations, not causes)
        risk_source        – "shap" or "manual"
        model_what_if      – list[dict] re-scores with one field changed
                             (model what-if, not causal)
        customer_summary   – str
    """
    proba, features, features_scaled = _score(customer_data)

    # Two separate outputs: the relative band (OOF score quantiles) and the
    # binary decision at the trained threshold (CHURN_THRESHOLD overrides).
    threshold = get_decision_threshold()
    risk = risk_level_for(proba, threshold, get_risk_bands())
    retention_flag = bool(proba >= threshold)

    # Detect key risk factors using SHAP (model-based),
    # with fallback to manual rules if SHAP fails.
    try:
        risk_factors = _detect_risk_factors_shap(features_scaled, features)
        risk_source = "shap"
        logger.debug("SHAP risk factors computed (%d factors)", len(risk_factors))
    except Exception as exc:  # noqa: BLE001 - any SHAP failure falls back to manual rules
        risk_factors = _detect_risk_factors(customer_data, proba)
        risk_source = "manual"
        logger.warning("SHAP failed, using manual fallback: %s", exc)

    logger.info(
        "Prediction complete: probability=%.4f, risk=%s, flag=%s, source=%s",
        proba, risk, retention_flag, risk_source,
    )

    return {
        "churn_probability": round(float(proba), 4),
        "risk_level": risk,
        "retention_flag": retention_flag,
        "decision_threshold": round(float(threshold), 4),
        "risk_factors": risk_factors,
        "risk_source": risk_source,
        "model_what_if": model_what_if(customer_data, proba),
        "customer_summary": _build_customer_summary(customer_data),
    }


# ── SHAP-based risk factor detection ────────────────────────────────────────

# Human-readable names for each encoded feature column.
_FEATURE_LABELS: dict[str, str] = {
    "gender":                                "Gender (Male)",
    "SeniorCitizen":                         "Senior citizen",
    "Partner":                               "Has partner",
    "Dependents":                            "Has dependents",
    "tenure":                                "Customer tenure",
    "PhoneService":                          "Phone service",
    "PaperlessBilling":                      "Paperless billing",
    "MonthlyCharges":                        "Monthly charges",
    "TotalCharges":                          "Total charges",
    "MultipleLines_no phone service":        "No phone service (multiple lines)",
    "MultipleLines_yes":                     "Multiple lines",
    "OnlineSecurity_no internet service":    "No internet service (online security)",
    "OnlineSecurity_yes":                    "Online security",
    "OnlineBackup_no internet service":      "No internet service (online backup)",
    "OnlineBackup_yes":                      "Online backup",
    "DeviceProtection_no internet service":  "No internet service (device protection)",
    "DeviceProtection_yes":                  "Device protection",
    "TechSupport_no internet service":       "No internet service (tech support)",
    "TechSupport_yes":                       "Tech support",
    "StreamingTV_no internet service":       "No internet service (streaming TV)",
    "StreamingTV_yes":                       "Streaming TV",
    "StreamingMovies_no internet service":   "No internet service (streaming movies)",
    "StreamingMovies_yes":                   "Streaming movies",
    "InternetService_fiber optic":           "Fiber optic internet",
    "InternetService_no":                    "No internet service",
    "Contract_one year":                     "One-year contract",
    "Contract_two year":                     "Two-year contract",
    "PaymentMethod_credit card (automatic)": "Credit card payment (automatic)",
    "PaymentMethod_electronic check":        "Electronic check payment",
    "PaymentMethod_mailed check":            "Mailed check payment",
    "AvgMonthlyCharges":                     "Average monthly charges",
    "TenureGroup_1-2yr":                     "Tenure 1-2 years",
    "TenureGroup_2-4yr":                     "Tenure 2-4 years",
    "TenureGroup_4-6yr":                     "Tenure 4-6 years",
    "TotalServices":                         "Total active services",
}


def _format_shap_factor(feature: str, shap_value: float, feat_value: float) -> str:
    """Convert a SHAP result into a human-readable risk factor string.

    Parameters
    ----------
    feature    : encoded column name (e.g. "Contract_two year")
    shap_value : SHAP contribution in probability units (0.05 = +5 percentage
                 points of churn probability; positive pushes toward churn)
    feat_value : raw feature value for this customer
    """
    label = _FEATURE_LABELS.get(feature, feature)
    pp = abs(shap_value) * 100
    # Worded as an attribution of the model's score (vs. the background
    # average), not as an effect of changing the feature for this customer.
    direction = "increases" if shap_value > 0 else "decreases"
    effect = (
        f"{direction} the model's churn score by {pp:.1f} percentage points "
        "vs. the average customer"
    )

    # For binary features interpret the 0/1 value
    if feat_value in (0.0, 1.0) and feature not in (
        "tenure", "MonthlyCharges", "TotalCharges",
        "AvgMonthlyCharges", "TotalServices",
    ):
        status = "Yes" if feat_value == 1 else "No"
        return f"{label}: {status} — {effect}"

    # For numeric features include the value
    if feature == "tenure":
        return f"{label}: {int(feat_value)} months — {effect}"
    if feature in ("MonthlyCharges", "TotalCharges", "AvgMonthlyCharges"):
        return f"{label}: ${feat_value:,.2f} — {effect}"
    if feature == "TotalServices":
        return f"{label}: {int(feat_value)} — {effect}"

    return f"{label} — {effect}"


def explain_customer(customer_data: dict) -> Explanation:
    """SHAP explanation of the served ensemble probability for one customer.

    ``base_value + values.sum()`` equals the probability returned by
    predict_churn (values are in probability units). Requires shap.
    """
    _, scaler, _ = _load_artifacts()
    features = _encode_customer(customer_data)
    features_scaled = pd.DataFrame(scaler.transform(features), columns=features.columns)
    return get_explainer().explain(features_scaled)[0]


def _detect_risk_factors_shap(
    features_scaled: pd.DataFrame,
    features_df: pd.DataFrame,
    top_n: int = settings.SHAP_TOP_N,
) -> list[str]:
    """Use SHAP to find the features that most influence THIS prediction.

    The SHAP values explain the whole served ensemble (LR + GB + CatBoost,
    weighted as in model_metadata.json) in probability units, so each
    factor's number is its contribution in percentage points of churn
    probability relative to the background average.

    Parameters
    ----------
    features_scaled : scaled single-row feature frame (scaler.transform output)
    features_df     : unscaled DataFrame (to display original values)
    top_n           : how many top risk factors to return

    Returns
    -------
    list[str]  human-readable risk factor descriptions
    """
    explanation = get_explainer().explain(features_scaled)[0]

    impacts = pd.DataFrame({
        "feature": explanation.feature_names,
        "shap_value": explanation.values,
        "feat_value": features_df[explanation.feature_names].iloc[0].values,
    })
    impacts["abs_impact"] = impacts["shap_value"].abs()
    top = impacts.sort_values("abs_impact", ascending=False).head(top_n)

    return [
        _format_shap_factor(row["feature"], row["shap_value"], row["feat_value"])
        for _, row in top.iterrows()
    ]


# ── Fallback: manual heuristic rules ────────────────────────────────────────

def _detect_risk_factors(data: dict, proba: float) -> list[str]:
    """Heuristic risk-factor detection based on known EDA insights.

    Kept as a fallback in case SHAP computation fails.
    """
    factors = []
    if data.get("Contract", "") == "Month-to-month":
        factors.append("Month-to-month contract (highest churn segment)")
    if data.get("InternetService", "") == "Fiber optic":
        factors.append("Fiber optic internet (higher churn vs DSL)")
    if data.get("PaymentMethod", "") == "Electronic check":
        factors.append("Electronic check payment (correlated with churn)")
    if float(data.get("tenure", 0)) < 12:
        factors.append(f"Short tenure ({data.get('tenure', 0)} months)")
    if float(data.get("MonthlyCharges", 0)) > 70:
        factors.append(f"High monthly charges (${data.get('MonthlyCharges', 0)})")
    if data.get("TechSupport", "No") == "No" and data.get("InternetService", "") != "No":
        factors.append("No tech support")
    if data.get("OnlineSecurity", "No") == "No" and data.get("InternetService", "") != "No":
        factors.append("No online security")
    if data.get("PaperlessBilling", "No") == "Yes":
        factors.append("Paperless billing enabled")
    if data.get("Dependents", "No") == "No" and data.get("Partner", "No") == "No":
        factors.append("No partner or dependents (less sticky)")
    return factors


def _build_customer_summary(data: dict) -> str:
    """One-paragraph summary of customer profile for LLM context."""
    tenure = data.get("tenure", 0)
    monthly = data.get("MonthlyCharges", 0)
    total = data.get("TotalCharges", 0)
    contract = data.get("Contract", "Month-to-month")
    inet = data.get("InternetService", "No")
    return (
        f"Customer profile: tenure={tenure} months, contract={contract}, "
        f"internet={inet}, monthly=${monthly}, total=${total}, "
        f"payment={data.get('PaymentMethod','N/A')}, "
        f"services: phone={data.get('PhoneService','No')}, "
        f"security={data.get('OnlineSecurity','No')}, "
        f"backup={data.get('OnlineBackup','No')}, "
        f"techsupport={data.get('TechSupport','No')}, "
        f"streaming={data.get('StreamingTV','No')}/{data.get('StreamingMovies','No')}."
    )


def get_model_metadata() -> dict[str, Any]:
    """Return model metadata (performance, training date, etc.)."""
    _, _, metadata = _load_artifacts()
    if metadata is None:
        raise RuntimeError("Model metadata not loaded")
    return metadata
