"""
Shared feature transform for the Telco Churn models.

This is the single definition of the raw -> model-feature mapping. It is used
by both the offline pipeline (``python -m src.prepare`` builds
``data/processed/telco_churn_cleaned.csv`` with it) and the online service
(``app/churn_service.py`` encodes each request with it), so training and
serving cannot drift apart.

It reproduces notebooks/02_data_cleaning.ipynb exactly, with one structural
difference: every categorical column is encoded against a *fixed* vocabulary
instead of ``pd.get_dummies`` on whatever values happen to be present. That
makes the output identical for 1 row or 7,043 rows, which ``get_dummies`` with
``drop_first=True`` is not (a single row would drop its only category).

Feature definitions (training definition, verified against the processed CSV):

- ``AvgMonthlyCharges`` = TotalCharges / tenure, with tenure 0 treated as 1.
- ``TenureGroup_*`` buckets are right-closed, as ``pd.cut`` with bins
  [0, 12, 24, 48, 72]: (0,12] -> 0-1yr (baseline, also tenure 0),
  (12,24] -> 1-2yr, (24,48] -> 2-4yr, (48,72] -> 4-6yr. Tenure above 72 is
  kept in 4-6yr rather than falling out of the bins.
- ``TotalServices`` counts the 7 add-on "_yes" dummies (MultipleLines and the
  6 internet add-ons). PhoneService is NOT counted.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

# ── Raw input schema ────────────────────────────────────────────────────────
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

# Columns encoded as 1/0 from yes/no (SeniorCitizen arrives as 0/1 in the raw
# data and as "Yes"/"No" from the app; both are accepted).
BINARY_COLUMNS = [
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]

INTERNET_ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
SERVICE_COLUMNS = ["MultipleLines", *INTERNET_ADDON_COLUMNS]

# Fixed vocabularies (lower-cased). The FIRST entry is the dropped baseline,
# matching get_dummies(drop_first=True) on the full training data, which
# drops the alphabetically first category.
CATEGORY_VOCAB: dict[str, list[str]] = {
    "MultipleLines": ["no", "no phone service", "yes"],
    **{col: ["no", "no internet service", "yes"] for col in INTERNET_ADDON_COLUMNS},
    "InternetService": ["dsl", "fiber optic", "no"],
    "Contract": ["month-to-month", "one year", "two year"],
    "PaymentMethod": [
        "bank transfer (automatic)",
        "credit card (automatic)",
        "electronic check",
        "mailed check",
    ],
}
GENDER_MAP = {"female": 0, "male": 1}
_YES_NO_MAP = {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0}

RAW_FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    *INTERNET_ADDON_COLUMNS,
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

# Tenure buckets: right-closed upper edges, baseline (0-1yr) dropped.
TENURE_BINS = [0, 12, 24, 48, 72]
TENURE_LABELS = ["0-1yr", "1-2yr", "2-4yr", "4-6yr"]

# ── Model feature schema (exact training column order) ─────────────────────
FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "PaperlessBilling",
    "MonthlyCharges",
    "TotalCharges",
    *[f"{col}_{cat}" for col in SERVICE_COLUMNS for cat in CATEGORY_VOCAB[col][1:]],
    *[
        f"{col}_{cat}"
        for col in ["InternetService", "Contract", "PaymentMethod"]
        for cat in CATEGORY_VOCAB[col][1:]
    ],
    "AvgMonthlyCharges",
    *[f"TenureGroup_{label}" for label in TENURE_LABELS[1:]],
    "TotalServices",
]
# Processed CSV layout: the target sits right after TotalCharges, as the
# notebook's column order left it.
PROCESSED_COLUMNS = [*FEATURE_COLUMNS[:9], TARGET_COLUMN, *FEATURE_COLUMNS[9:]]
TOTAL_SERVICES_COLUMNS = [f"{col}_yes" for col in SERVICE_COLUMNS]


# ── Helpers ─────────────────────────────────────────────────────────────────
def _normalize_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def _map_strict(
    series: pd.Series, mapping: Mapping[str, int], column: str
) -> pd.Series:
    normalized = _normalize_text(series)
    unknown = sorted(set(normalized) - set(mapping))
    if unknown:
        raise ValueError(f"Unknown value(s) for {column!r}: {unknown}")
    return normalized.map(mapping).astype(int)


def _check_vocab(series: pd.Series, column: str) -> None:
    unknown = sorted(set(series) - set(CATEGORY_VOCAB[column]))
    if unknown:
        raise ValueError(
            f"Unknown value(s) for {column!r}: {unknown}; expected one of {CATEGORY_VOCAB[column]}"
        )


def _to_numeric(series: pd.Series, column: str) -> pd.Series:
    if column == "TotalCharges":
        # Raw data has blank strings for brand-new customers (tenure 0).
        return (
            pd.to_numeric(series.astype(str).str.strip(), errors="coerce")
            .fillna(0)
            .astype(float)
        )
    values = pd.to_numeric(series, errors="coerce")
    if values.isna().any():
        raise ValueError(f"Non-numeric value(s) in {column!r}")
    return values


def _harmonize_services(cats: pd.DataFrame) -> pd.DataFrame:
    """Make add-on answers consistent with the parent service.

    In the training data an add-on is "no internet service" exactly when
    InternetService is "no" (same for MultipleLines / PhoneService). A request
    that contradicts this would be an impossible, out-of-distribution row, so
    the parent service wins. This is a no-op on the raw dataset (checked by
    tests/test_data_preprocessing.py).
    """
    cats = cats.copy()
    no_internet = cats["InternetService"] == "no"
    for col in INTERNET_ADDON_COLUMNS:
        cats.loc[no_internet, col] = "no internet service"
        cats.loc[~no_internet & (cats[col] == "no internet service"), col] = "no"
    no_phone = cats["PhoneService"] == 0
    cats.loc[no_phone, "MultipleLines"] = "no phone service"
    cats.loc[
        ~no_phone & (cats["MultipleLines"] == "no phone service"), "MultipleLines"
    ] = "no"
    return cats


def tenure_groups(tenure: pd.Series) -> pd.DataFrame:
    """One-hot TenureGroup dummies (baseline 0-1yr dropped), right-closed bins."""
    t = tenure.astype(float)
    return pd.DataFrame(
        {
            "TenureGroup_1-2yr": ((t > 12) & (t <= 24)).astype(int),
            "TenureGroup_2-4yr": ((t > 24) & (t <= 48)).astype(int),
            "TenureGroup_4-6yr": (t > 48).astype(int),
        },
        index=tenure.index,
    )


# ── Public API ──────────────────────────────────────────────────────────────
def transform(raw: pd.DataFrame) -> pd.DataFrame:
    """Map raw customer rows to the 35 model features, in training order.

    Works identically for any number of rows. Raises ``ValueError`` on a
    missing column or a category outside the fixed vocabulary.
    """
    missing = [col for col in RAW_FEATURE_COLUMNS if col not in raw.columns]
    if missing:
        raise ValueError(f"Missing raw column(s): {missing}")

    out = pd.DataFrame(index=raw.index)
    out["gender"] = _map_strict(raw["gender"], GENDER_MAP, "gender")
    for col in BINARY_COLUMNS:
        out[col] = _map_strict(raw[col], _YES_NO_MAP, col)
    for col in NUMERIC_COLUMNS:
        out[col] = _to_numeric(raw[col], col)

    cats = pd.DataFrame({col: _normalize_text(raw[col]) for col in CATEGORY_VOCAB})
    for col in CATEGORY_VOCAB:
        _check_vocab(cats[col], col)
    cats["PhoneService"] = out["PhoneService"]
    cats = _harmonize_services(cats)

    for col, vocab in CATEGORY_VOCAB.items():
        for cat in vocab[1:]:
            out[f"{col}_{cat}"] = (cats[col] == cat).astype(int)

    out["AvgMonthlyCharges"] = out["TotalCharges"] / out["tenure"].replace(0, 1)
    out = pd.concat([out, tenure_groups(out["tenure"])], axis=1)
    out["TotalServices"] = out[TOTAL_SERVICES_COLUMNS].sum(axis=1).astype(int)

    return out[FEATURE_COLUMNS]


def transform_record(record: Mapping[str, Any]) -> pd.DataFrame:
    """Transform a single raw record (dict) into a 1-row feature DataFrame."""
    return transform(pd.DataFrame([dict(record)]))


def build_processed(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw dataset (with ``Churn``) -> processed training table.

    Reproduces data/processed/telco_churn_cleaned.csv: the notebook's
    ``drop_duplicates`` (run while customerID is still present, so it only
    removes exact duplicate records: a no-op on this data; 22 distinct
    customers share identical feature values and must be kept), the feature
    transform, and Churn encoded as 1/0, in PROCESSED_COLUMNS order.
    """
    if TARGET_COLUMN not in raw.columns:
        raise ValueError(f"Raw data has no {TARGET_COLUMN!r} column")
    raw = raw.drop_duplicates()
    features = transform(raw)
    features[TARGET_COLUMN] = _map_strict(
        raw[TARGET_COLUMN], _YES_NO_MAP, TARGET_COLUMN
    )
    return features[PROCESSED_COLUMNS].reset_index(drop=True)


__all__ = [
    "CATEGORY_VOCAB",
    "FEATURE_COLUMNS",
    "PROCESSED_COLUMNS",
    "RAW_FEATURE_COLUMNS",
    "TARGET_COLUMN",
    "build_processed",
    "tenure_groups",
    "transform",
    "transform_record",
]
