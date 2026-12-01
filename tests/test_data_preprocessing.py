"""
Tests for src/data_preprocessing.py, the single raw -> feature transform
shared by training (src.prepare) and serving (app.churn_service).

The parity tests are the guard against train/serve skew: the transform must
reproduce the committed processed CSV for every raw row, both as one batch
and one record at a time (the way the API calls it).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.data_preprocessing import (
    FEATURE_COLUMNS,
    PROCESSED_COLUMNS,
    RAW_FEATURE_COLUMNS,
    build_processed,
    transform,
    transform_record,
)
from src.prepare import DEFAULT_RAW_PATH, prepare

PROCESSED_PATH = settings.DATA_PATH


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return pd.read_csv(DEFAULT_RAW_PATH)


@pytest.fixture(scope="module")
def processed_df() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_PATH)


@pytest.fixture
def base_record() -> dict:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 5,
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
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 50.0,
        "TotalCharges": "250",
    }


# ── Parity with the training data ──────────────────────────────────────────


class TestParity:
    def test_feature_columns_match_processed_csv(self, processed_df):
        assert list(processed_df.columns) == PROCESSED_COLUMNS
        assert [c for c in processed_df.columns if c != "Churn"] == FEATURE_COLUMNS
        assert len(FEATURE_COLUMNS) == 35

    def test_batch_transform_matches_processed_csv(self, raw_df, processed_df):
        """Shared transform of every raw row == processed CSV feature columns."""
        features = transform(raw_df).reset_index(drop=True)
        pd.testing.assert_frame_equal(
            features, processed_df[FEATURE_COLUMNS], check_dtype=False
        )

    def test_single_record_transform_matches_processed_csv(self, raw_df, processed_df):
        """Row-by-row (serving path) == batch == processed CSV, for all raw rows."""
        records = raw_df[RAW_FEATURE_COLUMNS].to_dict(orient="records")
        rows = pd.concat([transform_record(r) for r in records], ignore_index=True)
        np.testing.assert_allclose(
            rows.to_numpy(dtype=float),
            processed_df[FEATURE_COLUMNS].to_numpy(dtype=float),
            rtol=0,
            atol=1e-9,
        )

    def test_prepare_reproduces_processed_csv_bytes(self, tmp_path: Path):
        """`python -m src.prepare` regenerates the committed CSV byte-for-byte."""
        out = tmp_path / "processed.csv"
        prepare(DEFAULT_RAW_PATH, out)

        # Compare with normalized line endings: git may check the CSV out
        # with CRLF on Windows and LF elsewhere.
        def _norm(p: Path) -> bytes:
            return p.read_bytes().replace(b"\r\n", b"\n")

        assert _norm(out) == _norm(PROCESSED_PATH)

    def test_build_processed_keeps_customers_with_identical_features(self, raw_df):
        """drop_duplicates runs with customerID present: all 7,043 customers kept."""
        assert len(build_processed(raw_df)) == len(raw_df)


# ── Feature definitions ────────────────────────────────────────────────────


class TestTenureGroups:
    # Right-closed buckets, matching pd.cut(bins=[0, 12, 24, 48, 72]) in training.
    @pytest.mark.parametrize(
        "tenure, expected",
        [
            (0, (0, 0, 0)),
            (1, (0, 0, 0)),
            (12, (0, 0, 0)),
            (13, (1, 0, 0)),
            (24, (1, 0, 0)),
            (25, (0, 1, 0)),
            (48, (0, 1, 0)),
            (49, (0, 0, 1)),
            (72, (0, 0, 1)),
        ],
    )
    def test_boundaries(self, base_record, tenure, expected):
        row = transform_record({**base_record, "tenure": tenure})
        got = tuple(
            int(row[c].iloc[0])
            for c in ["TenureGroup_1-2yr", "TenureGroup_2-4yr", "TenureGroup_4-6yr"]
        )
        assert got == expected

    def test_tenure_above_72_stays_in_top_bucket(self, base_record):
        row = transform_record({**base_record, "tenure": 80})
        assert row["TenureGroup_4-6yr"].iloc[0] == 1


class TestTotalServices:
    def test_phone_service_not_counted(self, base_record):
        row = transform_record({**base_record, "PhoneService": "Yes"})
        assert row["TotalServices"].iloc[0] == 0

    def test_counts_seven_addons(self, base_record):
        all_on = {
            **base_record,
            "MultipleLines": "Yes",
            **{
                c: "Yes"
                for c in [
                    "OnlineSecurity",
                    "OnlineBackup",
                    "DeviceProtection",
                    "TechSupport",
                    "StreamingTV",
                    "StreamingMovies",
                ]
            },
        }
        assert transform_record(all_on)["TotalServices"].iloc[0] == 7


class TestSingleRecordEncoding:
    def test_single_row_keeps_full_schema(self, base_record):
        row = transform_record(base_record)
        assert list(row.columns) == FEATURE_COLUMNS
        assert row.shape == (1, 35)
        assert not row.isna().any().any()

    def test_blank_total_charges_becomes_zero(self, base_record):
        row = transform_record({**base_record, "tenure": 0, "TotalCharges": " "})
        assert row["TotalCharges"].iloc[0] == 0
        assert row["AvgMonthlyCharges"].iloc[0] == 0

    def test_yes_no_and_numeric_senior_citizen(self, base_record):
        assert (
            transform_record({**base_record, "SeniorCitizen": "Yes"})[
                "SeniorCitizen"
            ].iloc[0]
            == 1
        )
        assert (
            transform_record({**base_record, "SeniorCitizen": 1})["SeniorCitizen"].iloc[
                0
            ]
            == 1
        )
        assert (
            transform_record({**base_record, "SeniorCitizen": "No"})[
                "SeniorCitizen"
            ].iloc[0]
            == 0
        )

    def test_case_and_whitespace_insensitive(self, base_record):
        a = transform_record(base_record)
        b = transform_record(
            {**base_record, "Contract": " MONTH-TO-MONTH ", "gender": "female"}
        )
        pd.testing.assert_frame_equal(a, b)

    def test_unknown_category_raises(self, base_record):
        with pytest.raises(ValueError, match="Contract"):
            transform_record({**base_record, "Contract": "Three year"})

    def test_missing_column_raises(self, base_record):
        record = dict(base_record)
        del record["Contract"]
        with pytest.raises(ValueError, match="Missing raw column"):
            transform_record(record)

    def test_no_internet_forces_addons(self, base_record):
        row = transform_record(
            {**base_record, "InternetService": "No", "OnlineSecurity": "Yes"}
        )
        assert row["OnlineSecurity_no internet service"].iloc[0] == 1
        assert row["OnlineSecurity_yes"].iloc[0] == 0
        assert row["TotalServices"].iloc[0] == 0

    def test_no_phone_forces_multiple_lines(self, base_record):
        row = transform_record(
            {**base_record, "PhoneService": "No", "MultipleLines": "No"}
        )
        assert row["MultipleLines_no phone service"].iloc[0] == 1
