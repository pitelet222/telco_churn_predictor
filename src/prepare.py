"""
Build the processed training table from the raw Telco dataset.

    python -m src.prepare                       # raw -> data/processed/telco_churn_cleaned.csv
    python -m src.prepare --raw in.csv --out out.csv

Replaces the hard-coded paths in notebooks/02_data_cleaning.ipynb with a
reproducible entrypoint. The feature logic lives in src.data_preprocessing,
which the API also uses, so the processed CSV and live requests share one
definition.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config import settings
from log_config import get_logger
from src.data_preprocessing import build_processed

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "teclo_custommer_churn.csv"


def prepare(
    raw_path: Path = DEFAULT_RAW_PATH, out_path: Path = settings.DATA_PATH
) -> pd.DataFrame:
    """Read the raw CSV, build the processed table and write it to ``out_path``."""
    raw = pd.read_csv(raw_path)
    processed = build_processed(raw)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(out_path, index=False)
    logger.info(
        "Wrote %d rows x %d columns to %s",
        processed.shape[0],
        processed.shape[1],
        out_path,
    )
    return processed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build the processed Telco churn dataset."
    )
    parser.add_argument(
        "--raw", type=Path, default=DEFAULT_RAW_PATH, help="raw CSV path"
    )
    parser.add_argument(
        "--out", type=Path, default=settings.DATA_PATH, help="output CSV path"
    )
    args = parser.parse_args(argv)
    prepare(args.raw, args.out)


if __name__ == "__main__":
    main()
