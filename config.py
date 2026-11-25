"""
Centralized Configuration Management
=====================================
Uses Pydantic BaseSettings to load config from environment variables
and .env files, with sensible defaults for every setting.

Usage
-----
    from config import settings

    # Access any setting:
    settings.OPENAI_MODEL          # "gpt-4o-mini"
    settings.TEST_SIZE             # 0.3
    settings.MODELS_DIR            # Path("...telco-churn-prediction/models")

How it works
------------
1. Pydantic reads the .env file at project root automatically.
2. Environment variables ALWAYS override .env values (12-factor app pattern).
3. If neither is set, the default in this class is used.
4. Types are validated at startup — wrong types crash early with a clear message.

To change a setting for one run without editing files:
    $env:OPENAI_MODEL = "gpt-4o"
    streamlit run app/app.py
"""

from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Resolve project root (one level up from this file) ──────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Application-wide settings loaded from environment / .env file."""

    # ── Pydantic-settings configuration ─────────────────────────────────────
    model_config = SettingsConfigDict(
        env_file=_PROJECT_ROOT / ".env",       # auto-load .env from project root
        env_file_encoding="utf-8",
        extra="ignore",                        # ignore unknown env vars
        case_sensitive=False,                   # OPENAI_MODEL == openai_model
    )

    # ── OpenAI / LLM ───────────────────────────────────────────────────────
    OPENAI_API_KEY: str = ""                   # required for chatbot features
    OPENAI_MODEL: str = "gpt-4o-mini"
    OPENAI_TEMPERATURE: float = 0.7
    OPENAI_MAX_TOKENS: int = 600

    # ── Environment ────────────────────────────────────────────────────────
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"

    # ── Paths ──────────────────────────────────────────────────────────────
    DATA_PATH: Path = _PROJECT_ROOT / "data" / "processed" / "telco_churn_cleaned.csv"
    MODELS_DIR: Path = _PROJECT_ROOT / "models"

    # ── Training ───────────────────────────────────────────────────────────
    TEST_SIZE: float = 0.3
    RANDOM_STATE: int = 42
    CV_FOLDS: int = 5

    # ── Prediction / SHAP ─────────────────────────────────────────────────
    SHAP_TOP_N: int = 5                        # number of top SHAP factors shown
    # The decision threshold is learned at training time (cost-optimal on
    # out-of-fold train predictions) and stored in model_metadata.json ->
    # decision_threshold; app/churn_service.py reads it from there. Leave
    # this unset. Setting it forces a different cutoff at serving time and
    # logs a warning when it differs from the trained value.
    CHURN_THRESHOLD: float | None = None       # optional override of metadata decision_threshold

    # ── Business cost (threshold optimization) ─────────────────────────────
    # A missed churner (false negative) is assumed costlier than an
    # unnecessary retention offer (false positive). Bain & Company estimate
    # acquiring a new customer costs 5-25x more than retaining one, so the
    # default ratio uses the conservative low end (5x).
    COST_FALSE_NEGATIVE: float = 5.0           # relative cost of a missed churner
    COST_FALSE_POSITIVE: float = 1.0           # relative cost of an unneeded retention offer

    # ── Streamlit UI ───────────────────────────────────────────────────────
    APP_TITLE: str = "ChurnGuard AI"
    APP_ICON: str = "🛡️"

    # ── FastAPI ────────────────────────────────────────────────────────────
    API_TITLE: str = "ChurnGuard AI API"
    API_VERSION: str = "1.0.0"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_CORS_ORIGINS: list[str] = ["*"]

    # ── API Security ───────────────────────────────────────────────────────
    API_KEY: str = ""                          # if set, require X-API-Key header

    # ── Logging ────────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"                    # DEBUG, INFO, WARNING, ERROR, CRITICAL
    LOG_DIR: Path = _PROJECT_ROOT / "logs"     # where log files are written

    @field_validator("CHURN_THRESHOLD", mode="before")
    @classmethod
    def _blank_threshold_is_unset(cls, value: object) -> object:
        """Treat CHURN_THRESHOLD= (empty) as "no override"."""
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("CHURN_THRESHOLD")
    @classmethod
    def _threshold_in_unit_interval(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 < value < 1.0:
            raise ValueError("CHURN_THRESHOLD must be strictly between 0 and 1")
        return value


# ── Singleton instance — import this everywhere ────────────────────────────
settings = Settings()
