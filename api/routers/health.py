"""
Health & Metadata Router
========================
Lightweight endpoints for liveness checks and model info.
"""

from fastapi import APIRouter, HTTPException

from api.schemas import HealthResponse
from app.churn_service import get_model_metadata, get_model_version
from config import settings
from log_config import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Liveness probe — confirms the API is running and which model it serves.

    ``status`` is ``degraded`` (still HTTP 200) when the model bundle cannot
    be loaded; the reason is logged, not returned.
    """
    try:
        model_version = get_model_version()
    except Exception:
        logger.exception("Model bundle unavailable for /health")
        return HealthResponse(status="degraded", version=settings.API_VERSION, model_version=None)
    return HealthResponse(status="ok", version=settings.API_VERSION, model_version=model_version)


@router.get("/model/metadata")
def model_metadata() -> dict:
    """Return training metrics, date, and model details."""
    try:
        return get_model_metadata()
    except Exception as exc:
        logger.exception("Failed to load model metadata")
        raise HTTPException(status_code=503, detail="Model metadata unavailable") from exc
