"""
ChurnGuard AI — FastAPI Application
====================================
Entry point for the REST API.  Run with:
    uvicorn api.main:app --reload
"""

import secrets
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routers import advice, health, predict
from config import settings
from log_config import get_logger

logger = get_logger(__name__)


# ── Startup / Shutdown lifecycle ────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Pre-load the model bundle and the SHAP explainer so requests stay fast."""
    logger.info("Loading model bundle at startup …")
    from app.churn_service import get_bundle, get_explainer
    bundle = get_bundle()
    logger.info("Serving model_version=%s", bundle["model_version"])
    try:
        get_explainer()
    except Exception as exc:  # noqa: BLE001 - predictions still work without SHAP
        logger.warning(
            "SHAP explainer unavailable (%s); risk factors will use manual rules", exc
        )
    logger.info("Model artifacts ready — API is live")
    yield
    logger.info("API shutting down")


# ── App factory ─────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description=(
        "REST API for the ChurnGuard AI telco churn prediction model. "
        "Predict customer churn risk and get AI-powered retention advice."
    ),
    lifespan=lifespan,
)

# ── Errors ──────────────────────────────────────────────────────────────────
# Anything unhandled becomes a generic 500: the details go to the log, never
# to the client.

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# ── CORS ────────────────────────────────────────────────────────────────────
# In production, lock down origins instead of allowing "*"
cors_origins = settings.API_CORS_ORIGINS
if settings.ENVIRONMENT == "production" and cors_origins == ["*"]:
    logger.warning(
        "CORS is set to ['*'] in production — consider restricting API_CORS_ORIGINS"
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def api_key_is_valid(provided: str | None, expected: str) -> bool:
    """Constant-time comparison so response timing doesn't leak the key."""
    if not provided or not expected:
        return False
    return secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


# ── API Key Authentication Middleware ───────────────────────────────────────
# Only active when API_KEY is set in the environment.
# Protects all endpoints except /health and /docs from unauthorized access.

if settings.API_KEY:
    @app.middleware("http")
    async def verify_api_key(request: Request, call_next):
        # Allow health checks, OpenAPI docs, and favicon without auth
        exempt_paths = {"/health", "/docs", "/openapi.json", "/redoc", "/favicon.ico"}
        if request.url.path not in exempt_paths:
            api_key = request.headers.get("X-API-Key", "")
            if not api_key_is_valid(api_key, settings.API_KEY):
                logger.warning(
                    "Rejected request to %s — invalid or missing API key",
                    request.url.path,
                )
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Invalid or missing API key"},
                )
        return await call_next(request)
    logger.info("API key authentication enabled")

# ── Routers ─────────────────────────────────────────────────────────────────
app.include_router(health.router)
app.include_router(predict.router)
app.include_router(advice.router)
