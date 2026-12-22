"""Health and authenticated status/shutdown endpoints (no secrets or paths exposed)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.auth import require_local_token

APP_NAME = "Knowgrid"
API_VERSION = "1.0.0"

router = APIRouter()


@router.get("/health", tags=["health"])
def get_health(request: Request) -> dict[str, object]:
    """Liveness check for initial desktop-to-backend connectivity."""
    ready = bool(getattr(request.app.state, "ready", False))
    db_ready = bool(getattr(request.app.state, "db_ready", False))
    overall_ok = ready and db_ready
    return {
        "app": APP_NAME,
        "status": "ok" if overall_ok else ("degraded" if ready else "starting"),
        "api_version": API_VERSION,
        "ready": overall_ok,
        "database_ready": db_ready,
    }


@router.get(
    "/api/v1/status",
    tags=["health"],
    dependencies=[Depends(require_local_token)],
)
def get_authenticated_status(request: Request) -> dict[str, object]:
    """Authenticated status endpoint verifying the per-launch local token."""
    ready = bool(getattr(request.app.state, "ready", False))
    db_ready = bool(getattr(request.app.state, "db_ready", False))
    overall_ok = ready and db_ready
    return {
        "app": APP_NAME,
        "status": "ok" if overall_ok else ("degraded" if ready else "starting"),
        "api_version": API_VERSION,
        "ready": overall_ok,
        "database_ready": db_ready,
    }


@router.post(
    "/api/v1/shutdown",
    tags=["health"],
    dependencies=[Depends(require_local_token)],
)
def request_graceful_shutdown(request: Request) -> dict[str, str]:
    """Authenticated graceful shutdown signal for fast desktop-managed restarts."""
    cb = getattr(request.app.state, "shutdown_callback", None)
    if callable(cb):
        cb()
    return {"status": "shutdown_requested"}
