"""Per-launch local authentication token guard for Knowgrid FastAPI backend.

The token lives exclusively in process memory (never written to disk or logs)
and is validated in constant time using the ``X-Knowgrid-Token`` header.
"""

from __future__ import annotations

import hmac
import secrets

from fastapi import Header, HTTPException, Request, status

TOKEN_HEADER_NAME = "X-Knowgrid-Token"


def generate_launch_token() -> str:
    """Return a cryptographically random URL-safe launch token."""
    return secrets.token_urlsafe(32)


def require_local_token(
    request: Request,
    x_knowgrid_token: str | None = Header(default=None, alias=TOKEN_HEADER_NAME),
) -> None:
    """FastAPI dependency rejecting requests without the valid launch token."""
    expected: str = getattr(request.app.state, "auth_token", "")
    if not expected or not x_knowgrid_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
        )
    if not hmac.compare_digest(x_knowgrid_token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
        )
