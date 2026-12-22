"""Token-protected advanced retrieval endpoint (Step 9B)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from backend.auth import require_local_token
from backend.retrieval import RetrievalError, RetrievalService

router = APIRouter(
    prefix="/api/v1/retrieval",
    tags=["retrieval"],
    dependencies=[Depends(require_local_token)],
)


class RetrievalSearchRequest(BaseModel):
    query: str = Field(..., description="Non-empty search query")


@router.post("/search")
def search_documents(payload: RetrievalSearchRequest, request: Request) -> dict[str, Any]:
    """Run active-filtered hybrid retrieval (Vector + BM25 -> RRF -> Rerank)."""
    svc: RetrievalService | None = getattr(request.app.state, "retrieval_service", None)
    if svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retrieval service is not configured.",
        )
    embed_fn = getattr(request.app.state, "embed_fn", None)
    rerank_fn = getattr(request.app.state, "rerank_fn", None)
    try:
        return svc.retrieve(
            query=payload.query,
            embed_fn=embed_fn,
            rerank_fn=rerank_fn,
        )
    except RetrievalError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
