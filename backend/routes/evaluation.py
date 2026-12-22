"""Token-protected RAG evaluation endpoints (Step 11B)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from backend.auth import require_local_token
from backend.eval_engine import EvaluationEngine, EvaluationError

router = APIRouter(
    prefix="/api/v1/evaluation",
    tags=["evaluation"],
    dependencies=[Depends(require_local_token)],
)


class EvaluationRunRequest(BaseModel):
    dataset_name: str = Field(..., description="Filename inside evaluation/datasets/")
    mode: str = Field(default="retrieval_only", description="retrieval_only or full")
    k: int = Field(default=5, ge=1, le=20)
    categories: list[str] | None = Field(default=None)
    case_ids: list[str] | None = Field(default=None)


def _get_engine(request: Request) -> EvaluationEngine:
    engine: EvaluationEngine | None = getattr(request.app.state, "eval_engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Evaluation engine is not configured.",
        )
    return engine


@router.get("/datasets")
async def list_datasets(request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    return {"datasets": engine.list_datasets()}


@router.post("/run")
async def run_evaluation(payload: EvaluationRunRequest, request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    embed_fn = getattr(request.app.state, "embed_fn", None)
    rerank_fn = getattr(request.app.state, "rerank_fn", None)
    generate_fn = getattr(request.app.state, "generate_fn", None)
    try:
        return await asyncio.to_thread(
            engine.run,
            payload.dataset_name,
            payload.mode,
            payload.k,
            payload.categories,
            payload.case_ids,
            embed_fn,
            rerank_fn,
            generate_fn,
        )
    except EvaluationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.get("/runs")
async def list_runs(request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    return {"runs": engine.list_runs()}


@router.get("/runs/{run_id}")
async def get_run(run_id: str, request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    try:
        return engine.get_run(run_id)
    except EvaluationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.get("/compare")
async def compare_runs(
    request: Request,
    baseline: str = Query(..., description="Baseline run_id"),
    candidate: str = Query(..., description="Candidate run_id"),
) -> dict[str, Any]:
    engine = _get_engine(request)
    try:
        return engine.compare_runs(baseline, candidate)
    except EvaluationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
