"""Advanced hybrid retrieval: Vector + BM25 -> RRF -> Qwen3-Reranker-0.6B (Step 9B).

Design constraints:
- SQLite is authoritative: only ``status = 'active'`` document IDs are retrievable.
- Uses injected ``embed_fn`` and ``rerank_fn`` callables (zero model loading here).
- Single-source failure returns explicit ``degraded=True`` + ``failed_sources``;
  both-source failure raises ``RetrievalError``.
- Reranker failure falls back to RRF ordering with explicit ``degraded=True``.
- ``rerank_score`` is an uncalibrated relevance score, NOT a probability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from backend.bm25_index import BM25Index
from backend.db import Database
from backend.llama_client import (
    DEFAULT_EMBEDDING_DIM,
    validate_embeddings,
    validate_rerank_results,
)
from backend.vector_store import VectorStore

EmbedFn = Callable[[list[str]], list[list[float]]]
RerankFn = Callable[[str, list[str]], list[dict[str, Any]]]


class RetrievalError(Exception):
    """Raised on invalid queries or when both retrieval sources fail."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class RetrievalConfig:
    """Approved default retrieval parameters."""

    vector_top_k: int = 20
    bm25_top_k: int = 20
    rrf_k: int = 60
    vector_weight: float = 1.0
    bm25_weight: float = 1.0
    rerank_top_n: int = 15
    final_top_k: int = 5

    def validate(self) -> None:
        if self.vector_top_k <= 0 or self.bm25_top_k <= 0:
            raise RetrievalError("Top-K values must be positive.", status_code=400)
        if self.rrf_k <= 0:
            raise RetrievalError("rrf_k must be positive.", status_code=400)
        if self.rerank_top_n <= 0 or self.final_top_k <= 0:
            raise RetrievalError("rerank_top_n and final_top_k must be positive.", status_code=400)
        if self.vector_weight < 0 or self.bm25_weight < 0:
            raise RetrievalError("RRF weights must be non-negative.", status_code=400)


def rrf_fuse(
    vector_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """Combine ranked Vector and BM25 lists using 1-indexed Reciprocal Rank Fusion."""
    merged: dict[str, dict[str, Any]] = {}

    for rank, item in enumerate(vector_results, start=1):
        cid = str(item["chunk_id"])
        rec = dict(item)
        rec["vector_rank"] = rank
        rec["bm25_rank"] = None
        rec["rrf_score"] = vector_weight / (rrf_k + rank)
        merged[cid] = rec

    for rank, item in enumerate(bm25_results, start=1):
        cid = str(item["chunk_id"])
        contrib = bm25_weight / (rrf_k + rank)
        if cid in merged:
            merged[cid]["bm25_rank"] = rank
            merged[cid]["bm25_score"] = item.get("bm25_score")
            merged[cid]["rrf_score"] += contrib
        else:
            rec = dict(item)
            rec["vector_rank"] = None
            rec["bm25_rank"] = rank
            rec["rrf_score"] = contrib
            merged[cid] = rec

    ranked = sorted(merged.values(), key=lambda r: (-r["rrf_score"], str(r["chunk_id"])))
    return ranked[:top_n]


class RetrievalService:
    """Coordinates active-filtered hybrid retrieval, RRF fusion, and reranking."""

    def __init__(
        self,
        db: Database,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        expected_dim: int = DEFAULT_EMBEDDING_DIM,
    ) -> None:
        self.db = db
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.expected_dim = int(expected_dim)

    def _get_active_doc_ids(self) -> set[str]:
        rows = self.db.execute_query(
            "SELECT id FROM documents WHERE status = 'active'"
        )
        return {str(r["id"]) for r in rows}

    def retrieve(
        self,
        query: str,
        embed_fn: EmbedFn | None,
        rerank_fn: RerankFn | None,
        config: RetrievalConfig | None = None,
    ) -> dict[str, Any]:
        """Run hybrid retrieval -> RRF -> reranking strictly over active documents."""
        cfg = config or RetrievalConfig()
        cfg.validate()

        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise RetrievalError("Query must not be empty.", status_code=400)

        active_doc_ids = self._get_active_doc_ids()
        if not active_doc_ids:
            return {
                "query": cleaned_query,
                "status": "empty_library",
                "degraded": False,
                "rerank_applied": False,
                "score_note": "rerank_score is an uncalibrated relevance score, not a probability",
                "failed_sources": [],
                "warnings": [],
                "results": [],
            }

        failed_sources: list[str] = []
        warnings: list[str] = []

        # Phase 1: Vector retrieval (ChromaDB)
        vector_results: list[dict[str, Any]] = []
        vector_ok = False
        try:
            if embed_fn is None:
                raise RetrievalError("Embedding function is unavailable.", status_code=503)
            raw_vecs = embed_fn([cleaned_query])
            query_vec = validate_embeddings(
                [cleaned_query], raw_vecs, expected_dim=self.expected_dim
            )[0]
            vector_results = self.vector_store.search(
                query_embedding=query_vec,
                top_k=cfg.vector_top_k,
                active_doc_ids=active_doc_ids,
            )
            vector_ok = True
        except Exception as exc:
            failed_sources.append("vector")
            warnings.append(f"Vector retrieval failed ({type(exc).__name__}).")

        # Phase 2: Keyword retrieval (BM25)
        bm25_results: list[dict[str, Any]] = []
        bm25_ok = False
        try:
            bm25_results = self.bm25_index.search(
                query=cleaned_query,
                top_k=cfg.bm25_top_k,
                active_doc_ids=active_doc_ids,
            )
            bm25_ok = True
        except Exception as exc:
            failed_sources.append("bm25")
            warnings.append(f"BM25 retrieval failed ({type(exc).__name__}).")

        if not vector_ok and not bm25_ok:
            raise RetrievalError(
                "Both vector and BM25 retrieval failed.",
                status_code=503,
            )

        # Phase 3: RRF fusion + defense-in-depth active-document filter
        fused = rrf_fuse(
            vector_results=vector_results,
            bm25_results=bm25_results,
            rrf_k=cfg.rrf_k,
            vector_weight=cfg.vector_weight,
            bm25_weight=cfg.bm25_weight,
            top_n=cfg.rerank_top_n,
        )
        fused = [r for r in fused if str(r.get("document_id", "")) in active_doc_ids]

        # Phase 4: Reranking via injected rerank_fn (fallback to RRF order on failure)
        rerank_applied = False
        final_results: list[dict[str, Any]] = []
        if fused:
            try:
                if rerank_fn is None:
                    raise RetrievalError("Reranker function is unavailable.", status_code=503)
                docs = [str(r["text"]) for r in fused]
                raw_scores = rerank_fn(cleaned_query, docs)
                validated = validate_rerank_results(len(docs), raw_scores)
                for entry in validated[: cfg.final_top_k]:
                    item = dict(fused[entry["index"]])
                    item["rerank_score"] = entry["relevance_score"]
                    final_results.append(item)
                rerank_applied = True
            except Exception as exc:
                failed_sources.append("reranker")
                warnings.append(
                    f"Reranker failed ({type(exc).__name__}); fell back to RRF order."
                )
                for item in fused[: cfg.final_top_k]:
                    rec = dict(item)
                    rec["rerank_score"] = None
                    final_results.append(rec)

        degraded = bool(failed_sources)
        return {
            "query": cleaned_query,
            "status": "degraded" if degraded else "ok",
            "degraded": degraded,
            "rerank_applied": rerank_applied,
            "score_note": "rerank_score is an uncalibrated relevance score, not a probability",
            "failed_sources": failed_sources,
            "warnings": warnings,
            "results": final_results,
        }
