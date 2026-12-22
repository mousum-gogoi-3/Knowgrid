"""Focused tests for Step 9B advanced retrieval (Vector + BM25 -> RRF -> Rerank)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.auth import TOKEN_HEADER_NAME, generate_launch_token
from backend.bm25_index import BM25Index
from backend.db import Database
from backend.llama_client import (
    DEFAULT_EMBEDDING_DIM,
    LlamaRerankerClient,
    RerankerClientError,
    validate_rerank_results,
)
from backend.main import create_app
from backend.retrieval import RetrievalConfig, RetrievalError, RetrievalService, rrf_fuse
from backend.vector_store import VectorStore
from config.paths import AppPaths


def _vec(slot: int, dim: int = DEFAULT_EMBEDDING_DIM) -> list[float]:
    v = [0.0] * dim
    v[slot % dim] = 1.0
    return v


def _chunk(doc_id: str, idx: int, text: str, page: int = 1) -> dict:
    return {
        "document_id": doc_id,
        "chunk_id": f"{doc_id}_{idx:04d}",
        "filename": f"{doc_id}.pdf",
        "file_type": "pdf",
        "chunk_index": idx,
        "page_number": page,
        "section_title": f"Section {idx}",
        "extraction_method": "pymupdf",
        "chunking_strategy": "recursive",
        "char_start": 0,
        "char_end": len(text),
        "estimated_token_count": max(1, len(text) // 4),
        "text": text,
    }


def _seed_doc(db: Database, doc_id: str, status: str) -> None:
    now = "2026-12-20T00:00:00+00:00"
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO documents
            (id, original_filename, relative_path, file_type, file_size_bytes, status, created_at, updated_at)
            VALUES (?, ?, ?, 'pdf', 100, ?, ?, ?)
            """,
            (doc_id, f"{doc_id}.pdf", f"data/source_library/{doc_id}.pdf", status, now, now),
        )


def _setup_env(tmp_path: Path):
    paths = AppPaths.from_root(tmp_path)
    db = Database(paths.sqlite_db)
    db.init_schema()
    vs = VectorStore(paths.chroma_dir)
    bm25 = BM25Index(paths.bm25_dir / "bm25_index.json", paths.tmp_dir)
    ret = RetrievalService(db=db, vector_store=vs, bm25_index=bm25)
    return paths, db, vs, bm25, ret


def test_rrf_fuse_exact_math_and_deduplication() -> None:
    v = [
        {"chunk_id": "c1", "document_id": "d1", "text": "one"},
        {"chunk_id": "c2", "document_id": "d1", "text": "two"},
    ]
    b = [
        {"chunk_id": "c2", "document_id": "d1", "text": "two", "bm25_score": 2.5},
        {"chunk_id": "c3", "document_id": "d2", "text": "three", "bm25_score": 1.1},
    ]
    fused = rrf_fuse(v, b, rrf_k=60, vector_weight=1.0, bm25_weight=1.0, top_n=15)
    assert [r["chunk_id"] for r in fused] == ["c2", "c1", "c3"]
    assert fused[0]["vector_rank"] == 2
    assert fused[0]["bm25_rank"] == 1
    assert fused[0]["rrf_score"] == pytest.approx((1.0 / 62) + (1.0 / 61))


def test_reranker_client_validation_and_security() -> None:
    secret = "rerank-secret-key"

    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == f"Bearer {secret}"
        body = json.loads(request.content.decode("utf-8"))
        assert body["query"] == "what is rag"
        assert len(body["documents"]) == 2
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 0, "relevance_score": 0.2},
                    {"index": 1, "relevance_score": 1.8},
                ]
            },
        )

    client = LlamaRerankerClient(
        base_url="http://127.0.0.1:18081",
        api_key=secret,
        transport=httpx.MockTransport(ok_handler),
    )
    out = client.rerank("what is rag", ["doc0", "doc1"])
    assert out[0]["index"] == 1
    assert out[0]["relevance_score"] == 1.8

    with pytest.raises(RerankerClientError):
        LlamaRerankerClient(base_url="http://evil.example:8080")
    with pytest.raises(RerankerClientError):
        validate_rerank_results(2, [{"index": 0, "relevance_score": float("nan")}, {"index": 1, "relevance_score": 1.0}])
    with pytest.raises(RerankerClientError):
        validate_rerank_results(2, [{"index": 0, "relevance_score": 1.0}, {"index": 5, "relevance_score": 1.0}])


def test_active_doc_filtering_excludes_non_active_states(tmp_path: Path) -> None:
    _, db, vs, bm25, ret = _setup_env(tmp_path)
    _seed_doc(db, "active1", "active")
    _seed_doc(db, "deleted1", "deleted")
    _seed_doc(db, "pending1", "pending")
    _seed_doc(db, "proc1", "processing")
    _seed_doc(db, "fail1", "failed")

    for doc_id in ("active1", "deleted1", "pending1", "proc1", "fail1"):
        c = _chunk(doc_id, 0, "knowgrid retrieval keyword test")
        vs.upsert_chunks([c], [_vec(0)])
        bm25.upsert_document(doc_id, [c])

    res = ret.retrieve(
        query="knowgrid retrieval",
        embed_fn=lambda texts: [_vec(0)],
        rerank_fn=lambda q, docs: [{"index": i, "relevance_score": float(len(docs) - i)} for i in range(len(docs))],
    )
    assert res["status"] == "ok"
    assert res["degraded"] is False
    assert res["rerank_applied"] is True
    assert [r["document_id"] for r in res["results"]] == ["active1"]
    assert res["results"][0]["filename"] == "active1.pdf"
    assert res["results"][0]["page_number"] == 1


def test_empty_library_and_empty_query(tmp_path: Path) -> None:
    _, db, vs, bm25, ret = _setup_env(tmp_path)

    with pytest.raises(RetrievalError) as exc:
        ret.retrieve("   ", embed_fn=None, rerank_fn=None)
    assert exc.value.status_code == 400

    called = {"embed": 0, "rerank": 0}
    res = ret.retrieve(
        "anything",
        embed_fn=lambda t: (called.__setitem__("embed", 1) or [_vec(0)]),
        rerank_fn=lambda q, d: (called.__setitem__("rerank", 1) or []),
    )
    assert res["status"] == "empty_library"
    assert res["results"] == []
    assert called == {"embed": 0, "rerank": 0}


def test_single_source_and_both_source_failures(tmp_path: Path) -> None:
    _, db, vs, bm25, ret = _setup_env(tmp_path)
    _seed_doc(db, "d1", "active")
    c = _chunk("d1", 0, "hybrid retrieval bm25 vector")
    vs.upsert_chunks([c], [_vec(0)])
    bm25.upsert_document("d1", [c])

    rerank_ok = lambda q, docs: [{"index": i, "relevance_score": 1.0} for i in range(len(docs))]

    # Vector fails, BM25 succeeds -> explicit degraded
    r_bm25_only = ret.retrieve("bm25", embed_fn=None, rerank_fn=rerank_ok)
    assert r_bm25_only["status"] == "degraded"
    assert r_bm25_only["degraded"] is True
    assert "vector" in r_bm25_only["failed_sources"]
    assert len(r_bm25_only["results"]) == 1

    # BM25 fails, Vector succeeds -> explicit degraded
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bm25, "search", lambda **kw: (_ for _ in ()).throw(RuntimeError("bm25 down")))
        r_vec_only = ret.retrieve("anything", embed_fn=lambda t: [_vec(0)], rerank_fn=rerank_ok)
    assert r_vec_only["status"] == "degraded"
    assert "bm25" in r_vec_only["failed_sources"]
    assert len(r_vec_only["results"]) == 1

    # Both fail -> RetrievalError
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bm25, "search", lambda **kw: (_ for _ in ()).throw(RuntimeError("bm25 down")))
        with pytest.raises(RetrievalError) as exc:
            ret.retrieve("anything", embed_fn=None, rerank_fn=rerank_ok)
        assert exc.value.status_code == 503


def test_reranker_failure_falls_back_to_rrf_with_degraded_flag(tmp_path: Path) -> None:
    _, db, vs, bm25, ret = _setup_env(tmp_path)
    _seed_doc(db, "d1", "active")
    c0 = _chunk("d1", 0, "alpha token")
    c1 = _chunk("d1", 1, "alpha token beta")
    vs.upsert_chunks([c0, c1], [_vec(0), _vec(1)])
    bm25.upsert_document("d1", [c0, c1])

    res = ret.retrieve(
        "alpha beta",
        embed_fn=lambda t: [_vec(0)],
        rerank_fn=lambda q, docs: (_ for _ in ()).throw(RuntimeError("reranker timeout")),
    )
    assert res["status"] == "degraded"
    assert res["degraded"] is True
    assert res["rerank_applied"] is False
    assert "reranker" in res["failed_sources"]
    assert all(r["rerank_score"] is None for r in res["results"])
    assert len(res["results"]) == 2


def test_retrieval_endpoint_auth_and_rerank_ordering(tmp_path: Path) -> None:
    paths, db, vs, bm25, ret = _setup_env(tmp_path)
    _seed_doc(db, "d1", "active")
    chunks = [_chunk("d1", i, f"topic item {i}") for i in range(6)]
    vs.upsert_chunks(chunks, [_vec(i) for i in range(6)])
    bm25.upsert_document("d1", chunks)

    # Reranker reverses order to prefer item 5 highest
    def reverse_rerank(q: str, docs: list[str]) -> list[dict]:
        return [{"index": i, "relevance_score": float(i)} for i in range(len(docs))]

    token = generate_launch_token()
    app = create_app(
        auth_token=token,
        db_path=paths.sqlite_db,
        paths=paths,
        retrieval_service=ret,
        embed_fn=lambda t: [_vec(0)],
        rerank_fn=reverse_rerank,
    )
    headers = {TOKEN_HEADER_NAME: token}
    with TestClient(app) as client:
        assert client.post("/api/v1/retrieval/search", json={"query": "topic"}).status_code == 401
        resp = client.post("/api/v1/retrieval/search", headers=headers, json={"query": "topic"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["rerank_applied"] is True
        assert len(body["results"]) == 5  # final_top_k=5
        assert body["results"][0]["chunk_id"] == "d1_0005"
        assert "not a probability" in body["score_note"]
        assert client.post("/api/v1/retrieval/search", headers=headers, json={"query": "  "}).status_code == 400
