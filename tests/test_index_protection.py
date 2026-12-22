"""Regression tests proving temporary create_app() cannot wipe production indexes."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.auth import generate_launch_token
from backend.bm25_index import BM25Index
from backend.db import Database
from backend.main import create_app
from backend.rag import RAGService
from backend.retrieval import RetrievalService
from backend.vector_store import VectorStore
from config.paths import AppPaths


def _fake_embed(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for text in texts:
        vec = [0.0] * 1024
        vec[0] = 1.0 if ("aurora" in text.lower() or "kx-7392" in text.lower()) else 0.1
        vec[1] = 0.2
        norm = math.sqrt(sum(x * x for x in vec))
        out.append([x / norm for x in vec])
    return out


def test_explicit_temp_db_without_paths_fails_safely(tmp_path: Path) -> None:
    temp_db = tmp_path / "isolated_only.db"
    with pytest.raises(ValueError, match="Refusing to attach production paths"):
        create_app(auth_token=generate_launch_token(), db_path=temp_db)


def test_explicit_temp_db_with_isolated_paths_does_not_touch_external_indexes(
    tmp_path: Path,
) -> None:
    # Simulate an "external/production" index root that already holds an indexed doc.
    ext_root = tmp_path / "simulated_prod"
    ext_paths = AppPaths.from_root(ext_root)
    ext_bm25 = BM25Index(ext_paths.bm25_dir / "bm25_index.json", ext_paths.tmp_dir)
    chunk = {
        "chunk_id": "prod-doc_0001",
        "document_id": "prod-doc",
        "filename": "important.txt",
        "page_number": 1,
        "section_title": "Main",
        "text": "Keep me indexed.",
    }
    ext_bm25.upsert_document("prod-doc", [chunk])
    assert len(ext_bm25.entries) == 1

    # Start an isolated app with its own empty temp DB and isolated temp paths.
    test_root = tmp_path / "test_env"
    test_paths = AppPaths.from_root(test_root)
    app = create_app(
        auth_token=generate_launch_token(),
        db_path=test_paths.sqlite_db,
        paths=test_paths,
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert app.state.database.db_path == test_paths.sqlite_db

    # Simulated production BM25 index remains completely untouched.
    reloaded = BM25Index(ext_paths.bm25_dir / "bm25_index.json", ext_paths.tmp_dir)
    reloaded.load()
    assert len(reloaded.entries) == 1


def test_production_defaults_resolve_to_knowgrid_root() -> None:
    default_paths = AppPaths.from_root()
    assert default_paths.sqlite_db.name == "knowgrid.db"
    assert default_paths.chroma_dir.name == "chroma"
    assert default_paths.bm25_dir.name == "bm25"


def test_isolated_synthetic_aurora_rag_retrieval_and_citation(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path / "aurora_env")
    db = Database(paths.sqlite_db)
    db.init_schema()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO documents (id, original_filename, relative_path, file_type, "
            "file_size_bytes, status, chunk_count, created_at, updated_at) "
            "VALUES ('d-aurora', 'aurora.txt', 'data/source_library/d-aurora.txt', "
            "'txt', 52, 'active', 1, '2026-12-22T00:00:00+00:00', '2026-12-22T00:00:00+00:00')"
        )
    vs = VectorStore(paths.chroma_dir, embedding_dim=1024)
    bm25 = BM25Index(paths.bm25_dir / "bm25_index.json", paths.tmp_dir)
    chunk = {
        "chunk_id": "d-aurora_0001",
        "document_id": "d-aurora",
        "filename": "aurora.txt",
        "page_number": 1,
        "section_title": "Codes",
        "text": "The internal project code for Aurora is KX-7392.",
    }
    vs.upsert_chunks([chunk], _fake_embed([chunk["text"]]))
    bm25.upsert_document("d-aurora", [chunk])

    ret = RetrievalService(db=db, vector_store=vs, bm25_index=bm25, expected_dim=1024)
    rag = RAGService(retrieval_service=ret)
    res = rag.generate(
        "What is the internal project code for Aurora?",
        embed_fn=_fake_embed,
        rerank_fn=None,
        generate_fn=lambda _msgs, **_kw: "The internal project code for Aurora is KX-7392 [1].",
    )
    assert "KX-7392" in res["answer"]
    assert res["answer_source_hint"] == "document"
    assert len(res["citations"]) == 1
    assert res["citations"][0]["filename"] == "aurora.txt"
