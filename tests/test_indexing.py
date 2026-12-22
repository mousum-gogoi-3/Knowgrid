"""Focused tests for standalone IndexingService coordination (no ingestion wiring)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.bm25_index import BM25Index, BM25IndexError
from backend.db import Database
from backend.indexing import IndexingError, IndexingService
from backend.llama_client import DEFAULT_EMBEDDING_DIM
from backend.vector_store import VectorStore


def _fake_embed(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for i, _ in enumerate(texts):
        v = [0.0] * DEFAULT_EMBEDDING_DIM
        v[i % DEFAULT_EMBEDDING_DIM] = 1.0
        out.append(v)
    return out


def _seed_active_doc_and_chunks(
    db: Database,
    chunks_dir: Path,
    doc_id: str,
    chunk_texts: list[str],
    status: str = "active",
) -> None:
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
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunks = [
        {
            "document_id": doc_id,
            "chunk_id": f"{doc_id}_{i:04d}",
            "filename": f"{doc_id}.pdf",
            "file_type": "pdf",
            "chunk_index": i,
            "page_number": 1,
            "section_title": "Sec",
            "extraction_method": "pymupdf",
            "chunking_strategy": "recursive",
            "char_start": 0,
            "char_end": len(txt),
            "estimated_token_count": max(1, len(txt) // 4),
            "text": txt,
        }
        for i, txt in enumerate(chunk_texts)
    ]
    payload = {
        "schema_version": 1,
        "document_id": doc_id,
        "filename": f"{doc_id}.pdf",
        "file_type": "pdf",
        "extraction_method": "pymupdf",
        "chunk_count": len(chunks),
        "chunks": chunks,
    }
    (chunks_dir / f"{doc_id}.json").write_text(json.dumps(payload), encoding="utf-8")


def _make_service(tmp_path: Path) -> tuple[Database, Path, VectorStore, BM25Index, IndexingService]:
    db = Database(tmp_path / "db" / "knowgrid.db")
    db.init_schema()
    chunks_dir = tmp_path / "data" / "processed" / "chunks"
    vs = VectorStore(tmp_path / "indexes" / "chroma")
    bm25 = BM25Index(tmp_path / "indexes" / "bm25" / "bm25_index.json", tmp_path / ".tmp")
    svc = IndexingService(db=db, chunks_dir=chunks_dir, vector_store=vs, bm25_index=bm25)
    return db, chunks_dir, vs, bm25, svc


def test_index_idempotent_remove_and_sql_chunk_count(tmp_path: Path) -> None:
    db, chunks_dir, vs, bm25, svc = _make_service(tmp_path)
    _seed_active_doc_and_chunks(db, chunks_dir, "d1", ["alpha chunk", "beta chunk"])

    r1 = svc.index_document_chunks("d1", _fake_embed)
    assert r1 == {"document_id": "d1", "indexed_chunks": 2, "pruned_stale_chunks": 0}
    assert svc.get_status()["in_sync"] is True

    # Re-indexing same doc is idempotent
    r2 = svc.index_document_chunks("d1", _fake_embed)
    assert r2["indexed_chunks"] == 2
    assert vs.count() == 2
    assert bm25.get_stats()["chunk_count"] == 2

    row = db.execute_query("SELECT chunk_count FROM documents WHERE id = 'd1'")[0]
    assert row["chunk_count"] == 2

    # Remove removes from both indexes
    svc.remove_document_from_indexes("d1")
    assert vs.count() == 0
    assert bm25.get_stats()["chunk_count"] == 0


def test_bad_embeddings_leave_both_indexes_untouched(tmp_path: Path) -> None:
    db, chunks_dir, vs, bm25, svc = _make_service(tmp_path)
    _seed_active_doc_and_chunks(db, chunks_dir, "d1", ["good text"])
    _seed_active_doc_and_chunks(db, chunks_dir, "d2", ["bad embed text"])

    svc.index_document_chunks("d1", _fake_embed)
    assert svc.get_status()["in_sync"] is True

    with pytest.raises(IndexingError):
        svc.index_document_chunks("d2", lambda texts: [[1.0] * 128 for _ in texts])

    # d1 remains intact and neither index received d2
    assert vs.count() == 1
    assert bm25.get_stats()["chunk_count"] == 1
    assert vs.get_document_chunk_ids("d2") == set()


def test_partial_bm25_failure_flagged_and_recoverable_by_rebuild(tmp_path: Path) -> None:
    db, chunks_dir, vs, bm25, svc = _make_service(tmp_path)
    _seed_active_doc_and_chunks(db, chunks_dir, "d1", ["one", "two"])

    with patch.object(bm25, "upsert_document", side_effect=BM25IndexError("simulated write error")):
        with pytest.raises(IndexingError) as exc:
            svc.index_document_chunks("d1", _fake_embed)
        assert exc.value.partial_sync is True

    # Out of sync: ChromaDB has 2, BM25 has 0
    assert svc.get_status()["in_sync"] is False

    # Full rebuild recovers both stores cleanly
    summary = svc.rebuild_all_indexes(_fake_embed)
    assert summary["indexed_docs"] == 1
    assert summary["total_chunks"] == 2
    assert svc.get_status()["in_sync"] is True


def test_rebuild_uses_only_active_docs_and_reports_missing_chunks(tmp_path: Path) -> None:
    db, chunks_dir, vs, bm25, svc = _make_service(tmp_path)
    _seed_active_doc_and_chunks(db, chunks_dir, "active1", ["kept chunk"])
    _seed_active_doc_and_chunks(db, chunks_dir, "deleted1", ["ignored deleted"], status="deleted")
    _seed_active_doc_and_chunks(db, chunks_dir, "missing1", ["will remove json"])
    (chunks_dir / "missing1.json").unlink()

    summary = svc.rebuild_all_indexes(_fake_embed)
    assert summary == {
        "indexed_docs": 1,
        "total_chunks": 1,
        "missing_chunk_files": ["missing1"],
        "failed_docs": [],
    }
    assert vs.count() == 1
    assert bm25.get_stats()["chunk_count"] == 1
    assert vs.get_document_chunk_ids("deleted1") == set()


def test_i2_status_reports_out_of_sync_for_equal_counts_with_different_ids(tmp_path: Path) -> None:
    db, chunks_dir, vs, bm25, svc = _make_service(tmp_path)
    _seed_active_doc_and_chunks(db, chunks_dir, "dA", ["chunk A"])
    _seed_active_doc_and_chunks(db, chunks_dir, "dB", ["chunk B"])

    chunks_a = json.loads((chunks_dir / "dA.json").read_text(encoding="utf-8"))["chunks"]
    chunks_b = json.loads((chunks_dir / "dB.json").read_text(encoding="utf-8"))["chunks"]

    # Deliberately skew: ChromaDB has dA (1 chunk), BM25 has dB (1 chunk)
    vs.upsert_chunks(chunks_a, _fake_embed(["chunk A"]))
    bm25.upsert_document("dB", chunks_b)

    status = svc.get_status()
    assert status["chroma"]["chunk_count"] == 1
    assert status["bm25"]["chunk_count"] == 1
    assert status["in_sync"] is False


def test_i3_rebuild_aborts_without_wiping_when_no_active_doc_embeds(tmp_path: Path) -> None:
    db, chunks_dir, vs, bm25, svc = _make_service(tmp_path)
    _seed_active_doc_and_chunks(db, chunks_dir, "d1", ["existing valid chunk"])
    svc.index_document_chunks("d1", _fake_embed)
    assert vs.count() == 1
    assert bm25.get_stats()["chunk_count"] == 1

    def failing_embed(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("llama-server offline")

    with pytest.raises(IndexingError) as exc:
        svc.rebuild_all_indexes(failing_embed)
    assert exc.value.partial_sync is False

    # Existing valid indexes MUST remain preserved
    assert vs.count() == 1
    assert bm25.get_stats()["chunk_count"] == 1
    assert svc.get_status()["in_sync"] is True


def test_i3_rebuild_bm25_failure_raises_indexing_error_with_partial_sync(tmp_path: Path) -> None:
    db, chunks_dir, vs, bm25, svc = _make_service(tmp_path)
    _seed_active_doc_and_chunks(db, chunks_dir, "d1", ["rebuild chunk"])

    with patch.object(bm25, "rebuild", side_effect=BM25IndexError("bm25 write failed")):
        with pytest.raises(IndexingError) as exc:
            svc.rebuild_all_indexes(_fake_embed)
    assert exc.value.partial_sync is True
    assert svc.get_status()["in_sync"] is False
