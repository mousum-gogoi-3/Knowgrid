"""Focused tests for plain-JSON BM25Index (no pickle)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.bm25_index import (
    TOKENIZER_NAME,
    BM25Index,
    BM25IndexError,
    tokenize_alnum_lower,
)


def _chunk(doc_id: str, idx: int, text: str) -> dict:
    return {
        "document_id": doc_id,
        "chunk_id": f"{doc_id}_{idx:04d}",
        "filename": f"{doc_id}.txt",
        "file_type": "txt",
        "chunk_index": idx,
        "page_number": 1,
        "section_title": None,
        "extraction_method": "txt_utf8",
        "chunking_strategy": "recursive",
        "estimated_token_count": max(1, len(text) // 4),
        "text": text,
    }


def test_deterministic_alnum_lower_tokenizer() -> None:
    t1 = tokenize_alnum_lower("Knowgrid v1.0 — Hybrid RAG (BM25 + RRF)!")
    t2 = tokenize_alnum_lower("Knowgrid v1.0 — Hybrid RAG (BM25 + RRF)!")
    assert t1 == t2 == ["knowgrid", "v1", "0", "hybrid", "rag", "bm25", "rrf"]


def test_bm25_plain_json_save_load_upsert_delete_rebuild(tmp_path: Path) -> None:
    index_file = tmp_path / "bm25" / "bm25_index.json"
    tmp_dir = tmp_path / ".tmp"
    idx = BM25Index(index_file, tmp_dir)

    idx.upsert_document("d1", [_chunk("d1", 0, "Alpha retrieval notes"), _chunk("d1", 1, "Beta vector notes")])
    assert index_file.exists()
    assert not list(tmp_dir.glob("*.tmp"))

    # Confirm plain JSON format (not pickle)
    raw = json.loads(index_file.read_text(encoding="utf-8"))
    assert raw["tokenizer"] == TOKENIZER_NAME
    assert raw["chunk_count"] == 2

    # Reload in a fresh instance
    idx2 = BM25Index(index_file, tmp_dir)
    idx2.load()
    assert idx2.get_stats()["chunk_count"] == 2
    assert idx2.get_stats()["model_ready"] is True

    # Replace d1 with 1 chunk (no stale entry)
    idx2.upsert_document("d1", [_chunk("d1", 0, "Updated only one chunk")])
    assert idx2.get_stats()["chunk_count"] == 1

    # Add d2 then delete d1
    idx2.upsert_document("d2", [_chunk("d2", 0, "Second doc")])
    assert idx2.delete_document("d1") == 1
    assert idx2.get_stats() == {
        "schema_version": 1,
        "tokenizer": TOKENIZER_NAME,
        "document_count": 1,
        "chunk_count": 1,
        "model_ready": True,
    }

    # Rebuild replaces entire index
    idx2.rebuild([_chunk("d3", 0, "Rebuilt content")])
    assert idx2.get_stats()["document_count"] == 1
    assert idx2.entries[0]["document_id"] == "d3"


def test_bm25_atomic_failure_cleans_temp_and_preserves_existing(tmp_path: Path) -> None:
    index_file = tmp_path / "bm25" / "bm25_index.json"
    tmp_dir = tmp_path / ".tmp"
    idx = BM25Index(index_file, tmp_dir)
    idx.upsert_document("d1", [_chunk("d1", 0, "Safe existing index")])
    before = index_file.read_text(encoding="utf-8")

    with patch("backend.bm25_index.os.replace", side_effect=OSError("disk error")):
        with pytest.raises(BM25IndexError):
            idx.upsert_document("d2", [_chunk("d2", 0, "Should fail")])

    assert index_file.read_text(encoding="utf-8") == before
    assert not list(tmp_dir.glob("*.tmp"))
    # In-memory state must remain identical to before the failed save (I-1)
    assert idx.get_stats()["chunk_count"] == 1
    assert idx.entries[0]["document_id"] == "d1"


def test_i1_delete_and_rebuild_preserve_memory_on_save_failure(tmp_path: Path) -> None:
    index_file = tmp_path / "bm25" / "bm25_index.json"
    tmp_dir = tmp_path / ".tmp"
    idx = BM25Index(index_file, tmp_dir)
    idx.upsert_document("d1", [_chunk("d1", 0, "Safe doc one")])
    before_entries = list(idx.entries)

    with patch("backend.bm25_index.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(BM25IndexError):
            idx.delete_document("d1")
    assert idx.entries == before_entries

    with patch("backend.bm25_index.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(BM25IndexError):
            idx.rebuild([_chunk("d9", 0, "Replacement failed")])
    assert idx.entries == before_entries
