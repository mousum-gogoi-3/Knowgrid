"""Focused tests for persistent ChromaDB VectorStore using isolated tmp_path."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.llama_client import DEFAULT_EMBEDDING_DIM
from backend.vector_store import VectorStore, VectorStoreError


def _vec(val: float = 1.0, dim: int = DEFAULT_EMBEDDING_DIM) -> list[float]:
    v = [0.0] * dim
    v[0] = val
    return v


def _chunk(doc_id: str, idx: int, text: str) -> dict:
    return {
        "document_id": doc_id,
        "chunk_id": f"{doc_id}_{idx:04d}",
        "filename": f"{doc_id}.pdf",
        "file_type": "pdf",
        "chunk_index": idx,
        "page_number": 1,
        "section_title": "Intro",
        "extraction_method": "pymupdf",
        "chunking_strategy": "recursive",
        "char_start": 0,
        "char_end": len(text),
        "estimated_token_count": max(1, len(text) // 4),
        "text": text,
    }


def test_chromadb_persistence_idempotent_upsert_and_metadata(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma"
    store = VectorStore(chroma_dir)
    chunks = [_chunk("d1", 0, "hello world"), _chunk("d1", 1, "second chunk")]
    vecs = [_vec(1.0), _vec(2.0)]

    assert store.upsert_chunks(chunks, vecs) == 2
    assert store.count() == 2

    # Idempotent upsert of same chunk_ids must not duplicate
    assert store.upsert_chunks(chunks, vecs) == 2
    assert store.count() == 2

    # Reopen from disk and confirm persistence
    reopened = VectorStore(chroma_dir)
    assert reopened.count() == 2
    assert reopened.get_document_chunk_ids("d1") == {"d1_0000", "d1_0001"}


def test_stale_chunk_pruning_and_document_deletion(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma")
    chunks = [_chunk("d1", 0, "c0"), _chunk("d1", 1, "c1"), _chunk("d1", 2, "c2")]
    store.upsert_chunks(chunks, [_vec(1.0), _vec(2.0), _vec(3.0)])
    assert store.count() == 3

    pruned = store.prune_stale_chunks("d1", {"d1_0000"})
    assert pruned == 2
    assert store.get_document_chunk_ids("d1") == {"d1_0000"}

    store.delete_document("d1")
    assert store.count() == 0


def test_rejects_incompatible_model_or_dimension_metadata(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma"
    VectorStore(chroma_dir, embedding_model="Qwen3-Embedding-0.6B-Q8_0.gguf", embedding_dim=1024)

    with pytest.raises(VectorStoreError):
        VectorStore(chroma_dir, embedding_model="other-model.gguf", embedding_dim=1024)

    with pytest.raises(VectorStoreError):
        VectorStore(chroma_dir, embedding_model="Qwen3-Embedding-0.6B-Q8_0.gguf", embedding_dim=768)


def test_reset_collection_clears_vectors(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma")
    store.upsert_chunks([_chunk("d1", 0, "alpha")], [_vec(1.0)])
    assert store.count() == 1
    store.reset_collection()
    assert store.count() == 0
