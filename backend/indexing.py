"""Standalone indexing coordinator for ChromaDB and BM25 (Step 7B).

Reads authoritative active document records from SQLite and canonical chunk JSON
files from ``data/processed/chunks/<doc_id>.json``. Fail-fast: generates and
validates all 1024-dim embeddings BEFORE mutating either index.

Boundaries:
- Independent from ``backend/ingestion.py`` (not wired yet).
- No model loading, no global embedding client, no retrieval/RRF/reranking/RAG.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from backend.bm25_index import BM25Index, BM25IndexError
from backend.db import Database
from backend.llama_client import (
    DEFAULT_EMBEDDING_DIM,
    EmbeddingClientError,
    validate_embeddings,
)
from backend.vector_store import VectorStore, VectorStoreError

EmbedFn = Callable[[list[str]], list[list[float]]]


class IndexingError(Exception):
    """Raised on chunk load, embedding, or partial index sync failures."""

    def __init__(self, message: str, partial_sync: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.partial_sync = partial_sync


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_canonical_chunks(chunks_dir: Path, doc_id: str) -> list[dict[str, Any]]:
    """Load and validate canonical chunks for ``doc_id`` from Step 6 JSON."""
    chunk_file = chunks_dir / f"{doc_id}.json"
    if not chunk_file.exists():
        raise IndexingError(f"Canonical chunk JSON missing for document '{doc_id}'.")
    try:
        payload = json.loads(chunk_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IndexingError(f"Malformed canonical chunk JSON for document '{doc_id}'.") from exc
    if payload.get("document_id") != doc_id:
        raise IndexingError(f"Chunk JSON document_id mismatch for '{doc_id}'.")
    chunks = payload.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise IndexingError(f"Chunk JSON contains no chunks for '{doc_id}'.")
    return chunks


class IndexingService:
    """Coordinates ChromaDB and BM25 indexing from canonical chunks and SQLite."""

    def __init__(
        self,
        db: Database,
        chunks_dir: Path,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        expected_dim: int = DEFAULT_EMBEDDING_DIM,
    ) -> None:
        self.db = db
        self.chunks_dir = Path(chunks_dir)
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.expected_dim = int(expected_dim)

    def _get_active_doc_ids(self) -> list[str]:
        rows = self.db.execute_query(
            "SELECT id FROM documents WHERE status = 'active' ORDER BY created_at ASC, id ASC"
        )
        return [str(r["id"]) for r in rows]

    def _update_chunk_count(self, doc_id: str, chunk_count: int) -> None:
        now = _utc_now_iso()
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE documents SET chunk_count = ?, updated_at = ? WHERE id = ?",
                (chunk_count, now, doc_id),
            )

    def _index_chunks_with_allowed_status(
        self,
        doc_id: str,
        embed_fn: EmbedFn,
        allowed_status: str,
        update_sql_chunk_count: bool,
    ) -> dict[str, Any]:
        rows = self.db.execute_query(
            "SELECT status FROM documents WHERE id = ?",
            (doc_id,),
        )
        if not rows or rows[0]["status"] != allowed_status:
            raise IndexingError(
                f"Document '{doc_id}' is not '{allowed_status}' in SQLite."
            )

        chunks = load_canonical_chunks(self.chunks_dir, doc_id)
        texts = [str(c["text"]) for c in chunks]

        # Fail-fast: generate & validate ALL embeddings before modifying either index.
        try:
            raw_vectors = embed_fn(texts)
            vectors = validate_embeddings(texts, raw_vectors, expected_dim=self.expected_dim)
        except EmbeddingClientError as exc:
            raise IndexingError(str(exc)) from exc
        except Exception as exc:
            raise IndexingError(f"Embedding generation failed ({type(exc).__name__}).") from exc

        valid_ids = {str(c["chunk_id"]) for c in chunks}
        try:
            self.vector_store.upsert_chunks(chunks, vectors)
            pruned = self.vector_store.prune_stale_chunks(doc_id, valid_ids)
        except (VectorStoreError, EmbeddingClientError, Exception) as exc:
            raise IndexingError(f"ChromaDB update failed ({type(exc).__name__}).") from exc

        try:
            self.bm25_index.upsert_document(doc_id, chunks)
        except (BM25IndexError, OSError) as exc:
            raise IndexingError(
                f"Partial index failure: ChromaDB updated but BM25 failed ({exc}). Rebuild recommended.",
                partial_sync=True,
            ) from exc

        if update_sql_chunk_count:
            try:
                self._update_chunk_count(doc_id, len(chunks))
            except sqlite3.Error as exc:
                raise IndexingError(
                    f"Partial failure: indexes updated but SQLite chunk_count update failed ({type(exc).__name__}).",
                    partial_sync=True,
                ) from exc

        return {
            "document_id": doc_id,
            "indexed_chunks": len(chunks),
            "pruned_stale_chunks": pruned,
        }

    def index_document_chunks(self, doc_id: str, embed_fn: EmbedFn) -> dict[str, Any]:
        """Embed and index one ``active`` document's canonical chunks into both stores."""
        return self._index_chunks_with_allowed_status(
            doc_id=doc_id,
            embed_fn=embed_fn,
            allowed_status="active",
            update_sql_chunk_count=True,
        )

    def stage_document_chunks(self, doc_id: str, embed_fn: EmbedFn) -> dict[str, Any]:
        """Stage a ``processing`` document's chunks into ChromaDB & BM25 without activating it.

        Normal retrieval (Step 9) filters strictly to SQLite ``status = 'active'``, so
        staged entries are never exposed until SQLite atomically activates the document.
        """
        return self._index_chunks_with_allowed_status(
            doc_id=doc_id,
            embed_fn=embed_fn,
            allowed_status="processing",
            update_sql_chunk_count=False,
        )

    def reconcile_non_active_documents(self, active_doc_ids: set[str]) -> dict[str, Any]:
        """Remove any document IDs in ChromaDB or BM25 that are not in ``active_doc_ids``."""
        chroma_docs = self.vector_store.get_all_document_ids()
        bm25_docs = {str(e["document_id"]) for e in self.bm25_index.entries}
        stale_ids = sorted((chroma_docs | bm25_docs) - active_doc_ids)

        removed: list[str] = []
        failed: list[str] = []
        for doc_id in stale_ids:
            try:
                self.remove_document_from_indexes(doc_id)
                removed.append(doc_id)
            except IndexingError:
                failed.append(doc_id)

        return {"removed_doc_ids": removed, "failed_doc_ids": failed}

    def remove_document_from_indexes(self, doc_id: str) -> dict[str, Any]:
        """Remove a document's entries from both ChromaDB and BM25."""
        chroma_err: str | None = None
        bm25_removed = 0
        try:
            self.vector_store.delete_document(doc_id)
        except Exception as exc:
            chroma_err = f"ChromaDB delete failed ({type(exc).__name__})"

        try:
            bm25_removed = self.bm25_index.delete_document(doc_id)
        except (BM25IndexError, OSError) as exc:
            raise IndexingError(
                f"Partial delete failure: BM25 delete failed ({exc}).",
                partial_sync=True,
            ) from exc

        if chroma_err:
            raise IndexingError(
                f"Partial delete failure: {chroma_err}; BM25 removed={bm25_removed}.",
                partial_sync=True,
            )

        return {"document_id": doc_id, "bm25_removed": bm25_removed}

    def rebuild_all_indexes(self, embed_fn: EmbedFn) -> dict[str, Any]:
        """Rebuild both ChromaDB and BM25 strictly from active SQLite docs + canonical chunks."""
        active_ids = self._get_active_doc_ids()
        loaded_docs: list[tuple[str, list[dict[str, Any]], list[list[float]]]] = []
        missing_chunk_files: list[str] = []
        failed_docs: list[str] = []

        # Prepare and validate all active docs BEFORE wiping existing indexes.
        for doc_id in active_ids:
            try:
                chunks = load_canonical_chunks(self.chunks_dir, doc_id)
            except IndexingError as exc:
                if "missing" in exc.message.lower():
                    missing_chunk_files.append(doc_id)
                else:
                    failed_docs.append(doc_id)
                continue

            texts = [str(c["text"]) for c in chunks]
            try:
                vectors = validate_embeddings(texts, embed_fn(texts), expected_dim=self.expected_dim)
            except Exception:
                failed_docs.append(doc_id)
                continue
            loaded_docs.append((doc_id, chunks, vectors))

        # Abort before wiping existing indexes when active docs exist but none succeeded.
        if active_ids and not loaded_docs:
            raise IndexingError(
                "Rebuild aborted: no active documents could be loaded/embedded; existing indexes preserved.",
                partial_sync=False,
            )

        try:
            self.vector_store.reset_collection()
            all_bm25_chunks: list[dict[str, Any]] = []
            for doc_id, chunks, vectors in loaded_docs:
                self.vector_store.upsert_chunks(chunks, vectors)
                all_bm25_chunks.extend(chunks)
                self._update_chunk_count(doc_id, len(chunks))
        except Exception as exc:
            raise IndexingError(
                f"Rebuild partial failure during ChromaDB/SQLite update ({type(exc).__name__}).",
                partial_sync=True,
            ) from exc

        try:
            self.bm25_index.rebuild(all_bm25_chunks)
        except (BM25IndexError, OSError) as exc:
            raise IndexingError(
                f"Rebuild partial failure: ChromaDB rebuilt but BM25 failed ({exc}).",
                partial_sync=True,
            ) from exc

        return {
            "indexed_docs": len(loaded_docs),
            "total_chunks": len(all_bm25_chunks),
            "missing_chunk_files": missing_chunk_files,
            "failed_docs": failed_docs,
        }

    def get_status(self) -> dict[str, Any]:
        chroma_stats = self.vector_store.get_stats()
        bm25_stats = self.bm25_index.get_stats()
        chroma_ids = self.vector_store.get_all_chunk_ids()
        bm25_ids = {str(e["chunk_id"]) for e in self.bm25_index.entries}
        return {
            "chroma": chroma_stats,
            "bm25": bm25_stats,
            "in_sync": chroma_ids == bm25_ids,
        }
