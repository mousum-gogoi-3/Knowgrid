"""Persistent ChromaDB vector store wrapper for Knowgrid Base V1 (Step 7B).

Stores chunk embeddings inside ``indexes/chroma/`` under collection
``knowgrid_chunks`` using cosine distance, deterministic ``chunk_id`` IDs,
and strict embedding-model / dimension compatibility checks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb

from backend.llama_client import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    validate_embeddings,
)

COLLECTION_NAME = "knowgrid_chunks"


class VectorStoreError(Exception):
    """Raised on ChromaDB metadata mismatch or invalid vector-store operations."""


def _flatten_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Convert chunk metadata into ChromaDB-safe flat scalar types."""
    meta: dict[str, str | int | float | bool] = {
        "chunk_id": str(chunk["chunk_id"]),
        "document_id": str(chunk["document_id"]),
        "filename": str(chunk.get("filename", "")),
        "file_type": str(chunk.get("file_type", "")),
        "chunk_index": int(chunk.get("chunk_index", 0)),
        "section_title": str(chunk["section_title"]) if chunk.get("section_title") is not None else "",
        "extraction_method": str(chunk.get("extraction_method", "")),
        "chunking_strategy": str(chunk.get("chunking_strategy", "")),
        "estimated_token_count": int(chunk.get("estimated_token_count", 0)),
    }
    if chunk.get("page_number") is not None:
        meta["page_number"] = int(chunk["page_number"])
    if chunk.get("char_start") is not None:
        meta["char_start"] = int(chunk["char_start"])
    if chunk.get("char_end") is not None:
        meta["char_end"] = int(chunk["char_end"])
    return meta


class VectorStore:
    """Thin persistent ChromaDB wrapper scoped to a single collection."""

    def __init__(
        self,
        chroma_dir: Path,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    ) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.embedding_dim = int(embedding_dim)
        self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = self._open_or_create_collection()

    def _expected_metadata(self) -> dict[str, str | int]:
        return {
            "hnsw:space": "cosine",
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
        }

    def _open_or_create_collection(self) -> Any:
        existing_names = {
            c.name if hasattr(c, "name") else str(c)
            for c in self._client.list_collections()
        }
        if self.collection_name in existing_names:
            col = self._client.get_collection(name=self.collection_name)
            meta = col.metadata or {}
            stored_model = meta.get("embedding_model")
            stored_dim = meta.get("embedding_dim")
            if stored_model != self.embedding_model or int(stored_dim or -1) != self.embedding_dim:
                raise VectorStoreError(
                    f"ChromaDB collection metadata mismatch: stored=({stored_model}, {stored_dim}), "
                    f"expected=({self.embedding_model}, {self.embedding_dim}). Reset/rebuild required."
                )
            return col
        return self._client.create_collection(
            name=self.collection_name,
            metadata=self._expected_metadata(),
        )

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> int:
        """Idempotently upsert chunks using deterministic ``chunk_id`` record IDs."""
        if not chunks:
            return 0
        texts = [str(c["text"]) for c in chunks]
        checked = validate_embeddings(texts, embeddings, expected_dim=self.embedding_dim)
        ids = [str(c["chunk_id"]) for c in chunks]
        metadatas = [_flatten_metadata(c) for c in chunks]
        self._collection.upsert(
            ids=ids,
            embeddings=checked,
            documents=texts,
            metadatas=metadatas,
        )
        return len(ids)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 20,
        active_doc_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Cosine-similarity search restricted to ``active_doc_ids`` when provided."""
        if top_k <= 0:
            return []
        if active_doc_ids is not None and not active_doc_ids:
            return []
        checked = validate_embeddings(
            ["__query__"],
            [query_embedding],
            expected_dim=self.embedding_dim,
        )[0]
        total = self.count()
        if total == 0:
            return []

        kwargs: dict[str, Any] = {
            "query_embeddings": [checked],
            "n_results": min(top_k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if active_doc_ids is not None:
            kwargs["where"] = {"document_id": {"$in": sorted(active_doc_ids)}}

        res = self._collection.query(**kwargs)
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for rank, (cid, doc_text, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
            m = meta or {}
            doc_id = str(m.get("document_id", ""))
            if active_doc_ids is not None and doc_id not in active_doc_ids:
                continue
            results.append(
                {
                    "chunk_id": str(cid),
                    "document_id": doc_id,
                    "filename": str(m.get("filename", "")),
                    "file_type": str(m.get("file_type", "")),
                    "chunk_index": int(m.get("chunk_index", 0)),
                    "page_number": m.get("page_number"),
                    "section_title": m.get("section_title") or None,
                    "extraction_method": str(m.get("extraction_method", "")),
                    "chunking_strategy": str(m.get("chunking_strategy", "")),
                    "estimated_token_count": int(m.get("estimated_token_count", 0)),
                    "char_start": m.get("char_start"),
                    "char_end": m.get("char_end"),
                    "text": str(doc_text or ""),
                    "vector_distance": float(dist),
                    "vector_rank": rank,
                }
            )
        return results

    def get_all_chunk_ids(self) -> set[str]:
        """Return all stored chunk IDs across the entire collection."""
        res = self._collection.get(include=[])
        return set(res.get("ids") or [])

    def get_all_document_ids(self) -> set[str]:
        """Return all distinct ``document_id`` values stored in the collection."""
        res = self._collection.get(include=["metadatas"])
        doc_ids: set[str] = set()
        for meta in res.get("metadatas") or []:
            if isinstance(meta, dict) and meta.get("document_id"):
                doc_ids.add(str(meta["document_id"]))
        return doc_ids

    def get_document_chunk_ids(self, document_id: str) -> set[str]:
        """Return all stored chunk IDs belonging to ``document_id``."""
        res = self._collection.get(where={"document_id": document_id}, include=[])
        return set(res.get("ids") or [])

    def prune_stale_chunks(self, document_id: str, valid_chunk_ids: set[str]) -> int:
        """Delete any stored chunk IDs for ``document_id`` no longer in ``valid_chunk_ids``."""
        existing = self.get_document_chunk_ids(document_id)
        stale = sorted(existing - valid_chunk_ids)
        if not stale:
            return 0
        self._collection.delete(ids=stale)
        return len(stale)

    def delete_document(self, document_id: str) -> None:
        """Remove all vector entries associated with ``document_id``."""
        self._collection.delete(where={"document_id": document_id})

    def reset_collection(self) -> None:
        """Drop and recreate the collection cleanly for full rebuilds."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._collection = self._client.create_collection(
            name=self.collection_name,
            metadata=self._expected_metadata(),
        )

    def count(self) -> int:
        return int(self._collection.count())

    def get_stats(self) -> dict[str, Any]:
        return {
            "collection_name": self.collection_name,
            "chunk_count": self.count(),
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
        }
