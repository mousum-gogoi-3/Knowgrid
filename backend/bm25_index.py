"""BM25 keyword index with safe atomic plain-JSON persistence (Step 7B).

Uses ``rank-bm25`` (``BM25Okapi``) and the deterministic ``alnum_lower_v1`` tokenizer.
Explicitly avoids ``pickle`` for safety, readability, and portability.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

BM25_SCHEMA_VERSION = 1
TOKENIZER_NAME = "alnum_lower_v1"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class BM25IndexError(Exception):
    """Raised when BM25 JSON persistence or loading fails."""


def tokenize_alnum_lower(text: str) -> list[str]:
    """Deterministic lowercase alphanumeric tokenizer (``alnum_lower_v1``)."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory ``BM25Okapi`` corpus persisted atomically as plain JSON."""

    def __init__(self, index_file: Path, tmp_dir: Path) -> None:
        self.index_file = Path(index_file)
        self.tmp_dir = Path(tmp_dir)
        self.entries: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None

    def _rebuild_model(self) -> None:
        if not self.entries:
            self._bm25 = None
            return
        corpus = [e["tokens"] for e in self.entries]
        # rank-bm25 expects non-empty token lists for meaningful IDF scores;
        # guard empty-token entries safely so construction never crashes.
        safe_corpus = [toks if toks else [""] for toks in corpus]
        self._bm25 = BM25Okapi(safe_corpus)

    def load(self) -> None:
        """Load index entries from plain JSON if the file exists."""
        if not self.index_file.exists():
            self.entries = []
            self._bm25 = None
            return
        try:
            payload = json.loads(self.index_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BM25IndexError("Malformed BM25 JSON index file.") from exc
        if payload.get("tokenizer") != TOKENIZER_NAME or not isinstance(payload.get("entries"), list):
            raise BM25IndexError("Incompatible or invalid BM25 index metadata.")
        self.entries = list(payload["entries"])
        self._rebuild_model()

    def save_atomic(self, entries: list[dict[str, Any]] | None = None) -> Path:
        """Persist plain JSON atomically via ``tmp_dir`` -> ``index_file``."""
        target_entries = self.entries if entries is None else entries
        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = self.tmp_dir / f"{self.index_file.stem}.tmp"
        doc_ids = {e["document_id"] for e in target_entries}
        payload = {
            "schema_version": BM25_SCHEMA_VERSION,
            "tokenizer": TOKENIZER_NAME,
            "document_count": len(doc_ids),
            "chunk_count": len(target_entries),
            "entries": target_entries,
        }
        try:
            tmp_file.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_file, self.index_file)
        except OSError as exc:
            raise BM25IndexError("Failed to persist BM25 index atomically.") from exc
        finally:
            if tmp_file.exists():
                try:
                    tmp_file.unlink()
                except OSError:
                    pass
        return self.index_file

    def _commit_entries(self, new_entries: list[dict[str, Any]]) -> None:
        """Persist ``new_entries`` atomically before mutating in-memory state."""
        self.save_atomic(new_entries)
        self.entries = new_entries
        self._rebuild_model()

    def _chunk_to_entry(self, chunk: dict[str, Any]) -> dict[str, Any]:
        text = str(chunk["text"])
        return {
            "chunk_id": str(chunk["chunk_id"]),
            "document_id": str(chunk["document_id"]),
            "filename": str(chunk.get("filename", "")),
            "file_type": str(chunk.get("file_type", "")),
            "chunk_index": int(chunk.get("chunk_index", 0)),
            "page_number": chunk.get("page_number"),
            "section_title": chunk.get("section_title"),
            "extraction_method": str(chunk.get("extraction_method", "")),
            "chunking_strategy": str(chunk.get("chunking_strategy", "")),
            "estimated_token_count": int(chunk.get("estimated_token_count", 0)),
            "text": text,
            "tokens": tokenize_alnum_lower(text),
        }

    def upsert_document(self, document_id: str, chunks: list[dict[str, Any]]) -> int:
        """Replace all entries for ``document_id``, persist atomically, then update memory."""
        new_doc_entries = [self._chunk_to_entry(c) for c in chunks]
        candidate = [e for e in self.entries if e["document_id"] != document_id]
        candidate.extend(new_doc_entries)
        self._commit_entries(candidate)
        return len(new_doc_entries)

    def delete_document(self, document_id: str) -> int:
        """Remove all entries for ``document_id``, persist atomically, then update memory."""
        candidate = [e for e in self.entries if e["document_id"] != document_id]
        removed = len(self.entries) - len(candidate)
        if removed > 0 or not self.index_file.exists():
            self._commit_entries(candidate)
        return removed

    def rebuild(self, all_chunks: list[dict[str, Any]]) -> int:
        """Rebuild the entire BM25 index atomically before updating memory."""
        candidate = [self._chunk_to_entry(c) for c in all_chunks]
        self._commit_entries(candidate)
        return len(candidate)

    def search(
        self,
        query: str,
        top_k: int = 20,
        active_doc_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Keyword BM25 search restricted to ``active_doc_ids`` and positive scores."""
        if top_k <= 0 or not self.entries or self._bm25 is None:
            return []
        if active_doc_ids is not None and not active_doc_ids:
            return []
        query_tokens = tokenize_alnum_lower(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        q_set = set(query_tokens)
        scored: list[tuple[float, dict[str, Any]]] = []
        for entry, raw_score in zip(self.entries, scores):
            doc_id = str(entry.get("document_id", ""))
            if active_doc_ids is not None and doc_id not in active_doc_ids:
                continue
            score = float(raw_score)
            # In a tiny corpus where a term appears in >= half of docs, BM25Okapi
            # can yield score <= 0 even for an exact token hit; keep genuine hits.
            has_term_overlap = bool(q_set.intersection(entry.get("tokens") or ()))
            if score > 0.0 or (has_term_overlap and len(self.entries) <= 2):
                scored.append((max(score, 0.0), entry))

        scored.sort(key=lambda item: (-item[0], str(item[1]["chunk_id"])))
        results: list[dict[str, Any]] = []
        for rank, (score, entry) in enumerate(scored[:top_k], start=1):
            results.append(
                {
                    "chunk_id": str(entry["chunk_id"]),
                    "document_id": str(entry["document_id"]),
                    "filename": str(entry.get("filename", "")),
                    "file_type": str(entry.get("file_type", "")),
                    "chunk_index": int(entry.get("chunk_index", 0)),
                    "page_number": entry.get("page_number"),
                    "section_title": entry.get("section_title"),
                    "extraction_method": str(entry.get("extraction_method", "")),
                    "chunking_strategy": str(entry.get("chunking_strategy", "")),
                    "estimated_token_count": int(entry.get("estimated_token_count", 0)),
                    "text": str(entry.get("text", "")),
                    "bm25_score": score,
                    "bm25_rank": rank,
                }
            )
        return results

    def get_stats(self) -> dict[str, Any]:
        return {
            "schema_version": BM25_SCHEMA_VERSION,
            "tokenizer": TOKENIZER_NAME,
            "document_count": len({e["document_id"] for e in self.entries}),
            "chunk_count": len(self.entries),
            "model_ready": self._bm25 is not None,
        }
