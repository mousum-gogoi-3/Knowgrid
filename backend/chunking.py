"""Standalone document chunking foundation for Knowgrid Base V1 (Step 6B).

Reads Step 5 extracted JSON files (``data/processed/extracted_text/<doc_id>.json``),
applies recursive, semantic (via injected ``embed_fn``), or hybrid adaptive chunking,
and writes canonical chunk JSON atomically to ``data/processed/chunks/<doc_id>.json``.

Strict boundaries:
- No model loading, no global embedding client, no llama_client/model_manager imports.
- No ChromaDB, BM25, SQLite, ingestion, or API route dependencies.
- Token counts use an approximate ~4 chars/token heuristic and are explicitly labelled
  ``estimated_token_count`` (not exact tokenizer counts).
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

EmbedFn = Callable[[list[str]], list[list[float]]]

CHUNK_SCHEMA_VERSION = 1
VALID_STRATEGIES = ("recursive", "semantic", "hybrid_adaptive")

_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+.+|\d+(?:\.\d+)*[.)]\s+[A-Z].{0,100}|[A-Z][A-Z0-9\s\-:&]{2,60})$"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
_LIST_OR_TABLE_RE = re.compile(r"(?m)^(?:\s*[-*•]\s+|\s*\d+[.)]\s+|.*\|.*\|)")


class ChunkingError(Exception):
    """Raised when extracted input, configuration, or chunk generation is invalid."""


@dataclass(frozen=True)
class ChunkingConfig:
    """Configurable chunking parameters (token counts are estimated ~4 chars/token)."""

    strategy: str = "hybrid_adaptive"
    target_tokens: int = 500
    min_tokens: int = 100
    max_tokens: int = 700
    overlap_tokens: int = 75
    semantic_similarity_threshold: float = 0.72

    def validate(self) -> None:
        if self.strategy not in VALID_STRATEGIES:
            raise ChunkingError(f"Unsupported chunking strategy: {self.strategy!r}")
        if self.min_tokens <= 0 or self.target_tokens <= 0 or self.max_tokens <= 0:
            raise ChunkingError("Chunk token limits must be positive integers.")
        if not (self.min_tokens <= self.target_tokens <= self.max_tokens):
            raise ChunkingError("Must satisfy min_tokens <= target_tokens <= max_tokens.")
        if not (0 <= self.overlap_tokens < self.target_tokens):
            raise ChunkingError("Must satisfy 0 <= overlap_tokens < target_tokens.")
        if not (-1.0 <= self.semantic_similarity_threshold <= 1.0):
            raise ChunkingError("semantic_similarity_threshold must be between -1.0 and 1.0.")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def estimate_token_count(text: str) -> int:
    """Estimate token count using ~4 characters per token (NOT an exact tokenizer count)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, round(len(stripped) / 4))


def _is_heading_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 100 or s.endswith("."):
        return False
    return bool(_HEADING_RE.match(s))


def _split_sentences(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(stripped) if p.strip()]
    return parts if parts else [stripped]


def _split_words_to_fit(text: str, max_tokens: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join(current + [word])
        if current and estimate_token_count(candidate) > max_tokens:
            chunks.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _split_into_sections(page_text: str) -> list[tuple[str | None, str]]:
    """Split a page into (section_title, body_text) pairs when clear headings exist.

    Preserves heading-only pages/sections so meaningful titles are never dropped.
    """
    lines = page_text.splitlines()
    sections: list[tuple[str | None, str]] = []
    current_title: str | None = None
    current_heading_raw: str | None = None
    current_lines: list[str] = []

    def _flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_title, body))
        elif current_heading_raw:
            sections.append((current_title, current_heading_raw))

    for line in lines:
        if _is_heading_line(line):
            _flush()
            current_heading_raw = line.strip()
            current_title = current_heading_raw.lstrip("#").strip() or None
            current_lines = []
        else:
            current_lines.append(line)

    _flush()
    if not sections and page_text.strip():
        return [(None, page_text.strip())]
    return sections


def _take_overlap_tail(text: str, overlap_tokens: int) -> str:
    """Return a sentence-aligned (or word-aligned) trailing snippet up to overlap_tokens."""
    if overlap_tokens <= 0 or not text.strip():
        return ""
    sentences = _split_sentences(text)
    selected: list[str] = []
    for sent in reversed(sentences):
        candidate = " ".join([sent] + selected)
        if estimate_token_count(candidate) <= overlap_tokens:
            selected.insert(0, sent)
        else:
            break
    if selected:
        return " ".join(selected)
    # Single long sentence fallback: take trailing words fitting overlap_tokens.
    words = text.split()
    tail_words: list[str] = []
    for w in reversed(words):
        candidate = " ".join([w] + tail_words)
        if estimate_token_count(candidate) <= overlap_tokens:
            tail_words.insert(0, w)
        else:
            break
    return " ".join(tail_words)


def _apply_overlap_and_merge_with_cores(
    pieces: list[str],
    config: ChunkingConfig,
) -> list[tuple[str, str]]:
    """Merge tiny trailing chunks (< min_tokens) and apply overlap once.

    Returns ``(final_chunk_text, core_non_overlapped_text)`` pairs so source
    character positions always map to the chunk's real non-overlapped core text.
    """
    cleaned = [p.strip() for p in pieces if p and p.strip()]
    if not cleaned:
        return []

    # Merge undersized pieces into previous chunk when within max_tokens.
    merged: list[str] = []
    for piece in cleaned:
        if (
            merged
            and estimate_token_count(piece) < config.min_tokens
            and estimate_token_count(merged[-1] + "\n" + piece) <= config.max_tokens
        ):
            merged[-1] = f"{merged[-1]}\n{piece}"
        else:
            merged.append(piece)

    if config.overlap_tokens <= 0 or len(merged) == 1:
        return [(m, m) for m in merged]

    results: list[tuple[str, str]] = [(merged[0], merged[0])]
    for idx in range(1, len(merged)):
        tail = _take_overlap_tail(merged[idx - 1], config.overlap_tokens)
        candidate = f"{tail} {merged[idx]}".strip() if tail else merged[idx]
        if estimate_token_count(candidate) <= config.max_tokens:
            results.append((candidate, merged[idx]))
        else:
            results.append((merged[idx], merged[idx]))
    return results


def _apply_overlap_and_merge(
    pieces: list[str],
    config: ChunkingConfig,
) -> list[str]:
    """Merge tiny trailing chunks (< min_tokens) and apply controlled overlap."""
    return [text for text, _core in _apply_overlap_and_merge_with_cores(pieces, config)]


def _recursive_pack_pairs(
    text: str,
    config: ChunkingConfig,
    apply_overlap: bool = True,
) -> list[tuple[str, str]]:
    """Recursively pack text returning ``(final_text, core_text)`` pairs."""
    stripped = text.strip()
    if not stripped:
        return []
    if estimate_token_count(stripped) <= config.target_tokens:
        return [(stripped, stripped)]

    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(stripped) if p.strip()]
    atomic_units: list[str] = []
    for para in paragraphs:
        if estimate_token_count(para) <= config.max_tokens:
            atomic_units.append(para)
        else:
            for sent in _split_sentences(para):
                if estimate_token_count(sent) <= config.max_tokens:
                    atomic_units.append(sent)
                else:
                    atomic_units.extend(_split_words_to_fit(sent, config.max_tokens))

    chunks: list[str] = []
    current: list[str] = []
    for unit in atomic_units:
        candidate = "\n\n".join(current + [unit]) if current else unit
        if current and estimate_token_count(candidate) > config.target_tokens:
            chunks.append("\n\n".join(current))
            current = [unit]
        else:
            current.append(unit)
    if current:
        chunks.append("\n\n".join(current))
    if not apply_overlap:
        return [(c, c) for c in chunks]
    return _apply_overlap_and_merge_with_cores(chunks, config)


def _recursive_pack_text(
    text: str,
    config: ChunkingConfig,
    apply_overlap: bool = True,
) -> list[str]:
    """Recursively pack text by headings -> paragraphs -> sentences -> words."""
    return [text_val for text_val, _core in _recursive_pack_pairs(text, config, apply_overlap=apply_overlap)]


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        raise ChunkingError("Zero-norm embedding vector returned by embed_fn.")
    return float(np.dot(vec_a, vec_b) / denom)


def _validate_embeddings(sentences: list[str], raw_vectors: list[list[float]]) -> np.ndarray:
    if len(raw_vectors) != len(sentences):
        raise ChunkingError(
            f"embed_fn returned {len(raw_vectors)} vectors for {len(sentences)} sentences."
        )
    if not raw_vectors:
        raise ChunkingError("embed_fn returned no vectors.")
    try:
        arr = np.asarray(raw_vectors, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ChunkingError("embed_fn returned non-numeric vectors.") from exc
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ChunkingError("embed_fn vectors must have consistent non-zero dimensionality.")
    if not np.all(np.isfinite(arr)):
        raise ChunkingError("embed_fn returned NaN or infinite values.")
    return arr


def _chunk_semantic_pairs(
    text: str,
    config: ChunkingConfig,
    embed_fn: EmbedFn | None,
) -> list[tuple[str, str]]:
    """Split text semantically and apply overlap/merge exactly once."""
    if embed_fn is None:
        raise ChunkingError("Semantic chunking requires an injected embed_fn callable.")
    sentences = _split_sentences(text)
    if not sentences:
        return []
    if len(sentences) == 1:
        return _recursive_pack_pairs(sentences[0], config, apply_overlap=True)

    matrix = _validate_embeddings(sentences, embed_fn(sentences))
    chunks: list[str] = []
    current: list[str] = [sentences[0]]

    for idx in range(1, len(sentences)):
        sim = _cosine_similarity(matrix[idx - 1], matrix[idx])
        cur_text = " ".join(current)
        candidate = f"{cur_text} {sentences[idx]}"
        cur_tokens = estimate_token_count(cur_text)
        cand_tokens = estimate_token_count(candidate)

        if cand_tokens > config.max_tokens:
            # Never apply overlap here; overlap is applied once at the end of semantic chunking.
            chunks.extend(_recursive_pack_text(cur_text, config, apply_overlap=False))
            current = [sentences[idx]]
        elif sim < config.semantic_similarity_threshold and cur_tokens >= config.min_tokens:
            chunks.append(cur_text)
            current = [sentences[idx]]
        else:
            current.append(sentences[idx])

    if current:
        chunks.extend(_recursive_pack_text(" ".join(current), config, apply_overlap=False))

    return _apply_overlap_and_merge_with_cores(chunks, config)


def chunk_semantic(
    text: str,
    config: ChunkingConfig,
    embed_fn: EmbedFn | None,
) -> list[str]:
    """Split text at cosine-similarity drops between neighbouring sentence embeddings."""
    return [chunk_text for chunk_text, _core in _chunk_semantic_pairs(text, config, embed_fn)]


def _should_use_semantic(text: str, section_title: str | None, config: ChunkingConfig) -> bool:
    """Simple hybrid heuristic: semantic for long unstructured prose, recursive otherwise."""
    if section_title is not None:
        return False
    if estimate_token_count(text) <= config.max_tokens:
        return False
    if _LIST_OR_TABLE_RE.search(text):
        return False
    return len(_split_sentences(text)) >= 6


def _locate_span(
    page_text: str,
    core_text: str,
    search_from: int,
) -> tuple[int | None, int | None]:
    """Locate the exact verified character span of ``core_text`` inside ``page_text``.

    Returns ``(None, None)`` when an exact position cannot be verified rather than
    inventing a truncated or approximate offset.
    """
    probe = core_text.strip()
    if not probe:
        return None, None
    idx = page_text.find(probe, search_from)
    if idx == -1:
        return None, None
    return idx, idx + len(probe)


def load_extracted_document(extracted_path: Path) -> dict[str, Any]:
    """Load and validate a Step 5 extracted text JSON file."""
    if not extracted_path.exists():
        raise ChunkingError("Extracted text JSON file not found.")
    try:
        payload = json.loads(extracted_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ChunkingError("Malformed extracted text JSON file.") from exc

    required = ("doc_id", "original_filename", "file_type", "extraction_method", "pages")
    for key in required:
        if key not in payload:
            raise ChunkingError(f"Extracted JSON missing required field: {key}")
    if not isinstance(payload["pages"], list) or not payload["pages"]:
        raise ChunkingError("Extracted JSON contains no pages.")
    return payload


def chunk_document_payload(
    extracted: dict[str, Any],
    config: ChunkingConfig | None = None,
    embed_fn: EmbedFn | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Chunk an extracted document dict and return the canonical JSON structure."""
    cfg = config or ChunkingConfig()
    cfg.validate()
    log = logger or logging.getLogger("knowgrid_backend")

    doc_id = str(extracted["doc_id"]).strip()
    if not doc_id:
        raise ChunkingError("Extracted document is missing a valid doc_id.")

    filename = str(extracted["original_filename"])
    file_type = str(extracted["file_type"])
    extraction_method = str(extracted["extraction_method"])
    now = _utc_now_iso()

    all_chunks: list[dict[str, Any]] = []
    for page in extracted["pages"]:
        if not isinstance(page, dict) or "text" not in page:
            raise ChunkingError("Malformed page entry in extracted JSON.")
        page_text = str(page["text"] or "").strip()
        if not page_text:
            continue
        page_number = page.get("page_number")
        sections = _split_into_sections(page_text)
        search_cursor = 0

        for section_title, body_text in sections:
            used_strategy = cfg.strategy
            if cfg.strategy == "recursive":
                pairs = _recursive_pack_pairs(body_text, cfg, apply_overlap=True)
            elif cfg.strategy == "semantic":
                pairs = _chunk_semantic_pairs(body_text, cfg, embed_fn)
            else:
                # hybrid_adaptive: structure-first; fallback cleanly to recursive when embed_fn is absent.
                if _should_use_semantic(body_text, section_title, cfg) and embed_fn is not None:
                    try:
                        pairs = _chunk_semantic_pairs(body_text, cfg, embed_fn)
                        used_strategy = "semantic"
                    except ChunkingError as exc:
                        log.warning("Hybrid semantic split failed (%s); falling back to recursive.", exc)
                        pairs = _recursive_pack_pairs(body_text, cfg, apply_overlap=True)
                        used_strategy = "recursive"
                else:
                    if _should_use_semantic(body_text, section_title, cfg) and embed_fn is None:
                        log.warning("embed_fn unavailable; hybrid_adaptive falling back to recursive.")
                    pairs = _recursive_pack_pairs(body_text, cfg, apply_overlap=True)
                    used_strategy = "recursive"

            for piece, core_piece in pairs:
                text = piece.strip()
                if not text:
                    continue
                char_start, char_end = _locate_span(page_text, core_piece, search_cursor)
                if char_end is not None:
                    search_cursor = char_end
                chunk_index = len(all_chunks)
                all_chunks.append(
                    {
                        "document_id": doc_id,
                        "chunk_id": f"{doc_id}_{chunk_index:04d}",
                        "filename": filename,
                        "file_type": file_type,
                        "chunk_index": chunk_index,
                        "page_number": page_number,
                        "section_title": section_title,
                        "extraction_method": extraction_method,
                        "chunking_strategy": used_strategy,
                        "char_start": char_start,
                        "char_end": char_end,
                        "estimated_token_count": estimate_token_count(text),
                        "text": text,
                        "created_at": now,
                    }
                )

    if not all_chunks:
        raise ChunkingError("Chunking produced zero valid chunks.")

    return {
        "schema_version": CHUNK_SCHEMA_VERSION,
        "document_id": doc_id,
        "filename": filename,
        "file_type": file_type,
        "extraction_method": extraction_method,
        "chunking_strategy": cfg.strategy,
        "token_count_basis": "estimated_4_chars_per_token",
        "config": asdict(cfg),
        "chunk_count": len(all_chunks),
        "created_at": now,
        "chunks": all_chunks,
    }


def save_chunks_atomic(
    chunk_payload: dict[str, Any],
    chunks_dir: Path,
    tmp_dir: Path,
) -> Path:
    """Atomically write canonical chunk JSON via tmp_dir -> chunks_dir/<doc_id>.json."""
    doc_id = str(chunk_payload.get("document_id", "")).strip()
    if not doc_id or "/" in doc_id or "\\" in doc_id or ".." in doc_id:
        raise ChunkingError("Invalid document_id for chunk storage.")

    chunks_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    target = chunks_dir / f"{doc_id}.json"
    tmp_file = tmp_dir / f"{doc_id}.chunks.tmp"
    try:
        tmp_file.write_text(
            json.dumps(chunk_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_file, target)
    except OSError as exc:
        raise ChunkingError("Failed to persist chunk JSON atomically.") from exc
    finally:
        if tmp_file.exists():
            try:
                tmp_file.unlink()
            except OSError:
                pass
    return target


def chunk_extracted_file(
    extracted_path: Path,
    chunks_dir: Path,
    tmp_dir: Path,
    config: ChunkingConfig | None = None,
    embed_fn: EmbedFn | None = None,
) -> Path:
    """Load Step 5 extracted JSON, chunk it, and persist canonical JSON atomically."""
    extracted = load_extracted_document(extracted_path)
    payload = chunk_document_payload(extracted, config=config, embed_fn=embed_fn)
    return save_chunks_atomic(payload, chunks_dir=chunks_dir, tmp_dir=tmp_dir)
