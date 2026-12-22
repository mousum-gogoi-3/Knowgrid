"""Focused unit tests for standalone Step 6B document chunking foundation."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.chunking import (
    ChunkingConfig,
    ChunkingError,
    chunk_document_payload,
    chunk_extracted_file,
    chunk_semantic,
    estimate_token_count,
    save_chunks_atomic,
)


def _sample_extracted(pages: list[dict], doc_id: str = "doc123", file_type: str = "pdf") -> dict:
    return {
        "doc_id": doc_id,
        "original_filename": f"sample.{file_type}",
        "file_type": file_type,
        "extraction_method": "pymupdf" if file_type == "pdf" else "txt_utf8",
        "page_count": len(pages),
        "total_chars": sum(len(p["text"]) for p in pages),
        "pages": pages,
    }


def test_recursive_chunking_preserves_headings_and_pages() -> None:
    text_p1 = (
        "1. Introduction\n"
        + ("Alpha sentence provides clear background context for testing. " * 10)
        + "\n\n2. Details\n"
        + ("Beta sentence explains implementation details cleanly here. " * 10)
    )
    text_p2 = "Page two conclusion sentence about reliable local knowledge systems."
    extracted = _sample_extracted(
        [{"page_number": 1, "text": text_p1}, {"page_number": 2, "text": text_p2}]
    )
    cfg = ChunkingConfig(strategy="recursive", target_tokens=150, min_tokens=40, max_tokens=220, overlap_tokens=25)
    result = chunk_document_payload(extracted, config=cfg)

    assert result["token_count_basis"] == "estimated_4_chars_per_token"
    assert result["chunk_count"] == len(result["chunks"])
    assert result["chunks"][0]["section_title"] == "1. Introduction"
    assert result["chunks"][0]["page_number"] == 1
    assert any(c["section_title"] == "2. Details" for c in result["chunks"])
    assert result["chunks"][-1]["page_number"] == 2
    assert "estimated_token_count" in result["chunks"][0]


def test_overlap_and_min_max_token_bounds() -> None:
    para = " ".join(f"Sentence number {i} discusses retrieval accuracy clearly." for i in range(40))
    extracted = _sample_extracted([{"page_number": 1, "text": para}])
    cfg = ChunkingConfig(strategy="recursive", target_tokens=120, min_tokens=40, max_tokens=180, overlap_tokens=25)
    result = chunk_document_payload(extracted, config=cfg)

    chunks = result["chunks"]
    assert len(chunks) >= 2
    for c in chunks:
        assert c["estimated_token_count"] <= cfg.max_tokens
        assert c["text"].strip()
    # Second chunk should carry trailing context overlap from first chunk
    tail_word_window = chunks[0]["text"].split()[-3:]
    assert any(w in chunks[1]["text"] for w in tail_word_window)


def test_semantic_chunking_splits_at_similarity_drop() -> None:
    sentences = [
        "Cats enjoy sleeping in warm sunlit windows during afternoons.",
        "Kittens chase yarn balls and climb tall scratching posts.",
        "Felines purr softly when petted gently behind their ears.",
        "SQLite stores relational rows safely inside local database files.",
        "WAL mode improves concurrent reads during Python web requests.",
        "Foreign keys enforce referential integrity across linked tables.",
    ]
    text = " ".join(sentences)

    def fake_embed(items: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for s in items:
            if any(k in s for k in ("Cats", "Kittens", "Felines")):
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.0, 1.0])
        return vecs

    cfg = ChunkingConfig(
        strategy="semantic",
        target_tokens=200,
        min_tokens=20,
        max_tokens=300,
        overlap_tokens=0,
        semantic_similarity_threshold=0.72,
    )
    chunks = chunk_semantic(text, cfg, fake_embed)
    assert len(chunks) == 2
    assert "Cats" in chunks[0] and "SQLite" not in chunks[0]
    assert "SQLite" in chunks[1] and "Cats" not in chunks[1]


def test_semantic_requires_valid_embed_fn() -> None:
    cfg = ChunkingConfig(strategy="semantic", target_tokens=100, min_tokens=20, max_tokens=200, overlap_tokens=0)
    with pytest.raises(ChunkingError):
        chunk_semantic("One sentence. Two sentence.", cfg, None)

    # Wrong vector count
    with pytest.raises(ChunkingError):
        chunk_semantic("One sentence. Two sentence.", cfg, lambda s: [[1.0, 0.0]])

    # NaN vector
    with pytest.raises(ChunkingError):
        chunk_semantic("One sentence. Two sentence.", cfg, lambda s: [[float("nan"), 0.0] for _ in s])


def test_hybrid_uses_semantic_for_long_prose_and_falls_back_without_embed_fn() -> None:
    long_prose = " ".join(
        f"Research paragraph sentence {i} explores dense retrieval fusion."
        for i in range(45)
    )
    extracted = _sample_extracted([{"page_number": 1, "text": long_prose}])
    cfg = ChunkingConfig(strategy="hybrid_adaptive", target_tokens=150, min_tokens=40, max_tokens=220, overlap_tokens=20)

    # Without embed_fn -> falls back cleanly to recursive
    res_fallback = chunk_document_payload(extracted, config=cfg, embed_fn=None)
    assert res_fallback["chunk_count"] >= 1
    assert all(c["chunking_strategy"] == "recursive" for c in res_fallback["chunks"])

    # With embed_fn -> uses semantic on long unstructured prose
    res_sem = chunk_document_payload(
        extracted,
        config=cfg,
        embed_fn=lambda items: [[1.0, 0.0] if i < 15 else [0.0, 1.0] for i in range(len(items))],
    )
    assert any(c["chunking_strategy"] == "semantic" for c in res_sem["chunks"])


def test_deterministic_chunk_ids_and_metadata_schema() -> None:
    extracted = _sample_extracted([{"page_number": 3, "text": "Deterministic chunking metadata check."}])
    r1 = chunk_document_payload(extracted)
    r2 = chunk_document_payload(extracted)
    assert [c["chunk_id"] for c in r1["chunks"]] == [c["chunk_id"] for c in r2["chunks"]]
    assert r1["chunks"][0]["chunk_id"] == "doc123_0000"
    required_keys = {
        "document_id", "chunk_id", "filename", "file_type", "chunk_index",
        "page_number", "section_title", "extraction_method", "chunking_strategy",
        "char_start", "char_end", "estimated_token_count", "text", "created_at",
    }
    assert required_keys.issubset(r1["chunks"][0].keys())
    assert r1["chunks"][0]["page_number"] == 3


def test_empty_or_malformed_extracted_json_rejected(tmp_path: Path) -> None:
    extracted_dir = tmp_path / "extracted"
    chunks_dir = tmp_path / "chunks"
    tmp_dir = tmp_path / ".tmp"
    extracted_dir.mkdir()

    bad = extracted_dir / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ChunkingError):
        chunk_extracted_file(bad, chunks_dir, tmp_dir)

    empty = extracted_dir / "empty.json"
    empty.write_text(json.dumps(_sample_extracted([{"page_number": 1, "text": "   "}], doc_id="empty")), encoding="utf-8")
    with pytest.raises(ChunkingError):
        chunk_extracted_file(empty, chunks_dir, tmp_dir)

    assert not list(chunks_dir.glob("*.json")) if chunks_dir.exists() else True
    assert not list(tmp_dir.glob("*.tmp")) if tmp_dir.exists() else True


def test_atomic_write_and_failure_cleanup(tmp_path: Path) -> None:
    extracted_dir = tmp_path / "extracted"
    chunks_dir = tmp_path / "chunks"
    tmp_dir = tmp_path / ".tmp"
    extracted_dir.mkdir()

    src_json = extracted_dir / "doc99.json"
    original_content = json.dumps(_sample_extracted([{"page_number": 1, "text": "Atomic chunk write check."}], doc_id="doc99"))
    src_json.write_text(original_content, encoding="utf-8")

    # Happy path writes canonical file and leaves no temp file
    out_path = chunk_extracted_file(src_json, chunks_dir, tmp_dir)
    assert out_path == chunks_dir / "doc99.json"
    assert out_path.exists()
    assert not list(tmp_dir.glob("*.chunks.tmp"))
    # Source extracted file is completely untouched
    assert src_json.read_text(encoding="utf-8") == original_content

    # Simulated replace failure cleans up temp file
    payload = chunk_document_payload(json.loads(original_content))
    with patch("backend.chunking.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(ChunkingError):
            save_chunks_atomic(payload, chunks_dir, tmp_dir)
    assert not list(tmp_dir.glob("*.chunks.tmp"))


def test_invalid_config_rejected() -> None:
    with pytest.raises(ChunkingError):
        ChunkingConfig(strategy="unknown").validate()
    with pytest.raises(ChunkingError):
        ChunkingConfig(min_tokens=600, target_tokens=500, max_tokens=700).validate()
    with pytest.raises(ChunkingError):
        ChunkingConfig(overlap_tokens=500, target_tokens=500).validate()
    assert estimate_token_count("") == 0
    assert estimate_token_count("abcd") == 1


def test_d1_overlapped_chunks_and_repeated_text_have_verified_spans() -> None:
    # Two repeated paragraphs + distinct middle paragraph, forcing overlap across chunks
    p1 = "Repeated sentence explains consistent retrieval design clearly. " * 10
    p2 = "Unique middle paragraph discusses SQLite transactional safety. " * 10
    p3 = "Repeated sentence explains consistent retrieval design clearly. " * 10
    page_text = f"{p1.strip()}\n\n{p2.strip()}\n\n{p3.strip()}"
    extracted = _sample_extracted([{"page_number": 1, "text": page_text}])
    cfg = ChunkingConfig(strategy="recursive", target_tokens=160, min_tokens=40, max_tokens=260, overlap_tokens=25)
    result = chunk_document_payload(extracted, config=cfg)

    assert len(result["chunks"]) >= 3
    prev_end = -1
    for c in result["chunks"]:
        start, end = c["char_start"], c["char_end"]
        assert start is not None and end is not None
        assert end > start
        assert start >= prev_end
        # The mapped span must match an exact substring inside page_text (no 40-char truncation)
        span_text = page_text[start:end]
        assert span_text in c["text"]
        assert len(span_text) > 40
        prev_end = end


def test_d1_unlocatable_span_returns_none_instead_of_guessing() -> None:
    from backend.chunking import _locate_span

    assert _locate_span("Alpha beta gamma.", "Does not exist verbatim", 0) == (None, None)


def test_d2_heading_only_page_preserved_between_normal_pages() -> None:
    pages = [
        {"page_number": 1, "text": "Normal text on page one describing goals."},
        {"page_number": 2, "text": "# CHAPTER TWO"},
        {"page_number": 3, "text": "Normal text on page three following the divider."},
    ]
    extracted = _sample_extracted(pages)
    result = chunk_document_payload(extracted, config=ChunkingConfig(strategy="recursive"))

    assert result["chunk_count"] == 3
    p2_chunk = [c for c in result["chunks"] if c["page_number"] == 2][0]
    assert p2_chunk["section_title"] == "CHAPTER TWO"
    assert "CHAPTER TWO" in p2_chunk["text"]


def test_d3_semantic_group_exceeding_max_tokens_applies_overlap_only_once() -> None:
    # Build 20 distinct sentences with identical embeddings (forces max_tokens recursive fallback)
    sentences = [
        f"MarkerSentence{i:02d} provides a unique sentence payload for overlap verification."
        for i in range(20)
    ]
    text = " ".join(sentences)
    cfg = ChunkingConfig(
        strategy="semantic",
        target_tokens=100,
        min_tokens=30,
        max_tokens=140,
        overlap_tokens=25,
        semantic_similarity_threshold=0.72,
    )
    chunks = chunk_semantic(text, cfg, embed_fn=lambda items: [[1.0, 0.0] for _ in items])
    assert len(chunks) >= 3

    # Each unique marker sentence may appear at most TWICE across the entire output
    # (once in its core chunk + at most once in the immediately following overlap).
    for i in range(len(sentences)):
        marker = f"MarkerSentence{i:02d}"
        occurrences = sum(1 for c in chunks if marker in c)
        assert occurrences <= 2, f"{marker} appeared {occurrences} times (double overlap!)"
        # And never more than once inside the same chunk
        assert all(c.count(marker) <= 1 for c in chunks), f"{marker} duplicated within a chunk!"

