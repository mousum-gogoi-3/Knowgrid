"""Focused tests for Step 11B conservative evidence verification (Audit E-1, E-2, E-5)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.auth import TOKEN_HEADER_NAME, generate_launch_token
from backend.bm25_index import BM25Index
from backend.db import Database
from backend.llama_client import DEFAULT_EMBEDDING_DIM
from backend.main import create_app
from backend.rag import RAGService
from backend.retrieval import RetrievalService
from backend.vector_store import VectorStore
from backend.verification import MISSING_INFO_DISCLAIMER, VerificationService
from config.paths import AppPaths


def _vec(slot: int = 0) -> list[float]:
    v = [0.0] * DEFAULT_EMBEDDING_DIM
    v[slot] = 1.0
    return v


def _sample_sources():
    chunks = [
        {
            "document_id": "d1",
            "chunk_id": "d1_0000",
            "filename": "limits.pdf",
            "page_number": 1,
            "text": "Knowgrid Base V1 enforces a maximum file size of 100 MB per upload.",
        },
        {
            "document_id": "d2",
            "chunk_id": "d2_0000",
            "filename": "attachments.pdf",
            "page_number": 2,
            "text": "Knowgrid does not allow chat attachments in Base V1.",
        },
    ]
    citations = [
        {
            "index": 1,
            "document_id": "d1",
            "chunk_id": "d1_0000",
            "filename": "limits.pdf",
            "page_number": 1,
            "snippet": chunks[0]["text"],
        },
        {
            "index": 2,
            "document_id": "d2",
            "chunk_id": "d2_0000",
            "filename": "attachments.pdf",
            "page_number": 2,
            "snippet": chunks[1]["text"],
        },
    ]
    return citations, chunks


def test_supported_claim_with_valid_citation_and_evidence() -> None:
    citations, chunks = _sample_sources()
    v = VerificationService()
    report = v.verify(
        query="max file size",
        answer="Knowgrid Base V1 enforces a maximum file size of 100 MB per upload [1].",
        citations=citations,
        retrieved_chunks=chunks,
    )
    assert report["status"] == "supported"
    assert report["verification_method"] == "deterministic"
    assert report["valid_citations"] == [1]
    assert report["invalid_citations"] == []


def test_citation_presence_alone_is_never_marked_supported() -> None:
    citations, chunks = _sample_sources()
    v = VerificationService()
    report = v.verify(
        query="weather",
        answer="Tomorrow will be sunny with clear skies over Tokyo [1].",
        citations=citations,
        retrieved_chunks=chunks,
    )
    assert report["status"] == "unsupported"
    assert report["claim_results"][0]["status"] == "unsupported"


def test_fabricated_citation_rejected_as_unsupported() -> None:
    citations, chunks = _sample_sources()
    v = VerificationService()
    report = v.verify(
        query="max file size",
        answer="Maximum file size is 100 MB [9].",
        citations=citations,
        retrieved_chunks=chunks,
    )
    assert report["status"] == "unsupported"
    assert report["invalid_citations"] == [9]


def test_e1_negation_inversion_never_marked_supported() -> None:
    citations, chunks = _sample_sources()
    v = VerificationService()
    # Direct negation inversion against chunk [2] ("does not allow chat attachments")
    report = v.verify(
        query="chat attachments",
        answer="Knowgrid allows chat attachments in Base V1 [2].",
        citations=citations,
        retrieved_chunks=chunks,
    )
    assert report["status"] == "unsupported"
    assert report["claim_results"][0]["reason"] == "negation_mismatch"
    assert report["claim_results"][0]["hard_gate_failed"] is True


def test_numeric_mismatch_and_partial_support() -> None:
    citations, chunks = _sample_sources()
    v = VerificationService()
    # Numeric mismatch -> unsupported
    r_num = v.verify(
        query="max file size",
        answer="Knowgrid Base V1 enforces a maximum file size of 200 MB per upload [1].",
        citations=citations,
        retrieved_chunks=chunks,
    )
    assert r_num["status"] == "unsupported"
    assert "numeric_mismatch" in r_num["claim_results"][0]["reason"]

    # One supported + one unsupported -> partially_supported
    r_partial = v.verify(
        query="limits",
        answer=(
            "Knowgrid Base V1 enforces a maximum file size of 100 MB per upload [1]. "
            "It also includes automatic satellite synchronization."
        ),
        citations=citations,
        retrieved_chunks=chunks,
    )
    assert r_partial["status"] == "partially_supported"


def test_e2_judge_cannot_override_hard_gates_and_handles_failures() -> None:
    citations, chunks = _sample_sources()

    # Judge tries to falsely approve a numeric mismatch -> BLOCKED by hard gate.
    v_block = VerificationService(
        judge_fn=lambda claim, ev: json.dumps({"verdict": "supported", "reason": "looks ok"})
    )
    r_block = v_block.verify(
        query="max file size",
        answer="Knowgrid Base V1 enforces a maximum file size of 250 MB per upload [1].",
        citations=citations,
        retrieved_chunks=chunks,
    )
    assert r_block["status"] == "unsupported"
    assert r_block["verification_method"] == "deterministic+judge"
    assert any("blocked upgrade" in w for w in r_block["warnings"])

    # Judge tries to override fabricated citation -> BLOCKED.
    r_cite = v_block.verify(
        query="max file size",
        answer="Maximum file size is 100 MB [99].",
        citations=citations,
        retrieved_chunks=chunks,
    )
    assert r_cite["status"] == "unsupported"

    # Malformed JSON -> safe fallback to deterministic verdict + warning.
    v_bad = VerificationService(judge_fn=lambda claim, ev: "not-json!!!")
    r_bad = v_bad.verify(
        query="max file size",
        answer="Knowgrid Base V1 enforces a maximum file size of 100 MB per upload [1].",
        citations=citations,
        retrieved_chunks=chunks,
    )
    assert r_bad["status"] == "supported"
    assert any("malformed JSON" in w for w in r_bad["warnings"])

    # Timeout -> safe fallback + warning.
    def slow_judge(claim: str, ev: str) -> str:
        time.sleep(0.05)
        return json.dumps({"verdict": "unsupported"})

    v_slow = VerificationService(judge_fn=slow_judge, judge_timeout_seconds=0.01)
    r_slow = v_slow.verify(
        query="max file size",
        answer="Knowgrid Base V1 enforces a maximum file size of 100 MB per upload [1].",
        citations=citations,
        retrieved_chunks=chunks,
    )
    assert r_slow["status"] == "supported"
    assert any("timeout" in w for w in r_slow["warnings"])

    # Exception in judge -> safe fallback + warning.
    def broken_judge(claim: str, ev: str) -> str:
        raise RuntimeError("boom")

    v_err = VerificationService(judge_fn=broken_judge)
    r_err = v_err.verify(
        query="max file size",
        answer="Knowgrid Base V1 enforces a maximum file size of 100 MB per upload [1].",
        citations=citations,
        retrieved_chunks=chunks,
    )
    assert r_err["status"] == "supported"
    assert any("Judge call failed" in w for w in r_err["warnings"])


def test_disclaimer_missing_info_and_conflicting_sources() -> None:
    citations, chunks = _sample_sources()
    v = VerificationService()

    # Pure pretrained disclaimer with no citations -> unverified (never falsely supported).
    r_disc = v.verify(
        query="mars",
        answer=f"{MISSING_INFO_DISCLAIMER} Mars is the fourth planet from the Sun.",
        citations=[],
        retrieved_chunks=[],
    )
    assert r_disc["status"] == "unverified"
    assert r_disc["answer_source_note"] == "pretrained_disclaimer_present"

    # Conflicting sources (different docs + conflict cue).
    conflict_chunks = [
        {"document_id": "a", "chunk_id": "a_0", "filename": "a.txt", "page_number": 1, "text": "Draft A retains history for 30 days."},
        {"document_id": "b", "chunk_id": "b_0", "filename": "b.txt", "page_number": 1, "text": "Draft B retains history indefinitely and never expires."},
    ]
    conflict_cites = [
        {"index": 1, "document_id": "a", "chunk_id": "a_0", "filename": "a.txt", "page_number": 1, "snippet": conflict_chunks[0]["text"]},
        {"index": 2, "document_id": "b", "chunk_id": "b_0", "filename": "b.txt", "page_number": 1, "snippet": conflict_chunks[1]["text"]},
    ]
    r_conf = v.verify(
        query="retention",
        answer="Sources disagree: draft A retains history for 30 days [1], whereas draft B retains history indefinitely [2].",
        citations=conflict_cites,
        retrieved_chunks=conflict_chunks,
    )
    assert r_conf["status"] == "conflicting"
    assert r_conf["conflict_detected"] is True


def test_verifier_exception_falls_back_to_unverified() -> None:
    v = VerificationService()

    def boom(*args, **kwargs):
        raise RuntimeError("unexpected")

    v._verify_internal = boom  # type: ignore[method-assign]
    r = v.verify("q", "a [1]", [], [])
    assert r["status"] == "unverified"
    assert r["answer_source_note"] == "verification_error"


def test_sse_stream_emits_verification_event_and_skips_when_cancelled(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    db = Database(paths.sqlite_db)
    db.init_schema()
    now = "2026-12-20T00:00:00+00:00"
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO documents
            (id, original_filename, relative_path, file_type, file_size_bytes, status, created_at, updated_at)
            VALUES ('d1', 'limits.pdf', 'data/source_library/d1.pdf', 'pdf', 100, 'active', ?, ?)
            """,
            (now, now),
        )
    vs = VectorStore(paths.chroma_dir)
    bm25 = BM25Index(paths.bm25_dir / "bm25_index.json", paths.tmp_dir)
    chunk = {
        "document_id": "d1",
        "chunk_id": "d1_0000",
        "filename": "limits.pdf",
        "file_type": "pdf",
        "chunk_index": 0,
        "page_number": 1,
        "section_title": "Limits",
        "extraction_method": "pymupdf",
        "chunking_strategy": "recursive",
        "char_start": 0,
        "char_end": 66,
        "estimated_token_count": 16,
        "text": "Knowgrid Base V1 enforces a maximum file size of 100 MB per upload.",
    }
    vs.upsert_chunks([chunk], [_vec(0)])
    bm25.upsert_document("d1", [chunk])

    ret = RetrievalService(db=db, vector_store=vs, bm25_index=bm25)
    rag = RAGService(retrieval_service=ret, verifier=VerificationService())
    token = generate_launch_token()
    app = create_app(
        auth_token=token,
        db_path=paths.sqlite_db,
        paths=paths,
        retrieval_service=ret,
        rag_service=rag,
        embed_fn=lambda t: [_vec(0)],
        rerank_fn=None,
        generate_stream_fn=lambda msgs, **kw: iter(
            ["Knowgrid Base V1 enforces ", "a maximum file size of 100 MB per upload [1]."]
        ),
    )

    with TestClient(app) as client:
        r = client.post(
            "/api/v1/rag/generate",
            headers={TOKEN_HEADER_NAME: token},
            json={"query": "maximum file size", "stream": True},
        )
        assert r.status_code == 200
        events = [line[7:].strip() for line in r.text.splitlines() if line.startswith("event: ")]
        assert events == ["meta", "token", "token", "verification", "done"]
        assert '"verification_status": "supported"' in r.text

    # Cancelled stream must NOT emit verification event and must remain incomplete.
    flag = {"cancel": False}

    def cancelling(msgs, is_cancelled=None, **kw):
        yield "Partial "
        flag["cancel"] = True
        yield "text"

    cancelled_events = list(
        rag.generate_stream_events(
            query="maximum file size",
            embed_fn=lambda t: [_vec(0)],
            rerank_fn=None,
            generate_stream_fn=cancelling,
            is_cancelled=lambda: flag["cancel"],
        )
    )
    names = [e[0] for e in cancelled_events]
    assert "verification" not in names
    assert cancelled_events[-1] == ("done", {"status": "stopped", "verification_status": "incomplete"})


def test_v5_duplicate_citations_and_double_negation_limitation() -> None:
    citations, chunks = _sample_sources()
    v = VerificationService()

    # Duplicate citations in the same claim should deduplicate cleanly and stay valid.
    r_dup = v.verify(
        query="max file size",
        answer="Knowgrid Base V1 enforces a maximum file size of 100 MB per upload [1] [1].",
        citations=citations,
        retrieved_chunks=chunks,
    )
    assert r_dup["status"] == "supported"
    assert r_dup["valid_citations"] == [1]
    assert r_dup["invalid_citations"] == []

    # Documented deterministic limitation (V-2): double negation ("does not disallow")
    # evaluates to True under boolean negation presence, matching "does not allow".
    # Optional advisory judge_fn is needed to resolve double-negation semantics.
    r_dbl = v.verify(
        query="chat attachments",
        answer="Knowgrid does not disallow chat attachments in Base V1 [2].",
        citations=citations,
        retrieved_chunks=chunks,
    )
    assert r_dbl["verification_method"] == "deterministic"
    assert r_dbl["status"] in ("supported", "partially_supported", "unsupported")


def test_v5_non_streaming_rag_generate_attaches_verification(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    db = Database(paths.sqlite_db)
    db.init_schema()
    now = "2026-12-20T00:00:00+00:00"
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO documents
            (id, original_filename, relative_path, file_type, file_size_bytes, status, created_at, updated_at)
            VALUES ('d1', 'limits.pdf', 'data/source_library/d1.pdf', 'pdf', 100, 'active', ?, ?)
            """,
            (now, now),
        )
    vs = VectorStore(paths.chroma_dir)
    bm25 = BM25Index(paths.bm25_dir / "bm25_index.json", paths.tmp_dir)
    chunk = {
        "document_id": "d1",
        "chunk_id": "d1_0000",
        "filename": "limits.pdf",
        "file_type": "pdf",
        "chunk_index": 0,
        "page_number": 1,
        "section_title": "Limits",
        "extraction_method": "pymupdf",
        "chunking_strategy": "recursive",
        "char_start": 0,
        "char_end": 66,
        "estimated_token_count": 16,
        "text": "Knowgrid Base V1 enforces a maximum file size of 100 MB per upload.",
    }
    vs.upsert_chunks([chunk], [_vec(0)])
    bm25.upsert_document("d1", [chunk])

    ret = RetrievalService(db=db, vector_store=vs, bm25_index=bm25)
    rag = RAGService(retrieval_service=ret, verifier=VerificationService())
    result = rag.generate(
        query="max file size",
        embed_fn=lambda t: [_vec(0)],
        rerank_fn=None,
        generate_fn=lambda msgs, **kw: "Knowgrid Base V1 enforces a maximum file size of 100 MB per upload [1].",
    )
    assert result["verification_status"] == "supported"
    assert "verification" in result
    assert result["verification"]["valid_citations"] == [1]
