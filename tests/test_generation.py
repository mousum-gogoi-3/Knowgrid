"""Focused tests for Step 10B ModelManager, LlamaGenerationClient, RAGService & SSE API."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.auth import TOKEN_HEADER_NAME, generate_launch_token
from backend.bm25_index import BM25Index
from backend.db import Database
from backend.llama_client import (
    DEFAULT_EMBEDDING_DIM,
    GenerationClientError,
    LlamaGenerationClient,
)
from backend.main import create_app
from backend.model_manager import ModelManager, ModelManagerError
from backend.rag import (
    MAX_CONTEXT_CHARS,
    MISSING_INFO_DISCLAIMER,
    RAGService,
    build_context,
    build_messages,
)
from backend.retrieval import RetrievalService
from backend.vector_store import VectorStore
from config.paths import AppPaths
from config.settings import Settings, save_settings


def _vec(slot: int = 0) -> list[float]:
    v = [0.0] * DEFAULT_EMBEDDING_DIM
    v[slot] = 1.0
    return v


def _chunk(doc_id: str, idx: int, text: str, page: int = 1) -> dict:
    return {
        "document_id": doc_id,
        "chunk_id": f"{doc_id}_{idx:04d}",
        "filename": f"{doc_id}.pdf",
        "file_type": "pdf",
        "chunk_index": idx,
        "page_number": page,
        "section_title": "Intro",
        "extraction_method": "pymupdf",
        "chunking_strategy": "recursive",
        "char_start": 0,
        "char_end": len(text),
        "estimated_token_count": max(1, len(text) // 4),
        "text": text,
    }


def _seed_doc(db: Database, doc_id: str, status: str = "active") -> None:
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


def _setup_rag(tmp_path: Path):
    paths = AppPaths.from_root(tmp_path)
    db = Database(paths.sqlite_db)
    db.init_schema()
    vs = VectorStore(paths.chroma_dir)
    bm25 = BM25Index(paths.bm25_dir / "bm25_index.json", paths.tmp_dir)
    ret = RetrievalService(db=db, vector_store=vs, bm25_index=bm25)
    rag = RAGService(retrieval_service=ret, max_context_chars=MAX_CONTEXT_CHARS)
    return paths, db, vs, bm25, ret, rag


def test_generation_client_non_streaming_streaming_and_security() -> None:
    secret = "gen-secret-key"

    def json_handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("authorization") == f"Bearer {secret}"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Answer [1]."}}]},
        )

    c = LlamaGenerationClient(
        base_url="http://127.0.0.1:18082",
        api_key=secret,
        transport=httpx.MockTransport(json_handler),
    )
    assert c.generate([{"role": "user", "content": "hi"}]) == "Answer [1]."

    def sse_handler(req: httpx.Request) -> httpx.Response:
        body = (
            'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode("utf-8"))

    cs = LlamaGenerationClient(
        base_url="http://127.0.0.1:18082",
        api_key=secret,
        transport=httpx.MockTransport(sse_handler),
    )
    assert list(cs.generate_stream([{"role": "user", "content": "hi"}])) == ["Hel", "lo"]

    with pytest.raises(GenerationClientError):
        LlamaGenerationClient(base_url="http://evil.example:8080")


class _FakeProc:
    def __init__(self) -> None:
        self.terminated = False
        self.returncode: int | None = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.returncode = -9


def test_model_manager_single_active_model_switching_and_unload(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    llama_dir = tmp_path / "llama"
    llama_dir.mkdir()
    (llama_dir / "llama-server.exe").write_bytes(b"stub")
    (paths.models_dir / "embed.gguf").write_bytes(b"e")
    (paths.models_dir / "rerank.gguf").write_bytes(b"r")
    gen_model = tmp_path / "gen.gguf"
    gen_model.write_bytes(b"g")

    settings = Settings(
        llama_dir=str(llama_dir),
        generation_model_path=str(gen_model),
        embedding_model_file="embed.gguf",
        reranker_model_file="rerank.gguf",
    )
    launched: list[tuple[list[str], _FakeProc]] = []

    def fake_popen(cmd, **kw):
        p = _FakeProc()
        launched.append((cmd, p))
        return p

    mm = ModelManager(
        settings=settings,
        paths=paths,
        popen_fn=fake_popen,
        health_check_fn=lambda url, key: True,
    )

    url1, key1 = mm.ensure_model("embedding")
    assert mm.active_slot == "embedding"
    assert url1.startswith("http://127.0.0.1:")
    assert len(launched) == 1
    assert "--embedding" in launched[0][0]
    assert "-c" in launched[0][0] and "4096" in launched[0][0]
    assert "--api-key" in launched[0][0]

    # Switching to generation MUST terminate the embedding server first (8 GB VRAM rule)
    url2, key2 = mm.ensure_model("generation")
    assert mm.active_slot == "generation"
    assert launched[0][1].terminated is True
    assert len(launched) == 2
    assert key1 != key2
    assert "--lora" not in launched[1][0]  # Base V1.0 uses base model

    mm.unload_all()
    assert mm.active_slot is None
    assert launched[1][1].terminated is True

    # Missing model raises clear ModelManagerError
    with pytest.raises(ModelManagerError):
        mm.ensure_model("unknown_slot")


def test_lazy_main_wiring_only_when_llama_dir_configured(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    # Without llama_dir -> stays unconfigured (keeps unit tests isolated)
    app_no_llama = create_app(auth_token=generate_launch_token(), db_path=paths.sqlite_db, paths=paths)
    assert app_no_llama.state.model_manager is None
    assert app_no_llama.state.rag_service is None

    # With llama_dir configured -> wires lazily WITHOUT spawning llama-server
    save_settings(Settings(llama_dir=str(tmp_path / "llama")), paths=paths)
    app_wired = create_app(auth_token=generate_launch_token(), db_path=paths.sqlite_db, paths=paths)
    assert app_wired.state.model_manager is not None
    assert app_wired.state.model_manager.active_slot is None
    assert app_wired.state.rag_service is not None


def test_context_budget_citations_and_4way_prompt_rules() -> None:
    chunks = [
        _chunk("doc1", 0, "A" * 500, page=2),
        _chunk("doc2", 1, "B" * 500, page=4),
    ]
    ctx, cites = build_context(chunks, max_context_chars=700)
    assert len(cites) == 1
    assert cites[0]["index"] == 1
    assert cites[0]["document_id"] == "doc1"
    assert cites[0]["chunk_id"] == "doc1_0000"
    assert cites[0]["page_number"] == 2
    assert "relative_path" not in cites[0]
    assert "[1] Source: doc1.pdf | Page: 2" in ctx

    msgs_grounded = build_messages("Explain A", ctx)
    assert MISSING_INFO_DISCLAIMER in msgs_grounded[0]["content"]
    assert "PARTIAL EVIDENCE" in msgs_grounded[0]["content"]
    assert "CONFLICTING EVIDENCE" in msgs_grounded[0]["content"]

    msgs_empty = build_messages("Unknown topic", "")
    assert MISSING_INFO_DISCLAIMER in msgs_empty[-1]["content"]


def test_rag_api_sse_json_empty_library_and_auth(tmp_path: Path) -> None:
    paths, db, vs, bm25, ret, rag = _setup_rag(tmp_path)
    token = generate_launch_token()
    app = create_app(
        auth_token=token,
        db_path=paths.sqlite_db,
        paths=paths,
        retrieval_service=ret,
        rag_service=rag,
        embed_fn=lambda t: [_vec(0)],
        rerank_fn=lambda q, d: [{"index": i, "relevance_score": 1.0} for i in range(len(d))],
        generate_fn=lambda msgs, **kw: "Grounded reply [1].",
        generate_stream_fn=lambda msgs, **kw: iter(["Grounded ", "reply [1]."]),
    )
    headers = {TOKEN_HEADER_NAME: token}

    with TestClient(app) as client:
        # Unauthenticated -> 401
        assert client.post("/api/v1/rag/generate", json={"query": "hi"}).status_code == 401
        # Empty query -> 400
        assert client.post("/api/v1/rag/generate", headers=headers, json={"query": "  "}).status_code == 400

        # Empty library -> pretrained hint & unverified status
        r_empty = client.post("/api/v1/rag/generate", headers=headers, json={"query": "What is Mars?", "stream": False})
        assert r_empty.status_code == 200
        assert r_empty.json()["answer_source_hint"] == "pretrained"
        assert r_empty.json()["citations"] == []
        assert r_empty.json()["verification_status"] == "unverified"

        # Seed active doc & test SSE event order: meta -> token* -> done
        _seed_doc(db, "d1", "active")
        c = _chunk("d1", 0, "Knowgrid uses hybrid retrieval.")
        vs.upsert_chunks([c], [_vec(0)])
        bm25.upsert_document("d1", [c])

        r_sse = client.post("/api/v1/rag/generate", headers=headers, json={"query": "hybrid retrieval", "stream": True})
        assert r_sse.status_code == 200
        assert "text/event-stream" in r_sse.headers["content-type"]
        events = [
            line[7:].strip()
            for line in r_sse.text.splitlines()
            if line.startswith("event: ")
        ]
        assert events == ["meta", "token", "token", "done"]
        assert '"verification_status": "unverified"' in r_sse.text
        assert '"status": "complete"' in r_sse.text


def test_rag_stream_cancellation_and_generation_error(tmp_path: Path) -> None:
    paths, db, vs, bm25, ret, rag = _setup_rag(tmp_path)

    cancelled = {"flag": False}

    def cancelling_stream(msgs, is_cancelled=None, **kw):
        yield "Part1 "
        cancelled["flag"] = True
        yield "Part2"

    events = list(
        rag.generate_stream_events(
            query="question",
            embed_fn=lambda t: [_vec(0)],
            rerank_fn=None,
            generate_stream_fn=cancelling_stream,
            is_cancelled=lambda: cancelled["flag"],
        )
    )
    assert events[-1] == ("done", {"status": "stopped", "verification_status": "incomplete"})

    def failing_stream(msgs, **kw):
        raise RuntimeError("llama crashed")
        yield  # pragma: no cover

    err_events = list(
        rag.generate_stream_events(
            query="question",
            embed_fn=lambda t: [_vec(0)],
            rerank_fn=None,
            generate_stream_fn=failing_stream,
        )
    )
    assert err_events[-1][0] == "done"
    assert err_events[-1][1]["status"] == "error"
    assert err_events[-1][1]["verification_status"] == "incomplete"


def _make_stub_model_manager(tmp_path: Path) -> ModelManager:
    paths = AppPaths.from_root(tmp_path)
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    llama_dir = tmp_path / "llama"
    llama_dir.mkdir(exist_ok=True)
    (llama_dir / "llama-server.exe").write_bytes(b"stub")
    (paths.models_dir / "embed.gguf").write_bytes(b"e")
    (paths.models_dir / "rerank.gguf").write_bytes(b"r")
    gen_model = tmp_path / "gen.gguf"
    gen_model.write_bytes(b"g")
    settings = Settings(
        llama_dir=str(llama_dir),
        generation_model_path=str(gen_model),
        embedding_model_file="embed.gguf",
        reranker_model_file="rerank.gguf",
    )
    return ModelManager(
        settings=settings,
        paths=paths,
        popen_fn=lambda cmd, **kw: _FakeProc(),
        health_check_fn=lambda url, key: True,
    )


def test_g1_model_manager_stream_single_thread_and_lock_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G-1: Normal SSE streaming through real ModelManager.generate_stream_fn."""
    import threading

    paths, db, vs, bm25, ret, rag = _setup_rag(tmp_path)
    _seed_doc(db, "d1", "active")
    c = _chunk("d1", 0, "Knowgrid uses single-thread streaming.")
    vs.upsert_chunks([c], [_vec(0)])
    bm25.upsert_document("d1", [c])

    mm = _make_stub_model_manager(tmp_path)
    seen_threads: list[int] = []
    closed_threads: list[int] = []

    def fake_gen_stream(self, messages, temperature=0.2, max_tokens=1024, is_cancelled=None):
        try:
            for tok in ("One ", "two ", "three."):
                seen_threads.append(threading.get_ident())
                yield tok
        finally:
            closed_threads.append(threading.get_ident())

    monkeypatch.setattr(LlamaGenerationClient, "generate_stream", fake_gen_stream)

    token = generate_launch_token()
    app = create_app(
        auth_token=token,
        db_path=paths.sqlite_db,
        paths=paths,
        retrieval_service=ret,
        rag_service=rag,
        model_manager=mm,
        embed_fn=lambda t: [_vec(0)],
        rerank_fn=None,
        generate_stream_fn=mm.generate_stream_fn,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/rag/generate",
            headers={TOKEN_HEADER_NAME: token},
            json={"query": "single-thread streaming", "stream": True},
        )
        assert resp.status_code == 200
        events = [
            line[7:].strip()
            for line in resp.text.splitlines()
            if line.startswith("event: ")
        ]
        assert events == ["meta", "token", "token", "token", "done"]
        assert '"status": "complete"' in resp.text
        assert '"verification_status": "unverified"' in resp.text

    # All yields and generator cleanup MUST run on the exact same owning thread.
    assert len(seen_threads) == 3
    assert len(closed_threads) == 1
    assert set(seen_threads) == set(closed_threads)
    # No leaked worker threads.
    assert not [t for t in threading.enumerate() if t.name == "knowgrid-rag-stream" and t.is_alive()]
    # Subsequent model switch on another thread MUST succeed without deadlock/RuntimeError.
    result: dict[str, str | None] = {}

    def switch_slot() -> None:
        mm.ensure_model("embedding")
        result["slot"] = mm.active_slot

    t = threading.Thread(target=switch_slot)
    t.start()
    t.join(timeout=3.0)
    assert not t.is_alive()
    assert result["slot"] == "embedding"
    mm.unload_all()


def test_g1_client_disconnect_and_cancellation_release_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G-1: Mid-stream client disconnect closes generator on owning thread & releases lock."""
    import threading
    import time
    from fastapi import Request

    paths, db, vs, bm25, ret, rag = _setup_rag(tmp_path)
    mm = _make_stub_model_manager(tmp_path)
    closed_event = threading.Event()
    seen_threads: list[int] = []
    closed_threads: list[int] = []

    def fake_gen_stream(self, messages, temperature=0.2, max_tokens=1024, is_cancelled=None):
        try:
            for i in range(100):
                if is_cancelled is not None and is_cancelled():
                    return
                seen_threads.append(threading.get_ident())
                yield f"tok{i} "
                time.sleep(0.02)
        finally:
            closed_threads.append(threading.get_ident())
            closed_event.set()

    monkeypatch.setattr(LlamaGenerationClient, "generate_stream", fake_gen_stream)

    # Simulate client disconnecting after initial checks (on 3rd poll).
    poll_count = {"n": 0}

    async def fake_is_disconnected(self) -> bool:
        poll_count["n"] += 1
        return poll_count["n"] >= 3

    monkeypatch.setattr(Request, "is_disconnected", fake_is_disconnected)

    token = generate_launch_token()
    app = create_app(
        auth_token=token,
        db_path=paths.sqlite_db,
        paths=paths,
        retrieval_service=ret,
        rag_service=rag,
        model_manager=mm,
        embed_fn=lambda t: [_vec(0)],
        rerank_fn=None,
        generate_stream_fn=mm.generate_stream_fn,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/rag/generate",
            headers={TOKEN_HEADER_NAME: token},
            json={"query": "disconnect test", "stream": True},
        )
        assert resp.status_code == 200
        assert '"status": "stopped"' in resp.text
        assert '"verification_status": "incomplete"' in resp.text

    assert closed_event.is_set()
    assert len(closed_threads) == 1
    assert set(seen_threads).issubset(set(closed_threads))
    assert not [t for t in threading.enumerate() if t.name == "knowgrid-rag-stream" and t.is_alive()]

    # Verify lock is completely free on a separate thread.
    result: dict[str, str | None] = {}

    def switch_slot() -> None:
        mm.ensure_model("embedding")
        result["slot"] = mm.active_slot

    t = threading.Thread(target=switch_slot)
    t.start()
    t.join(timeout=3.0)
    assert not t.is_alive()
    assert result["slot"] == "embedding"
    mm.unload_all()


def test_g1_pre_cancelled_stream_does_not_load_model(tmp_path: Path) -> None:
    """G-1: Pre-cancelled stream returns immediately without loading generation slot."""
    mm = _make_stub_model_manager(tmp_path)
    out = list(mm.generate_stream_fn([{"role": "user", "content": "hi"}], is_cancelled=lambda: True))
    assert out == []
    assert mm.active_slot is None
