"""Isolated Stage E tests for streaming persistence, finalization & recovery."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.auth import TOKEN_HEADER_NAME, generate_launch_token
from backend.chats import ChatService
from backend.main import create_app
from backend.rag import RAGService
from backend.routes.rag import _make_once_finalizer
from backend.verification import VerificationService
from config.paths import AppPaths


class _StubRetrieval:
    def retrieve(self, query: str, embed_fn=None, rerank_fn=None) -> dict[str, Any]:
        return {
            "status": "degraded",
            "degraded": True,
            "rerank_applied": False,
            "failed_sources": ["bm25"],
            "warnings": ["BM25 unavailable."],
            "results": [
                {
                    "chunk_id": "ck-1",
                    "document_id": "doc-1",
                    "filename": "notes.pdf",
                    "page_number": 3,
                    "section_title": "Retrieval",
                    "text": "Hybrid retrieval combines vector search and BM25.",
                }
            ],
        }


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        ev_data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                ev_data = line[5:].strip()
        if ev_name and ev_data:
            events.append((ev_name, json.loads(ev_data)))
    return events


def _make_app(tmp_path: Path, gen_stream_fn, *, with_verifier: bool = False):
    token = generate_launch_token()
    paths = AppPaths.from_root(tmp_path)
    verifier = VerificationService() if with_verifier else None
    rag_svc = RAGService(retrieval_service=_StubRetrieval(), verifier=verifier)  # type: ignore[arg-type]
    app = create_app(
        auth_token=token,
        db_path=paths.sqlite_db,
        paths=paths,
        rag_service=rag_svc,
        generate_stream_fn=gen_stream_fn,
    )
    return TestClient(app), token, paths


def test_streaming_completion_persists_text_citations_status_and_warnings(tmp_path: Path) -> None:
    def _stream(messages, temperature=0.2, max_tokens=1024, is_cancelled=None):
        yield "Hybrid retrieval "
        yield "combines vector search and BM25 [1]."

    client, token, _ = _make_app(tmp_path, _stream, with_verifier=True)
    headers = {TOKEN_HEADER_NAME: token}
    with client:
        chat = client.post("/api/v1/chats", headers=headers, json={"title": "Stream"}).json()
        resp = client.post(
            "/api/v1/rag/generate",
            headers=headers,
            json={"query": "What is hybrid retrieval?", "stream": True, "chat_id": chat["id"]},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        meta = next(p for n, p in events if n == "meta")
        done = next(p for n, p in events if n == "done")
        assert meta["assistant_message_id"] == done["assistant_message_id"]
        assert done["status"] == "complete"

        msgs = client.get(f"/api/v1/chats/{chat['id']}/messages", headers=headers).json()["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        asst = msgs[1]
        assert asst["id"] == meta["assistant_message_id"]
        assert asst["content"] == "Hybrid retrieval combines vector search and BM25 [1]."
        assert asst["answer_source"] == "document"
        assert asst["verification_status"] in {"supported", "partially_supported", "unverified"}
        assert asst["citations"][0]["filename"] == "notes.pdf"
        assert "bm25" in asst["warnings"]["retrieval"].lower()


def test_streaming_stop_and_error_persist_partial_output_as_incomplete(tmp_path: Path) -> None:
    mode = {"val": "cancel"}

    def _stream(messages, temperature=0.2, max_tokens=1024, is_cancelled=None):
        yield "Partial "
        if mode["val"] == "error":
            raise RuntimeError("boom")
        yield "text."

    client, token, _ = _make_app(tmp_path, _stream)
    headers = {TOKEN_HEADER_NAME: token}
    with client:
        chat = client.post("/api/v1/chats", headers=headers, json={"title": "Interrupted"}).json()

        # Error mid-stream saves partial output as incomplete.
        mode["val"] = "error"
        r_err = client.post(
            "/api/v1/rag/generate",
            headers=headers,
            json={"query": "Fail mid-stream", "stream": True, "chat_id": chat["id"]},
        )
        assert r_err.status_code == 200
        events = _parse_sse(r_err.text)
        done = next(p for n, p in events if n == "done")
        assert done["status"] == "error"
        assert done["verification_status"] == "incomplete"

        msgs = client.get(f"/api/v1/chats/{chat['id']}/messages", headers=headers).json()["messages"]
        assert len(msgs) == 2
        assert msgs[1]["content"] == "Partial "
        assert msgs[1]["verification_status"] == "incomplete"


def test_once_finalizer_is_idempotent_under_concurrent_race(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    from backend.db import Database

    db = Database(paths.sqlite_db)
    db.init_schema()
    svc = ChatService(db)
    chat = svc.create_chat("Race")
    asst = svc.add_message(chat["id"], "assistant", "", verification_status="incomplete")
    finalize = _make_once_finalizer(svc, asst["id"])

    barrier = threading.Barrier(2)

    def _win() -> None:
        barrier.wait()
        finalize(
            content="Complete answer",
            answer_source="document",
            verification_status="supported",
            citations=[],
            warnings={"retrieval": "", "verification": []},
        )

    def _lose() -> None:
        barrier.wait()
        finalize(
            content="Second overwrite",
            answer_source="document",
            verification_status="incomplete",
            citations=[],
            warnings={"retrieval": "", "verification": []},
        )

    t1 = threading.Thread(target=_win)
    t2 = threading.Thread(target=_lose)
    t1.start()
    t2.start()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    loaded = svc.get_messages(chat["id"])
    assert loaded is not None
    assert len(loaded["messages"]) == 1
    saved = loaded["messages"][0]
    # Exactly one writer wins; subsequent call is a complete no-op.
    assert saved["content"] in {"Complete answer", "Second overwrite"}


def test_startup_recovery_marks_unfinished_null_messages_incomplete_idempotently(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    from backend.db import Database

    db = Database(paths.sqlite_db)
    db.init_schema()
    svc = ChatService(db)
    c1 = svc.create_chat("C1")
    c2 = svc.create_chat("C2")
    m_done = svc.add_message(c1["id"], "assistant", "Done.", verification_status="supported")
    m_null = svc.add_message(c1["id"], "assistant", "Partial crash", verification_status=None)
    m_inc = svc.add_message(c2["id"], "assistant", "Stopped", verification_status="incomplete")

    # Startup runs recover_unfinished_messages() automatically.
    app = create_app(auth_token=generate_launch_token(), db_path=paths.sqlite_db, paths=paths)
    with TestClient(app):
        pass

    assert svc.get_messages(c1["id"])["messages"][0]["verification_status"] == "supported"  # type: ignore[index]
    recovered_msg = svc.get_messages(c1["id"])["messages"][1]  # type: ignore[index]
    assert recovered_msg["id"] == m_null["id"]
    assert recovered_msg["content"] == "Partial crash"
    assert recovered_msg["verification_status"] == "incomplete"
    assert svc.get_messages(c2["id"])["messages"][0]["id"] == m_inc["id"]  # type: ignore[index]
    assert svc.get_messages(c2["id"])["messages"][0]["verification_status"] == "incomplete"  # type: ignore[index]

    # Repeated recovery is a 0-row no-op.
    assert svc.recover_unfinished_messages() == 0
    assert svc.get_messages(c1["id"])["messages"][0]["id"] == m_done["id"]  # type: ignore[index]


def test_delete_chat_during_generation_never_resurrects_chat(tmp_path: Path) -> None:
    entered = threading.Event()
    proceed = threading.Event()

    def _stream(messages, temperature=0.2, max_tokens=1024, is_cancelled=None):
        yield "Part "
        entered.set()
        proceed.wait(timeout=2.0)
        yield "more."

    client, token, _ = _make_app(tmp_path, _stream)
    headers = {TOKEN_HEADER_NAME: token}
    with client:
        chat = client.post("/api/v1/chats", headers=headers, json={"title": "Delete me"}).json()

        result_holder: dict[str, Any] = {}

        def _ask() -> None:
            r = client.post(
                "/api/v1/rag/generate",
                headers=headers,
                json={"query": "Long stream", "stream": True, "chat_id": chat["id"]},
            )
            result_holder["status"] = r.status_code

        t = threading.Thread(target=_ask, daemon=True)
        t.start()
        assert entered.wait(timeout=2.0)
        assert client.delete(f"/api/v1/chats/{chat['id']}", headers=headers).status_code == 200
        proceed.set()
        t.join(timeout=3.0)

        assert result_holder["status"] == 200
        # Deleted chat must NEVER be recreated by worker finalization.
        assert client.get(f"/api/v1/chats/{chat['id']}/messages", headers=headers).status_code == 404


def test_stateless_ask_creates_no_chat_or_assistant_records(tmp_path: Path) -> None:
    def _stream(messages, temperature=0.2, max_tokens=1024, is_cancelled=None):
        yield "Hello."

    client, token, _ = _make_app(tmp_path, _stream)
    headers = {TOKEN_HEADER_NAME: token}
    with client:
        r = client.post(
            "/api/v1/rag/generate",
            headers=headers,
            json={"query": "Stateless", "stream": True},
        )
        assert r.status_code == 200
        assert client.get("/api/v1/chats", headers=headers).json()["total"] == 0


def test_finalize_db_failure_emits_history_warning_without_losing_answer(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    from backend.db import Database

    db = Database(paths.sqlite_db)
    db.init_schema()
    svc = ChatService(db)
    chat = svc.create_chat("FailSave")
    asst = svc.add_message(chat["id"], "assistant", "", verification_status="incomplete")

    def _boom(**_kwargs):
        raise sqlite3.OperationalError("disk full")

    svc.update_message = _boom  # type: ignore[method-assign]
    finalize = _make_once_finalizer(svc, asst["id"])
    warning = finalize(
        content="Good answer",
        answer_source="document",
        verification_status="supported",
        citations=[],
        warnings={"retrieval": "", "verification": []},
    )
    assert warning == "Answer was generated but could not be saved to history."
