"""Isolated Stage D tests for RAG chat_id, follow-up history & idempotency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.auth import TOKEN_HEADER_NAME, generate_launch_token
from backend.chats import ChatService
from backend.main import create_app
from backend.rag import MAX_CONTEXT_CHARS, MAX_HISTORY_CHARS, RAGService, build_messages
from config.paths import AppPaths


class _StubRetrieval:
    def retrieve(self, query: str, embed_fn=None, rerank_fn=None) -> dict[str, Any]:
        return {
            "status": "ok",
            "degraded": False,
            "rerank_applied": False,
            "failed_sources": [],
            "warnings": [],
            "results": [
                {
                    "chunk_id": "ck-1",
                    "document_id": "doc-1",
                    "filename": "notes.pdf",
                    "page_number": 2,
                    "section_title": "Overview",
                    "text": "Hybrid retrieval combines vector search and BM25.",
                }
            ],
        }


def _make_app(tmp_path: Path, recorded_messages: list[list[dict[str, str]]]):
    token = generate_launch_token()
    paths = AppPaths.from_root(tmp_path)
    rag_svc = RAGService(retrieval_service=_StubRetrieval())  # type: ignore[arg-type]

    def _gen_fn(messages: list[dict[str, str]], temperature: float = 0.2, max_tokens: int = 1024) -> str:
        recorded_messages.append(messages)
        return "Grounded answer [1]."

    def _gen_stream_fn(
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        is_cancelled=None,
    ):
        recorded_messages.append(messages)
        yield "Grounded "
        yield "stream [1]."

    app = create_app(
        auth_token=token,
        db_path=paths.sqlite_db,
        paths=paths,
        rag_service=rag_svc,
        generate_fn=_gen_fn,
        generate_stream_fn=_gen_stream_fn,
    )
    return TestClient(app), token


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


def test_stateless_ask_without_chat_id_remains_compatible(tmp_path: Path) -> None:
    recorded: list[list[dict[str, str]]] = []
    client, token = _make_app(tmp_path, recorded)
    headers = {TOKEN_HEADER_NAME: token}
    with client:
        resp = client.post(
            "/api/v1/rag/generate",
            headers=headers,
            json={"query": "What is hybrid retrieval?", "stream": False},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["answer"] == "Grounded answer [1]."
        assert body["citations"][0]["filename"] == "notes.pdf"
        assert "chat_id" not in body
        assert "user_message_id" not in body
        # No chat created in SQLite for stateless calls.
        assert client.get("/api/v1/chats", headers=headers).json()["total"] == 0


def test_valid_invalid_and_nonexistent_chat_id(tmp_path: Path) -> None:
    recorded: list[list[dict[str, str]]] = []
    client, token = _make_app(tmp_path, recorded)
    headers = {TOKEN_HEADER_NAME: token}
    with client:
        # Nonexistent or blank chat_id -> 404 without running generation.
        assert (
            client.post(
                "/api/v1/rag/generate",
                headers=headers,
                json={"query": "Hi", "stream": False, "chat_id": "missing-id"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/v1/rag/generate",
                headers=headers,
                json={"query": "Hi", "stream": False, "chat_id": "   "},
            ).status_code
            == 404
        )
        assert recorded == []

        # Create chat & ask non-streaming -> associates & persists user message only (Stage D).
        chat = client.post("/api/v1/chats", headers=headers, json={"title": "My Chat"}).json()
        r_ok = client.post(
            "/api/v1/rag/generate",
            headers=headers,
            json={
                "query": "Explain hybrid retrieval",
                "stream": False,
                "chat_id": chat["id"],
                "client_request_id": "req-1",
            },
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["chat_id"] == chat["id"]
        assert body["user_message_id"]
        assert body["answer"] == "Grounded answer [1]."
        assert body["citations"][0]["chunk_id"] == "ck-1"

        msgs = client.get(f"/api/v1/chats/{chat['id']}/messages", headers=headers).json()["messages"]
        # Stage E persists both user message and paired finalized assistant message.
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "Explain hybrid retrieval"
        assert msgs[0]["client_request_id"] == "req-1"
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["content"] == "Grounded answer [1]."
        assert msgs[1]["verification_status"] == "unverified"


def test_duplicate_client_request_id_returns_409_and_skips_generation(tmp_path: Path) -> None:
    recorded: list[list[dict[str, str]]] = []
    client, token = _make_app(tmp_path, recorded)
    headers = {TOKEN_HEADER_NAME: token}
    with client:
        chat = client.post("/api/v1/chats", headers=headers, json={"title": "Idem"}).json()
        r1 = client.post(
            "/api/v1/rag/generate",
            headers=headers,
            json={
                "query": "First attempt",
                "stream": False,
                "chat_id": chat["id"],
                "client_request_id": "dup-id-1",
            },
        )
        assert r1.status_code == 200
        assert len(recorded) == 1

        # Retry with same client_request_id -> deterministic 409, no second generation, no duplicate row.
        r2 = client.post(
            "/api/v1/rag/generate",
            headers=headers,
            json={
                "query": "First attempt",
                "stream": False,
                "chat_id": chat["id"],
                "client_request_id": "dup-id-1",
            },
        )
        assert r2.status_code == 409
        assert len(recorded) == 1
        msgs = client.get(f"/api/v1/chats/{chat['id']}/messages", headers=headers).json()["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant"]


def test_followup_history_bounds_order_and_streaming_meta(tmp_path: Path) -> None:
    recorded: list[list[dict[str, str]]] = []
    client, token = _make_app(tmp_path, recorded)
    headers = {TOKEN_HEADER_NAME: token}
    with client:
        chat = client.post("/api/v1/chats", headers=headers, json={"title": "Follow-up"}).json()
        svc: ChatService = client.app.state.chat_service  # type: ignore[attr-defined]
        # 5 completed turns + 1 incomplete + 1 orphan user prompt.
        for i in range(5):
            svc.add_message(chat["id"], "user", f"Q{i}")
            svc.add_message(chat["id"], "assistant", f"A{i}", verification_status="supported")
        svc.add_message(chat["id"], "user", "Q-inc")
        svc.add_message(chat["id"], "assistant", "partial", verification_status="incomplete")
        svc.add_message(chat["id"], "user", "Q-orphan")

        resp = client.post(
            "/api/v1/rag/generate",
            headers=headers,
            json={"query": "Follow-up question", "stream": True, "chat_id": chat["id"]},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        meta = next(p for name, p in events if name == "meta")
        assert meta["chat_id"] == chat["id"]
        assert meta["user_message_id"]
        assert meta["citations"][0]["filename"] == "notes.pdf"

        sent_messages = recorded[0]
        # system + 4 completed turns (Q1..Q4, A1..A4) + current user query.
        history_msgs = sent_messages[1:-1]
        assert [m["content"] for m in history_msgs] == ["Q1", "A1", "Q2", "A2", "Q3", "A3", "Q4", "A4"]
        assert "Q-inc" not in str(history_msgs)
        assert "Q-orphan" not in str(history_msgs)
        assert "Follow-up question" in sent_messages[-1]["content"]


def test_build_messages_defensive_history_budget_preserves_rag_context() -> None:
    assert MAX_CONTEXT_CHARS == 12000
    assert MAX_HISTORY_CHARS == 2000
    long_history = [
        {"role": "user", "content": f"U{i} " + ("x" * 600)}
        for i in range(6)
    ]
    msgs = build_messages("Current?", "R" * 12000, history=long_history)
    hist_chars = sum(len(m["content"]) for m in msgs[1:-1])
    assert hist_chars <= MAX_HISTORY_CHARS
    assert len(msgs[-1]["content"]) >= 12000


def test_lazy_create_chat_on_first_question(tmp_path: Path) -> None:
    recorded: list[list[dict[str, str]]] = []
    client, token = _make_app(tmp_path, recorded)
    headers = {TOKEN_HEADER_NAME: token}
    with client:
        resp = client.post(
            "/api/v1/rag/generate",
            headers=headers,
            json={
                "query": "Explain hybrid retrieval in Knowgrid",
                "stream": False,
                "create_chat": True,
                "client_request_id": "lazy-1",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        chat_id = body["chat_id"]
        assert chat_id
        chats = client.get("/api/v1/chats", headers=headers).json()["chats"]
        assert len(chats) == 1
        assert chats[0]["id"] == chat_id
        assert chats[0]["title"] == "Explain hybrid retrieval in Knowgrid"
