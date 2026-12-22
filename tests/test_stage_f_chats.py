"""Isolated Stage F tests for desktop conversation API client & AppBridge."""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

import httpx
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QGuiApplication

from desktop.api_client import ApiClientError, BackendApiClient, TOKEN_HEADER_NAME
from desktop.backend_process import BackendState
from desktop.bridge import AppBridge


def _ensure_qt_app() -> QGuiApplication:
    app = QGuiApplication.instance()
    if app is None:
        app = QGuiApplication([])
    return app  # type: ignore[return-value]


def _pump_until(pred, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if pred():
            return
        time.sleep(0.01)


def test_api_client_chat_crud_auth_and_malformed_handling() -> None:
    seen: list[tuple[str, str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url.path), request.headers.get(TOKEN_HEADER_NAME)))
        path = request.url.path
        if request.method == "POST" and path == "/api/v1/chats":
            return httpx.Response(201, json={"id": "c1", "title": "My Chat", "created_at": "t", "updated_at": "t", "message_count": 0})
        if request.method == "GET" and path == "/api/v1/chats":
            assert request.url.params.get("limit") == "10"
            assert request.url.params.get("offset") == "5"
            return httpx.Response(200, json={"chats": [{"id": "c1", "title": "My Chat"}], "total": 1})
        if request.method == "GET" and path == "/api/v1/chats/c1/messages":
            return httpx.Response(200, json={"chat": {"id": "c1", "title": "My Chat"}, "messages": []})
        if request.method == "PATCH" and path == "/api/v1/chats/c1":
            return httpx.Response(200, json={"id": "c1", "title": "Renamed"})
        if request.method == "DELETE" and path == "/api/v1/chats/c1":
            return httpx.Response(200, json={"id": "c1", "status": "deleted"})
        if path == "/api/v1/chats/bad/messages":
            return httpx.Response(200, json={"unexpected": True})
        if path == "/api/v1/chats/missing/messages":
            return httpx.Response(404, json={"detail": "Conversation not found."})
        return httpx.Response(404)

    client = BackendApiClient(
        base_url="http://127.0.0.1:9999",
        token="secret-tok",
        transport=httpx.MockTransport(handler),
    )

    assert client.create_chat("My Chat")["id"] == "c1"
    assert client.list_chats(limit=10, offset=5)["total"] == 1
    assert client.get_chat_messages("c1")["messages"] == []
    assert client.rename_chat("c1", "Renamed")["title"] == "Renamed"
    assert client.delete_chat("c1")["status"] == "deleted"

    assert all(tok == "secret-tok" for _, _, tok in seen)

    with pytest.raises(ApiClientError):
        client.get_chat_messages("bad")

    with pytest.raises(ApiClientError) as exc_404:
        client.get_chat_messages("missing")
    assert exc_404.value.status_code == 404


def test_api_client_stream_rag_generate_sends_chat_and_request_ids() -> None:
    captured_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_body
        captured_body = json.loads(request.content.decode("utf-8"))
        sse = (
            "event: meta\n"
            'data: {"chat_id":"c1","user_message_id":"u1","assistant_message_id":"a1","citations":[]}\n\n'
            "event: token\n"
            'data: {"delta":"Hi"}\n\n'
            "event: done\n"
            'data: {"status":"complete","verification_status":"unverified","assistant_message_id":"a1","history_warning":"Saved with warning"}\n\n'
        )
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse.encode("utf-8"))

    client = BackendApiClient(
        base_url="http://127.0.0.1:9999",
        token="tok",
        transport=httpx.MockTransport(handler),
    )
    events: list[tuple[str, dict[str, Any]]] = []
    client.stream_rag_generate(
        "Hello",
        cancel_event=threading.Event(),
        chat_id="c1",
        client_request_id="req-stable",
        on_event=lambda n, p: events.append((n, p)),
    )
    assert captured_body == {
        "query": "Hello",
        "stream": True,
        "chat_id": "c1",
        "client_request_id": "req-stable",
    }
    assert events[0][1]["chat_id"] == "c1"
    assert events[0][1]["user_message_id"] == "u1"
    assert events[-1][1]["history_warning"] == "Saved with warning"


def test_bridge_first_turn_creates_chat_once_and_reuses_request_id_on_retry() -> None:
    _ensure_qt_app()

    class _FakeHistoryApi:
        def __init__(self) -> None:
            self.create_calls = 0
            self.stream_calls: list[tuple[str | None, str | None]] = []
            self.fail_first_stream = True

        def get_status(self):
            return {"status": "ok", "ready": True, "database_ready": True}

        def get_index_status(self):
            return {"available": False, "in_sync": None}

        def clear_credentials(self):
            return None

        def create_chat(self, title=None):
            self.create_calls += 1
            return {"id": "chat-fixed-1", "title": title or "New Chat", "message_count": 0}

        def list_chats(self):
            return {"chats": [{"id": "chat-fixed-1", "title": "First?", "message_count": 2}], "total": 1}

        def stream_rag_generate(self, query, *, cancel_event, on_event, cancel_handle=None, chat_id=None, client_request_id=None):
            self.stream_calls.append((chat_id, client_request_id))
            if self.fail_first_stream:
                self.fail_first_stream = False
                raise ApiClientError("Request timed out.", is_timeout=True)
            on_event("meta", {"chat_id": chat_id, "user_message_id": "u1", "assistant_message_id": "a1", "citations": []})
            on_event("token", {"delta": "Answer."})
            on_event("done", {"status": "complete", "verification_status": "unverified", "assistant_message_id": "a1"})

    api = _FakeHistoryApi()
    bridge = AppBridge(api_client=api)  # type: ignore[arg-type]
    bridge._apply_state_update(BackendState.RUNNING, "Connected", 9020)
    QCoreApplication.processEvents()

    # First attempt creates chat once, then stream times out.
    bridge.askQuestion("First?")
    _pump_until(lambda: not bridge.chatStreaming and not bridge._chat_in_flight)
    assert api.create_calls == 1
    assert bridge.activeChatId == "chat-fixed-1"
    assert bridge.chatError != ""

    # Retry of same logical question targets SAME chat_id & SAME client_request_id (fixes M-1!).
    bridge.askQuestion("First?")
    _pump_until(lambda: not bridge.chatStreaming and bridge.chatAnswer == "Answer.")
    assert api.create_calls == 1
    assert len(api.stream_calls) == 2
    assert api.stream_calls[0] == api.stream_calls[1]
    assert api.stream_calls[0][0] == "chat-fixed-1"
    assert api.stream_calls[0][1] is not None
    assert bridge.activeUserMessageId == "u1"
    assert bridge.activeAssistantMessageId == "a1"
    bridge.shutdown()


def test_bridge_open_chat_during_stream_and_delete_active_chat() -> None:
    _ensure_qt_app()

    class _FakeSwitchApi:
        def __init__(self) -> None:
            self.gate = threading.Event()
            self.deleted_ids: list[str] = []

        def get_status(self):
            return {"status": "ok", "ready": True, "database_ready": True}

        def get_index_status(self):
            return {"available": False, "in_sync": None}

        def clear_credentials(self):
            return None

        def create_chat(self, title=None):
            return {"id": "c-active", "title": title or "Active", "message_count": 0}

        def list_chats(self):
            return {"chats": [{"id": "c-other", "title": "Other", "message_count": 2}], "total": 1}

        def get_chat_messages(self, chat_id):
            return {
                "chat": {"id": chat_id, "title": "Other", "message_count": 2},
                "messages": [
                    {"id": "m1", "chat_id": chat_id, "role": "user", "content": "Old Q", "citations": [], "warnings": {}},
                    {
                        "id": "m2",
                        "chat_id": chat_id,
                        "role": "assistant",
                        "content": "Old A",
                        "verification_status": "supported",
                        "citations": [{"index": 1, "document_id": "d1", "chunk_id": "ck1", "filename": "a.pdf", "page_number": 1, "snippet": "S"}],
                        "warnings": {"retrieval": "", "verification": []},
                    },
                ],
            }

        def delete_chat(self, chat_id):
            self.deleted_ids.append(chat_id)
            return {"id": chat_id, "status": "deleted"}

        def stream_rag_generate(self, query, *, cancel_event, on_event, cancel_handle=None, chat_id=None, client_request_id=None):
            on_event("meta", {"chat_id": chat_id, "user_message_id": "u1", "assistant_message_id": "a1", "citations": []})
            on_event("token", {"delta": "Streaming..."})
            self.gate.wait(timeout=2.0)

    api = _FakeSwitchApi()
    bridge = AppBridge(api_client=api)  # type: ignore[arg-type]
    bridge._apply_state_update(BackendState.RUNNING, "Connected", 9021)
    QCoreApplication.processEvents()

    bridge.askQuestion("Start")
    _pump_until(lambda: bridge.chatAnswer == "Streaming...")
    api.gate.set()
    bridge.openChat("c-other")
    _pump_until(lambda: bridge.activeChatId == "c-other" and len(bridge.chatMessages) == 2)
    assert bridge.chatAnswer == "Old A"
    assert bridge.chatVerificationStatus == "supported"
    assert bridge.chatCitations[0]["filename"] == "a.pdf"

    bridge.deleteChat("c-other")
    _pump_until(lambda: bridge.activeChatId == "" and api.deleted_ids == ["c-other"])
    assert bridge.chatAnswer == ""
    assert bridge.chatMessages == []
    bridge.shutdown()
