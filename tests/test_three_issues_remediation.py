"""Focused regression tests for Base V1.0 final three-issues remediation:
1. RAG grounding prompt rules, citation-to-context integrity, and non-PII diagnostics.
2. Real-time event-driven conversation history & active-thread refresh synchronization.
3. Shared light-theme ConfirmDialog across Delete Conversation and Delete Document.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from backend.bm25_index import BM25Index
from backend.db import Database
from backend.rag import (
    MAX_CONTEXT_CHARS,
    MISSING_INFO_DISCLAIMER,
    RAGService,
    _GROUNDED_SYSTEM_PROMPT,
    build_context,
    build_messages,
)
from backend.retrieval import RetrievalService
from backend.vector_store import VectorStore


# ---------------------------------------------------------------------------
# Priority 1 — RAG grounding prompt, context alignment & diagnostics
# ---------------------------------------------------------------------------


def _make_isolated_rag(tmp_path: Path) -> RAGService:
    db = Database(db_path=tmp_path / "test.db", embedding_model="fake-emb", embedding_dim=4)
    db.init_schema()
    doc_id = "synth_doc_001"
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO documents (
                id, original_filename, relative_path, file_type, file_size_bytes,
                content_hash, status, chunk_count, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, 'active', 2, '2026-12-22T00:00:00Z', '2026-12-22T00:00:00Z')
            """,
            (doc_id, "helios.txt", "source_library/synth_doc_001.txt", "txt", 256, "a" * 64),
        )
        conn.commit()
    chunks = [
        {
            "document_id": doc_id,
            "chunk_id": "1",
            "filename": "helios.txt",
            "page_number": 1,
            "section_title": "Launch",
            "text": "Project Helios launches on October 14, 2027 from Station Meridian. Thermal shield rating is 1,450 C.",
        },
        {
            "document_id": doc_id,
            "chunk_id": "2",
            "filename": "helios.txt",
            "page_number": 2,
            "section_title": "Crew",
            "text": "Dr. Elena Vance leads telemetry. Backup batteries provide 72 hours of reserve energy.",
        },
    ]
    bm25 = BM25Index(index_file=tmp_path / "bm25.json", tmp_dir=tmp_path / "tmp")
    bm25.upsert_document(doc_id, chunks)
    vs = MagicMock(spec=VectorStore)
    vs.search.return_value = [
        {**chunks[0], "score": 0.91, "distance": 0.09},
        {**chunks[1], "score": 0.83, "distance": 0.17},
    ]
    retrieval = RetrievalService(db=db, vector_store=vs, bm25_index=bm25, expected_dim=4)
    return RAGService(retrieval_service=retrieval)


def test_grounded_system_prompt_preserves_rules_and_disclaimer() -> None:
    assert "1. DOCUMENT-SUPPORTED:" in _GROUNDED_SYSTEM_PROMPT
    assert "2. MISSING INFORMATION:" in _GROUNDED_SYSTEM_PROMPT
    assert "3. PARTIAL EVIDENCE:" in _GROUNDED_SYSTEM_PROMPT
    assert "4. CONFLICTING EVIDENCE:" in _GROUNDED_SYSTEM_PROMPT
    assert MISSING_INFO_DISCLAIMER in _GROUNDED_SYSTEM_PROMPT
    assert "paraphrased" in _GROUNDED_SYSTEM_PROMPT.lower()
    assert "earlier conversation refusals" in _GROUNDED_SYSTEM_PROMPT.lower()


@pytest.mark.parametrize(
    "query",
    [
        "When does Project Helios launch and from where?",
        "What is the heat tolerance of the thermal protection layer?",
        "Who leads telemetry and how long do backup batteries last?",
        "What is the annual maintenance budget for Project Helios?",
    ],
)
def test_prepare_includes_every_cited_chunk_text_in_prompt(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, query: str
) -> None:
    rag = _make_isolated_rag(tmp_path)
    with caplog.at_level(logging.DEBUG, logger="knowgrid_backend"):
        messages, meta, retrieved_chunks = rag._prepare(
            query=query,
            embed_fn=lambda texts: [[0.5, 0.5, 0.5, 0.5] for _ in texts],
            rerank_fn=None,
            history=[
                {"role": "user", "content": "Prior question"},
                {"role": "assistant", "content": MISSING_INFO_DISCLAIMER},
            ],
        )
    user_prompt = messages[-1]["content"]
    assert len(meta["citations"]) == len(retrieved_chunks) == 2
    assert meta["answer_source_hint"] == "document"
    assert meta["verification_status"] == "unverified"
    for chunk in retrieved_chunks:
        assert chunk["text"] in user_prompt
    assert "independently of earlier assistant messages" in user_prompt.lower()
    # Non-PII diagnostic log emitted without leaking raw query or document text.
    diag_records = [r.getMessage() for r in caplog.records if "rag_prepare" in r.getMessage()]
    assert diag_records, "Expected rag_prepare diagnostic log entry"
    assert query not in diag_records[0]
    assert "October 14, 2027" not in diag_records[0]


def test_build_context_truncates_oversized_single_chunk_and_matches_citation() -> None:
    huge_text = "alpha " * 3000
    context_text, citations = build_context(
        [{"document_id": "d1", "chunk_id": "1", "filename": "big.txt", "text": huge_text}],
        max_context_chars=MAX_CONTEXT_CHARS,
    )
    assert len(citations) == 1
    assert len(context_text) <= MAX_CONTEXT_CHARS
    assert citations[0]["snippet"] in context_text


def test_build_messages_empty_context_uses_exact_disclaimer_prompt() -> None:
    messages = build_messages("What is X?", "")
    assert MISSING_INFO_DISCLAIMER in messages[-1]["content"]


# ---------------------------------------------------------------------------
# Priority 2 — Real-time conversation history refresh synchronization
# ---------------------------------------------------------------------------


def _ensure_qapp():
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtGui import QGuiApplication

    app = QCoreApplication.instance()
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QGuiApplication([])
    return app


def _pump(ms: int = 80) -> None:
    from PySide6.QtCore import QCoreApplication

    app = _ensure_qapp()
    deadline = time.monotonic() + ms / 1000.0
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)


class _FakeHistoryClient:
    def __init__(self, list_gate: threading.Event | None = None) -> None:
        self.list_calls = 0
        self.msg_calls: list[str] = []
        self.list_gate = list_gate
        self._lock = threading.Lock()
        self.chats_payload: list[dict[str, Any]] = []
        self.messages_payload: list[dict[str, Any]] = []

    def get_status(self) -> dict[str, Any]:
        return {"status": "ok", "ready": True, "database_ready": True}

    def get_index_status(self) -> dict[str, Any]:
        return {"available": False, "in_sync": None}

    def create_chat(self, title: str | None = None) -> dict[str, Any]:
        return {"id": "chat-1", "title": title or "New Chat", "created_at": "2026-12-22T00:00:00Z", "updated_at": "2026-12-22T00:00:00Z", "message_count": 0}

    def list_chats(self) -> dict[str, Any]:
        with self._lock:
            self.list_calls += 1
            call_num = self.list_calls
        if self.list_gate is not None and call_num == 1:
            self.list_gate.wait(timeout=2.0)
        return {"chats": list(self.chats_payload)}

    def get_chat_messages(self, chat_id: str) -> dict[str, Any]:
        with self._lock:
            self.msg_calls.append(chat_id)
        return {"messages": list(self.messages_payload)}

    def stream_rag_generate(
        self,
        query: str,
        *,
        cancel_event: Any = None,
        cancel_handle: Any = None,
        chat_id: str | None = None,
        client_request_id: str | None = None,
        on_event: Any = None,
    ) -> None:
        if on_event is not None:
            on_event("meta", {"chat_id": chat_id or "chat-1", "citations": []})
            on_event("token", {"delta": "Hello"})
            on_event("done", {"status": "complete", "verification_status": "unverified"})


def test_bridge_refreshes_history_on_chat_create_and_all_terminal_outcomes() -> None:
    from desktop.backend_process import BackendState
    from desktop.bridge import AppBridge

    _ensure_qapp()
    fake = _FakeHistoryClient()
    fake.chats_payload = [{"id": "chat-1", "title": "First", "message_count": 1, "updated_at": "2026-12-22T00:00:00Z"}]
    fake.messages_payload = [
        {"id": "m1", "chat_id": "chat-1", "role": "user", "content": "Hi"},
        {"id": "m2", "chat_id": "chat-1", "role": "assistant", "content": "Hello", "verification_status": "unverified"},
    ]
    bridge = AppBridge(api_client=fake)
    bridge._apply_state_update(BackendState.RUNNING, "Ready", 8765)

    # New chat created inside askQuestion() triggers refresh immediately + on done(complete).
    bridge.askQuestion("Hi")
    _pump(180)
    assert bridge.activeChatId == "chat-1"
    assert fake.list_calls >= 2
    assert "chat-1" in fake.msg_calls
    assert len(bridge.chatMessages) == 2

    # Terminal outcome: stopped -> still refreshes history & active messages.
    before_list = fake.list_calls
    before_msg = len(fake.msg_calls)
    bridge._chat_request_id = 42
    bridge._apply_chat_event(42, "done", {"status": "stopped"})
    _pump(120)
    assert fake.list_calls > before_list
    assert len(fake.msg_calls) > before_msg

    # Terminal outcome: error -> still refreshes history & active messages.
    before_list = fake.list_calls
    before_msg = len(fake.msg_calls)
    bridge._apply_chat_event(42, "done", {"status": "error", "message": "Boom"})
    _pump(120)
    assert fake.list_calls > before_list
    assert len(fake.msg_calls) > before_msg


def test_bridge_queues_one_followup_refresh_for_overlapping_calls() -> None:
    from desktop.backend_process import BackendState
    from desktop.bridge import AppBridge

    _ensure_qapp()
    gate = threading.Event()
    fake = _FakeHistoryClient(list_gate=gate)
    fake.chats_payload = [{"id": "c1", "title": "One", "message_count": 0, "updated_at": "2026-12-22T00:00:00Z"}]
    bridge = AppBridge(api_client=fake)
    bridge._apply_state_update(BackendState.RUNNING, "Ready", 8765)

    bridge.refreshChats()
    _pump(40)
    # Trigger two overlapping refreshes while the first is blocked.
    bridge.refreshChats()
    bridge.refreshChats()
    gate.set()
    _pump(200)
    assert fake.list_calls == 2


def test_bridge_ignores_stale_chats_list_and_stale_active_messages() -> None:
    from desktop.backend_process import BackendState
    from desktop.bridge import AppBridge

    _ensure_qapp()
    fake = _FakeHistoryClient()
    bridge = AppBridge(api_client=fake)
    bridge._apply_state_update(BackendState.RUNNING, "Ready", 8765)

    # Seed current state.
    bridge._chats = [{"id": "new", "title": "New"}]
    bridge._chats_request_id = 5
    bridge._apply_chats_list(4, {"ok": True, "chats": [{"id": "old", "title": "Old"}]})
    assert bridge.chats == [{"id": "new", "title": "New"}]

    # Stale active message sync (wrong req_id or wrong chat_id) must be dropped.
    bridge._set_active_chat_id("chat-B")
    bridge._chat_messages = [{"id": "mB", "content": "current"}]
    bridge._active_messages_request_id = 10
    bridge._apply_active_chat_messages(9, "chat-B", {"ok": True, "messages": [{"id": "old"}]})
    bridge._apply_active_chat_messages(10, "chat-A", {"ok": True, "messages": [{"id": "wrong-chat"}]})
    assert bridge.chatMessages == [{"id": "mB", "content": "current"}]


# ---------------------------------------------------------------------------
# Priority 3 — Consistent ConfirmDialog styling under Qt Basic style
# ---------------------------------------------------------------------------


def test_delete_dialogs_use_shared_confirm_dialog_under_basic_style() -> None:
    os.environ["QT_QUICK_CONTROLS_STYLE"] = "Basic"
    from PySide6.QtCore import QObject, QUrl
    from PySide6.QtQml import QQmlApplicationEngine

    from desktop.bridge import AppBridge

    app = _ensure_qapp()
    engine = QQmlApplicationEngine()
    bridge = AppBridge()
    engine.rootContext().setContextProperty("appBridge", bridge)
    qml_path = Path("D:/Knowgrid/desktop/qml/Main.qml")
    engine.load(QUrl.fromLocalFile(str(qml_path)))
    _pump(60)
    assert engine.rootObjects(), "Main.qml failed to load"
    root = engine.rootObjects()[0]

    delete_chat = root.findChild(QObject, "deleteChatDialog")
    delete_doc = root.findChild(QObject, "deleteConfirmDialog")
    assert delete_chat is not None
    assert delete_doc is not None

    for dlg, expected_title in [
        (delete_chat, "Delete Conversation"),
        (delete_doc, "Delete Document"),
    ]:
        assert dlg.property("title") == expected_title
        assert int(dlg.property("width")) == 380
        assert dlg.property("confirmText") == "Delete"
        assert dlg.property("cancelText") == "Cancel"
        assert dlg.property("destructive") is True
        bg = dlg.findChild(QObject, "confirmDialogBackground")
        assert bg is not None
        assert bg.property("color").name().lower() == "#ffffff"
        header = dlg.findChild(QObject, "confirmDialogHeader")
        assert header is not None
        assert header.property("color").name().lower() == "#111827"
        content = dlg.findChild(QObject, "confirmDialogContent")
        assert content is not None
        assert content.property("color").name().lower() == "#1f2937"
        cancel_btn = dlg.findChild(QObject, "confirmCancelButton")
        accept_btn = dlg.findChild(QObject, "confirmAcceptButton")
        assert cancel_btn is not None and cancel_btn.property("text") == "Cancel"
        assert accept_btn is not None and accept_btn.property("text") == "Delete"

    qml_src = Path("D:/Knowgrid/desktop/qml/ConfirmDialog.qml").read_text(encoding="utf-8")
    assert "Popup.CloseOnEscape" in qml_src
    assert "#D1D5DB" in qml_src
    assert "#DC2626" in qml_src

    del engine
    _ = app
