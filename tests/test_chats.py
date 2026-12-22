"""Isolated unit tests for Step 14D-B ChatService (temp SQLite DBs only)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from backend.chats import (
    DEFAULT_CHAT_TITLE,
    MAX_CHAT_TITLE_LENGTH,
    ChatService,
    ChatServiceError,
    derive_chat_title,
)
from backend.db import Database


def _make_service(tmp_path: Path) -> tuple[Database, ChatService]:
    db = Database(tmp_path / "test_chats.db")
    db.init_schema()
    return db, ChatService(db)


def test_create_list_and_empty_chat_retrieval(tmp_path: Path) -> None:
    _, svc = _make_service(tmp_path)

    c1 = svc.create_chat("  First   Chat  ")
    c2 = svc.create_chat()  # defaults to "New Chat"

    assert c1["title"] == "First Chat"
    assert c1["message_count"] == 0
    assert c2["title"] == DEFAULT_CHAT_TITLE
    assert c2["id"] != c1["id"]

    listed = svc.list_chats()
    assert listed["total"] == 2
    assert [c["id"] for c in listed["chats"]] == [c2["id"], c1["id"]]
    assert all(c["message_count"] == 0 for c in listed["chats"])

    loaded = svc.get_messages(c1["id"])
    assert loaded is not None
    assert loaded["chat"]["id"] == c1["id"]
    assert loaded["messages"] == []


def test_derive_chat_title_truncation() -> None:
    assert derive_chat_title("   \n\t  ") == DEFAULT_CHAT_TITLE
    assert derive_chat_title("Short\nquestion") == "Short question"
    long_q = "How does Knowgrid combine dense vector search with BM25 keyword retrieval and reranking?"
    title = derive_chat_title(long_q, max_length=40)
    assert len(title) <= 40
    assert title.endswith("…")


def test_message_persistence_ordering_citations_and_warnings(tmp_path: Path) -> None:
    _, svc = _make_service(tmp_path)
    chat = svc.create_chat("Ordering")
    same_ts = "2026-12-22T10:00:00+00:00"

    u = svc.add_message(
        chat["id"],
        "user",
        "What is RRF?",
        client_request_id="req-1",
        created_at=same_ts,
    )
    a = svc.add_message(
        chat["id"],
        "assistant",
        "Reciprocal Rank Fusion [1].",
        answer_source="document",
        verification_status="supported",
        citations=[
            {
                "index": 1,
                "document_id": "doc-1",
                "chunk_id": "chk-1",
                "filename": "notes.pdf",
                "page_number": 3,
                "section_title": "Retrieval",
                "snippet": "RRF combines ranked lists.",
            }
        ],
        warnings={"retrieval": "BM25 unavailable.", "verification": ["Minor gap."]},
        created_at=same_ts,
    )

    loaded = svc.get_messages(chat["id"])
    assert loaded is not None
    assert loaded["chat"]["message_count"] == 2
    msgs = loaded["messages"]
    # Identical created_at still preserves deterministic insertion order (rowid ASC).
    assert [m["id"] for m in msgs] == [u["id"], a["id"]]
    assert msgs[0]["client_request_id"] == "req-1"
    assert msgs[1]["answer_source"] == "document"
    assert msgs[1]["verification_status"] == "supported"
    assert msgs[1]["citations"][0]["filename"] == "notes.pdf"
    assert msgs[1]["warnings"] == {
        "retrieval": "BM25 unavailable.",
        "verification": ["Minor gap."],
    }


def test_all_v3_and_legacy_verification_statuses_and_invalid_rejected(tmp_path: Path) -> None:
    _, svc = _make_service(tmp_path)
    chat = svc.create_chat("Statuses")

    statuses = [
        "supported",
        "partially_supported",
        "unsupported",
        "conflicting",
        "unverified",
        "incomplete",
        "verified",
        "partial",
        None,
    ]
    for idx, st in enumerate(statuses):
        saved = svc.add_message(
            chat["id"],
            "assistant",
            f"msg-{idx}",
            verification_status=st,
        )
        assert saved["verification_status"] == st

    with pytest.raises(ChatServiceError) as exc_info:
        svc.add_message(chat["id"], "assistant", "bad", verification_status="not_valid")
    assert exc_info.value.status_code == 422

    with pytest.raises(ChatServiceError):
        svc.add_message(chat["id"], "invalid_role", "bad")


def test_partial_unique_index_duplicate_and_nullable_request_ids(tmp_path: Path) -> None:
    _, svc = _make_service(tmp_path)
    c1 = svc.create_chat("C1")
    c2 = svc.create_chat("C2")

    # Multiple NULL user request IDs allowed.
    svc.add_message(c1["id"], "user", "q1", client_request_id=None)
    svc.add_message(c1["id"], "user", "q2", client_request_id=None)

    # Non-null user request ID accepted once per chat; allowed on assistant & other chat.
    svc.add_message(c1["id"], "user", "q3", client_request_id="req-abc")
    svc.add_message(c1["id"], "assistant", "a1", client_request_id="req-abc")
    svc.add_message(c1["id"], "assistant", "a2", client_request_id="req-abc")
    svc.add_message(c2["id"], "user", "q4", client_request_id="req-abc")

    # Duplicate non-null user client_request_id in SAME chat rejected with 409.
    with pytest.raises(ChatServiceError) as exc_info:
        svc.add_message(c1["id"], "user", "dup", client_request_id="req-abc")
    assert exc_info.value.status_code == 409


def test_rename_delete_cascade_and_nonexistent_chat_handling(tmp_path: Path) -> None:
    db, svc = _make_service(tmp_path)
    now = "2026-12-22T00:00:00+00:00"
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO documents (id, original_filename, relative_path, file_type, file_size_bytes, status, created_at, updated_at) "
            "VALUES ('d1', 'keep.pdf', 'data/source_library/d1.pdf', 'pdf', 100, 'active', ?, ?)",
            (now, now),
        )

    chat = svc.create_chat("Old Title")
    msg = svc.add_message(chat["id"], "assistant", "", verification_status="incomplete")

    renamed = svc.rename_chat(chat["id"], "New Title")
    assert renamed is not None
    assert renamed["title"] == "New Title"
    assert renamed["message_count"] == 1

    # Invalid title validation.
    with pytest.raises(ChatServiceError) as exc_empty:
        svc.rename_chat(chat["id"], "   ")
    assert exc_empty.value.status_code == 422

    with pytest.raises(ChatServiceError) as exc_long:
        svc.rename_chat(chat["id"], "x" * (MAX_CHAT_TITLE_LENGTH + 1))
    assert exc_long.value.status_code == 422

    # Nonexistent chat operations.
    assert svc.get_chat("missing") is None
    assert svc.get_messages("missing") is None
    assert svc.rename_chat("missing", "Valid") is None
    assert svc.delete_chat("missing") is False
    with pytest.raises(ChatServiceError) as exc_missing:
        svc.add_message("missing", "user", "hi")
    assert exc_missing.value.status_code == 404

    # Delete cascades messages only; documents untouched.
    assert svc.delete_chat(chat["id"]) is True
    assert svc.get_chat(chat["id"]) is None
    assert db.execute_query("SELECT id FROM messages") == []
    assert db.execute_query("SELECT id FROM documents") == [{"id": "d1"}]

    # Deleted chat must NEVER be resurrected by late update or add_message.
    assert svc.update_message(msg["id"], content="late partial", verification_status="incomplete") is False
    with pytest.raises(ChatServiceError) as exc_dead:
        svc.add_message(chat["id"], "assistant", "ghost")
    assert exc_dead.value.status_code == 404
    assert db.execute_query("SELECT id FROM chats") == []


def test_malformed_json_in_db_and_transaction_rollback(tmp_path: Path) -> None:
    db, svc = _make_service(tmp_path)
    chat = svc.create_chat("JSON safety")
    msg = svc.add_message(chat["id"], "assistant", "answer")

    with db.connect() as conn:
        conn.execute(
            "UPDATE messages SET citations_json = '{bad json', warnings_json = 'not-an-object' WHERE id = ?",
            (msg["id"],),
        )

    loaded = svc.get_messages(chat["id"])
    assert loaded is not None
    assert loaded["messages"][0]["citations"] == []
    assert loaded["messages"][0]["warnings"] == {"retrieval": "", "verification": []}

    # Failed transaction rolls back cleanly.
    with pytest.raises(sqlite3.IntegrityError):
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO chats (id, title, created_at, updated_at) VALUES ('rb-chat', 'RB', 't', 't')"
            )
            conn.execute(
                "INSERT INTO messages (id, chat_id, role, content, verification_status, created_at) "
                "VALUES ('rb-msg', 'rb-chat', 'assistant', 'bad', 'bogus', 't')"
            )
    assert svc.get_chat("rb-chat") is None


def test_followup_history_excludes_incomplete_orphans_and_caps_budget(tmp_path: Path) -> None:
    _, svc = _make_service(tmp_path)
    chat = svc.create_chat("History")

    # 5 completed turns + 1 incomplete turn + 1 orphan user prompt.
    for i in range(5):
        svc.add_message(chat["id"], "user", f"Q{i}")
        svc.add_message(chat["id"], "assistant", f"A{i}" * 10, verification_status="supported")

    svc.add_message(chat["id"], "user", "Q-incomplete")
    svc.add_message(chat["id"], "assistant", "partial", verification_status="incomplete")
    svc.add_message(chat["id"], "user", "Q-orphan")

    history = svc.get_followup_history(chat["id"], max_turns=4, max_chars=2000)
    assert [m["content"] for m in history if m["role"] == "user"] == ["Q1", "Q2", "Q3", "Q4"]
    assert all("incomplete" not in m["content"] and "partial" not in m["content"] for m in history)

    # Tight char budget drops older turns chronologically.
    two_turns = svc.get_followup_history(chat["id"], max_turns=4, max_chars=50)
    assert [m["content"] for m in two_turns if m["role"] == "user"] == ["Q3", "Q4"]
    assert sum(len(m["content"]) for m in two_turns) <= 50

    one_turn = svc.get_followup_history(chat["id"], max_turns=4, max_chars=30)
    assert len(one_turn) == 2
    assert one_turn[0]["content"] == "Q4"
    assert sum(len(m["content"]) for m in one_turn) <= 30


def test_list_chats_pagination_validation(tmp_path: Path) -> None:
    _, svc = _make_service(tmp_path)
    with pytest.raises(ChatServiceError):
        svc.list_chats(limit=0)
    with pytest.raises(ChatServiceError):
        svc.list_chats(limit=501)
    with pytest.raises(ChatServiceError):
        svc.list_chats(offset=-1)
