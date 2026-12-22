"""Focused Stage A tests for SQLite schema v3 migration (disposable temp DBs only)."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pytest

from backend.db import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    MAX_FILE_SIZE_BYTES,
    SCHEMA_VERSION,
    Database,
    _INITIAL_SCHEMA_SQL,
)

NOW = "2026-12-21T00:00:00+00:00"


def _create_v2_db(db_path: Path, *, with_orphan_fk: bool = False) -> None:
    """Build a realistic Knowgrid schema v2 database without any v3 columns/indexes."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(
            f"""
            CREATE TABLE schema_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                file_type TEXT NOT NULL CHECK (file_type IN ('pdf', 'txt', 'docx')),
                file_size_bytes INTEGER NOT NULL CHECK (file_size_bytes >= 0 AND file_size_bytes <= {MAX_FILE_SIZE_BYTES}),
                content_hash TEXT,
                status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'active', 'failed', 'deleted')),
                chunk_count INTEGER NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
                extraction_method TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                deleted_at TEXT,
                replaces_doc_id TEXT
            );
            CREATE INDEX idx_documents_status ON documents (status);
            CREATE INDEX idx_documents_created_at ON documents (created_at);
            CREATE TABLE chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE messages (
                id TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL REFERENCES chats (id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL,
                answer_source TEXT CHECK (answer_source IN ('document', 'pretrained', 'partial', 'conflicting') OR answer_source IS NULL),
                verification_status TEXT CHECK (verification_status IN ('verified', 'partial', 'unverified', 'incomplete') OR verification_status IS NULL),
                citations_json TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX idx_messages_chat_id_created ON messages (chat_id, created_at);
            CREATE TABLE memory (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0 CHECK (confidence >= 0.0 AND confidence <= 1.0),
                source TEXT NOT NULL CHECK (source IN ('learned', 'user')),
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.executemany(
            "INSERT INTO schema_metadata (key, value, updated_at) VALUES (?, ?, ?)",
            [
                ("schema_version", "2", NOW),
                ("embedding_model", DEFAULT_EMBEDDING_MODEL, NOW),
                ("embedding_dim", str(DEFAULT_EMBEDDING_DIM), NOW),
            ],
        )
        conn.execute(
            "INSERT INTO documents (id, original_filename, relative_path, file_type, file_size_bytes, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("doc-1", "guide.pdf", "data/source_library/doc-1.pdf", "pdf", 1234, "active", NOW, NOW),
        )
        conn.execute(
            "INSERT INTO chats (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            ("chat-1", "Legacy Chat", NOW, NOW),
        )
        conn.executemany(
            """
            INSERT INTO messages (id, chat_id, role, content, answer_source, verification_status, citations_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("m1", "chat-1", "user", "First question", None, None, None, "2026-12-21T00:00:01+00:00"),
                ("m2", "chat-1", "assistant", "Legacy verified", "document", "verified", "[]", "2026-12-21T00:00:02+00:00"),
                ("m3", "chat-1", "assistant", "Legacy partial", "partial", "partial", "[]", "2026-12-21T00:00:03+00:00"),
                ("m4", "chat-1", "assistant", "Legacy unverified", "document", "unverified", "[]", "2026-12-21T00:00:04+00:00"),
                ("m5", "chat-1", "assistant", "Legacy incomplete", "document", "incomplete", "[]", "2026-12-21T00:00:05+00:00"),
            ],
        )
        if with_orphan_fk:
            # FKs are OFF on raw sqlite3 connection by default; simulates pre-existing corruption.
            conn.execute(
                "INSERT INTO messages (id, chat_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                ("m-orphan", "missing-chat", "user", "orphan", "2026-12-21T00:00:06+00:00"),
            )
        conn.commit()
    finally:
        conn.close()


def _create_v1_db(db_path: Path) -> None:
    """Build a schema v1 DB lacking `replaces_doc_id` and v3 columns."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            f"""
            CREATE TABLE schema_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                file_type TEXT NOT NULL CHECK (file_type IN ('pdf', 'txt', 'docx')),
                file_size_bytes INTEGER NOT NULL CHECK (file_size_bytes >= 0 AND file_size_bytes <= {MAX_FILE_SIZE_BYTES}),
                content_hash TEXT,
                status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'active', 'failed', 'deleted')),
                chunk_count INTEGER NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
                extraction_method TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                deleted_at TEXT
            );
            CREATE TABLE chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE messages (
                id TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL REFERENCES chats (id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL,
                answer_source TEXT CHECK (answer_source IN ('document', 'pretrained', 'partial', 'conflicting') OR answer_source IS NULL),
                verification_status TEXT CHECK (verification_status IN ('verified', 'partial', 'unverified', 'incomplete') OR verification_status IS NULL),
                citations_json TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE memory (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0 CHECK (confidence >= 0.0 AND confidence <= 1.0),
                source TEXT NOT NULL CHECK (source IN ('learned', 'user')),
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT INTO schema_metadata (key, value, updated_at) VALUES ('schema_version', '1', ?)",
            (NOW,),
        )
        conn.execute(
            "INSERT INTO chats (id, title, created_at, updated_at) VALUES ('c1', 'V1 Chat', ?, ?)",
            (NOW, NOW),
        )
        conn.execute(
            "INSERT INTO messages (id, chat_id, role, content, verification_status, created_at) "
            "VALUES ('m1', 'c1', 'assistant', 'old', 'verified', ?)",
            (NOW,),
        )
        conn.commit()
    finally:
        conn.close()


def test_initial_schema_sql_defers_partial_unique_index_h1() -> None:
    """Audit H-1: `_INITIAL_SCHEMA_SQL` must not create `idx_messages_user_req_id`."""
    assert "idx_messages_user_req_id" not in _INITIAL_SCHEMA_SQL


def test_fresh_db_initializes_directly_to_v3(tmp_path: Path) -> None:
    db = Database(tmp_path / "fresh.db")
    db.init_schema()

    assert db.get_metadata()["schema_version"] == str(SCHEMA_VERSION) == "3"
    with db.connect() as conn:
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(messages)").fetchall()}
        assert {"warnings_json", "client_request_id"}.issubset(cols)
        indexes = {
            str(r["name"])
            for r in conn.execute("PRAGMA index_list(messages)").fetchall()
        }
        assert "idx_messages_chat_id_created" in indexes
        assert "idx_messages_user_req_id" in indexes
        assert conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1
        tables = {
            str(r["name"])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert tables == {"schema_metadata", "documents", "chats", "messages", "memory"}
    # No backup needed for a fresh DB.
    assert not (tmp_path / "backups").exists()


def test_v2_to_v3_migration_preserves_data_statuses_indexes_and_backup(tmp_path: Path) -> None:
    db_file = tmp_path / "knowgrid.db"
    _create_v2_db(db_file)

    db = Database(db_file)
    db.init_schema()

    assert db.get_metadata()["schema_version"] == "3"

    # Backup exists and contains original v2 schema/data.
    backups = list((tmp_path / "backups").glob("knowgrid_pre_v3_*.db"))
    assert len(backups) == 1
    bconn = sqlite3.connect(str(backups[0]))
    try:
        assert bconn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        b_ver = bconn.execute(
            "SELECT value FROM schema_metadata WHERE key = 'schema_version'"
        ).fetchone()[0]
        assert b_ver == "2"
        b_cols = {str(r[1]) for r in bconn.execute("PRAGMA table_info(messages)").fetchall()}
        assert "client_request_id" not in b_cols
        assert bconn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 5
    finally:
        bconn.close()

    # Migrated rows preserve IDs, content, ordering, and legacy statuses.
    msgs = db.execute_query(
        "SELECT id, verification_status, warnings_json, client_request_id "
        "FROM messages ORDER BY created_at ASC, rowid ASC"
    )
    assert [m["id"] for m in msgs] == ["m1", "m2", "m3", "m4", "m5"]
    assert [m["verification_status"] for m in msgs] == [
        None, "verified", "partial", "unverified", "incomplete"
    ]
    assert all(m["warnings_json"] is None and m["client_request_id"] is None for m in msgs)

    # All 8 statuses + NULL accepted; invalid status rejected.
    all_statuses = [
        "supported", "partially_supported", "unsupported", "conflicting",
        "unverified", "incomplete", "verified", "partial", None,
    ]
    with db.connect() as conn:
        for i, st in enumerate(all_statuses):
            conn.execute(
                "INSERT INTO messages (id, chat_id, role, content, verification_status, warnings_json, created_at) "
                "VALUES (?, 'chat-1', 'assistant', 'ok', ?, ?, ?)",
                (f"st-{i}", st, '{"retrieval":"","verification":[]}', NOW),
            )
    with pytest.raises(sqlite3.IntegrityError):
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO messages (id, chat_id, role, content, verification_status, created_at) "
                "VALUES ('st-bad', 'chat-1', 'assistant', 'bad', 'invalid_status', ?)",
                (NOW,),
            )

    # Re-running init_schema() is idempotent and does not create another backup.
    db.init_schema()
    assert len(list((tmp_path / "backups").glob("knowgrid_pre_v3_*.db"))) == 1


def test_v1_to_v2_to_v3_migration_ordering(tmp_path: Path) -> None:
    db_file = tmp_path / "v1.db"
    _create_v1_db(db_file)
    db = Database(db_file)
    db.init_schema()

    assert db.get_metadata()["schema_version"] == "3"
    with db.connect() as conn:
        doc_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
        msg_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(messages)").fetchall()}
        assert "replaces_doc_id" in doc_cols
        assert {"warnings_json", "client_request_id"}.issubset(msg_cols)
    assert db.execute_query("SELECT id, verification_status FROM messages") == [
        {"id": "m1", "verification_status": "verified"}
    ]


def test_partial_unique_index_semantics_and_fk_enforcement(tmp_path: Path) -> None:
    db = Database(tmp_path / "idx.db")
    db.init_schema()

    with db.connect() as conn:
        conn.execute("INSERT INTO chats (id, title, created_at, updated_at) VALUES ('c1', 'C1', ?, ?)", (NOW, NOW))
        conn.execute("INSERT INTO chats (id, title, created_at, updated_at) VALUES ('c2', 'C2', ?, ?)", (NOW, NOW))
        # NULL client_request_id allowed multiple times on user rows.
        conn.execute("INSERT INTO messages (id, chat_id, role, content, client_request_id, created_at) VALUES ('u1', 'c1', 'user', 'q1', NULL, ?)", (NOW,))
        conn.execute("INSERT INTO messages (id, chat_id, role, content, client_request_id, created_at) VALUES ('u2', 'c1', 'user', 'q2', NULL, ?)", (NOW,))
        # Non-null ID on user row works, and same ID allowed on assistant row or another chat.
        conn.execute("INSERT INTO messages (id, chat_id, role, content, client_request_id, created_at) VALUES ('u3', 'c1', 'user', 'q3', 'req-1', ?)", (NOW,))
        conn.execute("INSERT INTO messages (id, chat_id, role, content, client_request_id, created_at) VALUES ('a1', 'c1', 'assistant', 'r1', 'req-1', ?)", (NOW,))
        conn.execute("INSERT INTO messages (id, chat_id, role, content, client_request_id, created_at) VALUES ('a2', 'c1', 'assistant', 'r2', 'req-1', ?)", (NOW,))
        conn.execute("INSERT INTO messages (id, chat_id, role, content, client_request_id, created_at) VALUES ('u4', 'c2', 'user', 'q4', 'req-1', ?)", (NOW,))

    # Duplicate non-null client_request_id on user row in SAME chat is rejected.
    with pytest.raises(sqlite3.IntegrityError):
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO messages (id, chat_id, role, content, client_request_id, created_at) "
                "VALUES ('u-dup', 'c1', 'user', 'dup', 'req-1', ?)",
                (NOW,),
            )

    # Post-v3 FK violation is rejected.
    with pytest.raises(sqlite3.IntegrityError):
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO messages (id, chat_id, role, content, created_at) "
                "VALUES ('bad-fk', 'nonexistent', 'user', 'q', ?)",
                (NOW,),
            )


def test_migration_failure_rolls_back_and_backup_restores(tmp_path: Path) -> None:
    db_file = tmp_path / "corrupt_fk.db"
    _create_v2_db(db_file, with_orphan_fk=True)
    db = Database(db_file)

    with pytest.raises(sqlite3.IntegrityError, match="foreign_key_check"):
        db.init_schema()

    # Rollback preserved schema_version=2 and original rows.
    assert db.get_metadata()["schema_version"] == "2"
    with db.connect() as conn:
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(messages)").fetchall()}
        assert "client_request_id" not in cols
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 6

    # Backup restoration recovers the exact pre-migration database.
    backup_file = next((tmp_path / "backups").glob("knowgrid_pre_v3_*.db"))
    restored = tmp_path / "restored.db"
    shutil.copy2(backup_file, restored)
    restored_db = Database(restored)
    assert restored_db.get_metadata()["schema_version"] == "2"
    assert len(restored_db.execute_query("SELECT id FROM messages")) == 6


def test_cascade_delete_and_m1_zero_row_update_after_chat_deleted(tmp_path: Path) -> None:
    db = Database(tmp_path / "cascade.db")
    db.init_schema()

    with db.connect() as conn:
        conn.execute(
            "INSERT INTO documents (id, original_filename, relative_path, file_type, file_size_bytes, status, created_at, updated_at) "
            "VALUES ('d1', 'keep.pdf', 'data/source_library/d1.pdf', 'pdf', 100, 'active', ?, ?)",
            (NOW, NOW),
        )
        conn.execute("INSERT INTO chats (id, title, created_at, updated_at) VALUES ('c1', 'Active', ?, ?)", (NOW, NOW))
        conn.execute(
            "INSERT INTO messages (id, chat_id, role, content, verification_status, created_at) "
            "VALUES ('a-placeholder', 'c1', 'assistant', '', 'incomplete', ?)",
            (NOW,),
        )

    # Delete chat during simulated generation.
    with db.connect() as conn:
        conn.execute("DELETE FROM chats WHERE id = 'c1'")

    # M-1: late finalize UPDATE affects 0 rows safely and never recreates chat.
    with db.connect() as conn:
        cur_msg = conn.execute(
            "UPDATE messages SET content = ?, verification_status = 'incomplete' WHERE id = ?",
            ("partial answer", "a-placeholder"),
        )
        cur_chat = conn.execute(
            "UPDATE chats SET updated_at = ? WHERE id = ?",
            (NOW, "c1"),
        )
        assert cur_msg.rowcount == 0
        assert cur_chat.rowcount == 0

    assert db.execute_query("SELECT id FROM chats") == []
    assert db.execute_query("SELECT id FROM messages") == []
    assert db.execute_query("SELECT id FROM documents") == [{"id": "d1"}]
