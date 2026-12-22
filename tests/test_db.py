"""Focused SQLite database foundation tests using isolated temporary databases."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.auth import TOKEN_HEADER_NAME, generate_launch_token
from backend.db import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    MAX_FILE_SIZE_BYTES,
    SCHEMA_VERSION,
    Database,
)
from backend.main import create_app
from config.paths import AppPaths


def _make_db(tmp_path: Path) -> Database:
    db = Database(tmp_path / "test_knowgrid.db")
    db.init_schema()
    return db


def test_initialization_creates_expected_tables_and_metadata(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    tables = {
        r["name"]
        for r in db.execute_query(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    assert tables == {"schema_metadata", "documents", "chats", "messages", "memory"}

    meta = db.get_metadata()
    assert meta["schema_version"] == str(SCHEMA_VERSION)
    assert meta["embedding_model"] == DEFAULT_EMBEDDING_MODEL
    assert meta["embedding_dim"] == str(DEFAULT_EMBEDDING_DIM) == "1024"


def test_repeated_initialization_is_idempotent(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO chats (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            ("c1", "Existing chat", "2026-12-20T00:00:00+00:00", "2026-12-20T00:00:00+00:00"),
        )
        conn.execute(
            "UPDATE schema_metadata SET value = ? WHERE key = 'embedding_model'",
            ("custom-model.gguf",),
        )

    db.init_schema()
    db.init_schema()

    chats = db.execute_query("SELECT id, title FROM chats")
    assert chats == [{"id": "c1", "title": "Existing chat"}]
    assert db.get_metadata()["embedding_model"] == "custom-model.gguf"


def test_foreign_key_enforcement_and_cascade_delete(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    with pytest.raises(sqlite3.IntegrityError):
        with db.connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (id, chat_id, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                ("m1", "missing-chat", "user", "hello", "2026-12-20T00:00:00+00:00"),
            )

    with db.connect() as conn:
        conn.execute(
            "INSERT INTO chats (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            ("c1", "Test", "2026-12-20T00:00:00+00:00", "2026-12-20T00:00:00+00:00"),
        )
        conn.execute(
            "INSERT INTO messages (id, chat_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
            ("m1", "c1", "user", "hello", "2026-12-20T00:00:00+00:00"),
        )

    with db.connect() as conn:
        conn.execute("DELETE FROM chats WHERE id = ?", ("c1",))

    assert db.execute_query("SELECT id FROM messages") == []


def test_insert_read_and_memory_round_trip(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    now = "2026-12-20T00:00:00+00:00"
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO memory (key, value, confidence, source, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            ("tone", "concise", 0.8, "learned", now),
        )
    rows = db.execute_query("SELECT key, value, confidence, source FROM memory")
    assert rows == [{"key": "tone", "value": "concise", "confidence": 0.8, "source": "learned"}]


def test_transaction_rollback_on_exception(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    now = "2026-12-20T00:00:00+00:00"
    with pytest.raises(RuntimeError, match="boom"):
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO chats (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                ("c-rollback", "Should rollback", now, now),
            )
            raise RuntimeError("boom")

    assert db.execute_query("SELECT id FROM chats WHERE id = 'c-rollback'") == []


def test_connection_is_closed_after_context(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    with db.connect() as conn:
        captured = conn
        assert captured.execute("SELECT 1").fetchone()[0] == 1

    with pytest.raises(sqlite3.ProgrammingError):
        captured.execute("SELECT 1")


def test_document_constraints_and_active_storage_usage(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    now = "2026-12-20T00:00:00+00:00"

    # Reject >100 MB file
    with pytest.raises(sqlite3.IntegrityError):
        with db.connect() as conn:
            conn.execute(
                """
                INSERT INTO documents
                (id, original_filename, relative_path, file_type, file_size_bytes, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("d-big", "huge.pdf", "data/source_library/d-big.pdf", "pdf", MAX_FILE_SIZE_BYTES + 1, "active", now, now),
            )

    # Reject unsupported file type
    with pytest.raises(sqlite3.IntegrityError):
        with db.connect() as conn:
            conn.execute(
                """
                INSERT INTO documents
                (id, original_filename, relative_path, file_type, file_size_bytes, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("d-exe", "bad.exe", "data/source_library/d-exe.exe", "exe", 10, "active", now, now),
            )

    # Insert active, pending, failed, and deleted rows
    with db.connect() as conn:
        rows = [
            ("d1", "a.pdf", "data/source_library/d1.pdf", "pdf", 1000, "active", now, now),
            ("d2", "b.txt", "data/source_library/d2.txt", "txt", 500, "pending", now, now),
            ("d3", "c.docx", "data/source_library/d3.docx", "docx", 2000, "failed", now, now),
            ("d4", "d.pdf", "data/source_library/d4.pdf", "pdf", 3000, "deleted", now, now),
        ]
        conn.executemany(
            """
            INSERT INTO documents
            (id, original_filename, relative_path, file_type, file_size_bytes, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    usage = db.get_active_storage_usage()
    assert usage == {"file_count": 2, "total_bytes": 1500}


def test_backend_reports_database_readiness_without_leaking_paths(tmp_path: Path) -> None:
    token = generate_launch_token()
    paths = AppPaths.from_root(tmp_path)
    db_file = paths.sqlite_db
    app = create_app(auth_token=token, db_path=db_file, paths=paths)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["ready"] is True
        assert body["database_ready"] is True
        assert str(db_file) not in r_health.text
        assert "backend_test.db" not in r_health.text

        r_status = client.get("/api/v1/status", headers={TOKEN_HEADER_NAME: token})
        assert r_status.status_code == 200
        assert r_status.json()["database_ready"] is True


def test_backend_reports_degraded_when_database_fails(tmp_path: Path) -> None:
    # Point db_path to a directory path to force SQLite initialization failure
    paths = AppPaths.from_root(tmp_path)
    bad_db_path = tmp_path / "not_a_file_dir"
    bad_db_path.mkdir()
    token = generate_launch_token()
    app = create_app(auth_token=token, db_path=bad_db_path, paths=paths)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["ready"] is False
        assert body["database_ready"] is False
        assert "not_a_file_dir" not in resp.text
        assert "OperationalError" not in resp.text
