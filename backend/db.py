"""SQLite authoritative database foundation for Knowgrid Base V1.

Design constraints:
- Strictly SQLite-only (Python built-in ``sqlite3``). No ChromaDB or BM25 code.
- No global shared connections; each operation opens and cleanly closes its own.
- Foreign-key enforcement enabled on every connection.
- Index reconciliation belongs in a coordinator module (``main.py`` / ``ingestion.py``).
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

SCHEMA_VERSION = 3
DEFAULT_EMBEDDING_MODEL = "Qwen3-Embedding-0.6B-Q8_0.gguf"
DEFAULT_EMBEDDING_DIM = 1024

MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB
MAX_TOTAL_STORAGE_BYTES = 1024 * 1024 * 1024  # 1 GB
MAX_ACTIVE_PENDING_FILES = 500

MESSAGE_VERIFICATION_STATUSES_SQL = (
    "'supported', 'partially_supported', 'unsupported', 'conflicting', "
    "'unverified', 'incomplete', 'verified', 'partial'"
)

# Created ONLY after the v3 `client_request_id` column is guaranteed to exist (Audit H-1).
_V3_USER_REQ_ID_INDEX_SQL = """
CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_user_req_id
    ON messages (chat_id, client_request_id)
    WHERE role = 'user' AND client_request_id IS NOT NULL
"""

_MESSAGES_V3_TABLE_SQL = f"""
CREATE TABLE messages_new (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats (id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    answer_source TEXT CHECK (answer_source IN ('document', 'pretrained', 'partial', 'conflicting') OR answer_source IS NULL),
    verification_status TEXT CHECK (verification_status IN ({MESSAGE_VERIFICATION_STATUSES_SQL}) OR verification_status IS NULL),
    citations_json TEXT,
    warnings_json TEXT,
    client_request_id TEXT,
    created_at TEXT NOT NULL
)
"""

_INITIAL_SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS schema_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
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

CREATE INDEX IF NOT EXISTS idx_documents_status ON documents (status);
CREATE INDEX IF NOT EXISTS idx_documents_created_at ON documents (created_at);

CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats (id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    answer_source TEXT CHECK (answer_source IN ('document', 'pretrained', 'partial', 'conflicting') OR answer_source IS NULL),
    verification_status TEXT CHECK (verification_status IN ({MESSAGE_VERIFICATION_STATUSES_SQL}) OR verification_status IS NULL),
    citations_json TEXT,
    warnings_json TEXT,
    client_request_id TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_chat_id_created ON messages (chat_id, created_at);

CREATE TABLE IF NOT EXISTS memory (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.0 CHECK (confidence >= 0.0 AND confidence <= 1.0),
    source TEXT NOT NULL CHECK (source IN ('learned', 'user')),
    updated_at TEXT NOT NULL
);
"""

def _migrate_v2_add_replaces_doc_id(conn: sqlite3.Connection) -> None:
    """Idempotently add nullable ``replaces_doc_id`` column to ``documents``."""
    cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
    if "replaces_doc_id" not in cols:
        conn.execute("ALTER TABLE documents ADD COLUMN replaces_doc_id TEXT")


# Ordered future migrations: {target_version: migration_fn(conn)}
_MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {
    2: _migrate_v2_add_replaces_doc_id,
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Lightweight SQLite manager bound to a single database file path."""

    def __init__(
        self,
        db_path: Path,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        timeout: float = 10.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self.timeout = timeout

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a per-operation connection with FK enforcement and safe cleanup."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=self.timeout)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def backup_database(self, prefix: str = "knowgrid_pre_v3") -> Path:
        """Create and integrity-check a WAL-safe timestamped SQLite backup."""
        backup_dir = self.db_path.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup_path = backup_dir / f"{prefix}_{stamp}.db"

        src_conn = sqlite3.connect(str(self.db_path), timeout=self.timeout)
        dst_conn = sqlite3.connect(str(backup_path), timeout=self.timeout)
        try:
            src_conn.backup(dst_conn)
            check = dst_conn.execute("PRAGMA integrity_check;").fetchone()
            if check is None or str(check[0]).lower() != "ok":
                raise sqlite3.DatabaseError("Pre-migration backup failed integrity_check.")
        except Exception:
            dst_conn.close()
            if backup_path.exists():
                try:
                    backup_path.unlink()
                except OSError:
                    pass
            raise
        else:
            dst_conn.close()
        finally:
            src_conn.close()
        return backup_path

    def _migrate_v3_expand_message_statuses(self, now: str) -> None:
        """Rebuild ``messages`` for schema v3 outside any active transaction (Audit H-1/H-2).

        Procedure:
        1. Create and verify a timestamped online backup under ``database/backups/``.
        2. Open a dedicated ``isolation_level=None`` connection (no active transaction).
        3. Disable foreign keys and assert ``PRAGMA foreign_keys == 0``.
        4. Execute ``BEGIN IMMEDIATE`` -> rebuild table -> preserve rows/counts ->
           recreate indexes (including ``idx_messages_user_req_id``) ->
           ``PRAGMA foreign_key_check`` -> bump ``schema_version`` to ``3`` -> ``COMMIT``.
        5. Roll back cleanly on any failure before ``COMMIT``.
        6. Re-enable and assert ``PRAGMA foreign_keys == 1`` before closing.
        """
        if self.db_path.exists() and self.db_path.stat().st_size > 0:
            self.backup_database(prefix="knowgrid_pre_v3")

        mig_conn = sqlite3.connect(
            str(self.db_path),
            timeout=self.timeout,
            isolation_level=None,
        )
        mig_conn.row_factory = sqlite3.Row
        try:
            if mig_conn.in_transaction:
                raise RuntimeError("Migration connection must not have an active transaction.")
            mig_conn.execute("PRAGMA busy_timeout = 5000;")
            mig_conn.execute("PRAGMA foreign_keys = OFF;")
            fk_disabled = mig_conn.execute("PRAGMA foreign_keys;").fetchone()
            if fk_disabled is None or int(fk_disabled[0]) != 0:
                raise RuntimeError("Failed to disable foreign_keys prior to v3 table rebuild.")

            mig_conn.execute("BEGIN IMMEDIATE;")
            try:
                cols = {
                    str(r["name"])
                    for r in mig_conn.execute("PRAGMA table_info(messages)").fetchall()
                }
                warnings_expr = "warnings_json" if "warnings_json" in cols else "NULL"
                client_req_expr = "client_request_id" if "client_request_id" in cols else "NULL"

                orig_count = int(
                    mig_conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
                )
                mig_conn.execute("DROP TABLE IF EXISTS messages_new;")
                mig_conn.execute(_MESSAGES_V3_TABLE_SQL)
                mig_conn.execute(
                    f"""
                    INSERT INTO messages_new (
                        id, chat_id, role, content, answer_source, verification_status,
                        citations_json, warnings_json, client_request_id, created_at
                    )
                    SELECT
                        id, chat_id, role, content, answer_source, verification_status,
                        citations_json, {warnings_expr}, {client_req_expr}, created_at
                    FROM messages
                    """
                )
                new_count = int(
                    mig_conn.execute("SELECT COUNT(*) FROM messages_new").fetchone()[0]
                )
                if new_count != orig_count:
                    raise RuntimeError(
                        f"v3 migration row-count mismatch (expected {orig_count}, got {new_count})."
                    )

                mig_conn.execute("DROP TABLE messages;")
                mig_conn.execute("ALTER TABLE messages_new RENAME TO messages;")
                mig_conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_messages_chat_id_created "
                    "ON messages (chat_id, created_at);"
                )
                mig_conn.execute(_V3_USER_REQ_ID_INDEX_SQL)

                fk_issues = mig_conn.execute("PRAGMA foreign_key_check;").fetchall()
                if fk_issues:
                    raise sqlite3.IntegrityError(
                        f"v3 migration failed foreign_key_check ({len(fk_issues)} violation(s))."
                    )

                mig_conn.execute(
                    "UPDATE schema_metadata SET value = ?, updated_at = ? "
                    "WHERE key = 'schema_version'",
                    ("3", now),
                )
                mig_conn.execute("COMMIT;")
            except Exception:
                if mig_conn.in_transaction:
                    mig_conn.execute("ROLLBACK;")
                raise
        finally:
            try:
                if not mig_conn.in_transaction:
                    mig_conn.execute("PRAGMA foreign_keys = ON;")
                    fk_enabled = mig_conn.execute("PRAGMA foreign_keys;").fetchone()
                    if fk_enabled is None or int(fk_enabled[0]) != 1:
                        raise RuntimeError("Failed to re-enable foreign_keys after v3 migration.")
            finally:
                mig_conn.close()

    def init_schema(self) -> None:
        """Create tables idempotently, seed metadata, and run pending migrations."""
        now = _utc_now_iso()
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(_INITIAL_SCHEMA_SQL)
            # Re-enable FK enforcement after executescript (SQLite implicit commit).
            conn.execute("PRAGMA foreign_keys = ON;")

            defaults = [
                ("schema_version", str(SCHEMA_VERSION), now),
                ("embedding_model", self.embedding_model, now),
                ("embedding_dim", str(self.embedding_dim), now),
            ]
            conn.executemany(
                "INSERT OR IGNORE INTO schema_metadata (key, value, updated_at) VALUES (?, ?, ?)",
                defaults,
            )

            current_version = self._apply_migrations(conn, now)

        # Audit H-2: initial connection is fully committed and closed before
        # opening the standalone autocommit v3 migration connection.
        if current_version < 3:
            self._migrate_v3_expand_message_statuses(now)

        # Audit H-1: create partial unique index only after v3 column exists,
        # and verify foreign_keys enforcement on a normal application connection.
        with self.connect() as conn:
            conn.execute(_V3_USER_REQ_ID_INDEX_SQL)
            fk_row = conn.execute("PRAGMA foreign_keys;").fetchone()
            if fk_row is None or int(fk_row[0]) != 1:
                raise RuntimeError("Foreign key enforcement is not active on application connection.")

    def _apply_migrations(self, conn: sqlite3.Connection, now: str) -> int:
        row = conn.execute(
            "SELECT value FROM schema_metadata WHERE key = 'schema_version'"
        ).fetchone()
        current_version = int(row["value"]) if row else 0
        for version in sorted(_MIGRATIONS.keys()):
            if version > current_version:
                _MIGRATIONS[version](conn)
                conn.execute(
                    "UPDATE schema_metadata SET value = ?, updated_at = ? WHERE key = 'schema_version'",
                    (str(version), now),
                )
                current_version = version
        return current_version

    def check_ready(self) -> bool:
        """Return True if the database responds and contains schema_metadata."""
        try:
            with self.connect() as conn:
                conn.execute("SELECT 1").fetchone()
                row = conn.execute(
                    "SELECT value FROM schema_metadata WHERE key = 'schema_version'"
                ).fetchone()
                return row is not None
        except sqlite3.Error:
            return False

    def get_metadata(self) -> dict[str, str]:
        """Return all key/value pairs from ``schema_metadata``."""
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value FROM schema_metadata").fetchall()
            return {str(r["key"]): str(r["value"]) for r in rows}

    def get_active_storage_usage(self) -> dict[str, int]:
        """Return count and total bytes of active/pending/processing documents."""
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS file_count, COALESCE(SUM(file_size_bytes), 0) AS total_bytes
                FROM documents
                WHERE status IN ('pending', 'processing', 'active')
                """
            ).fetchone()
            return {
                "file_count": int(row["file_count"]),
                "total_bytes": int(row["total_bytes"]),
            }

    def execute_query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Convenience helper returning rows as plain dicts."""
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
