"""SQLite-backed conversation history repository (Step 14D-B / Stage B).

Scope rules:
- Strictly parameterized SQLite operations using ``backend.db.Database``.
- Preserves schema v3 constraints, foreign keys, ``ON DELETE CASCADE``, and
  the partial unique index ``idx_messages_user_req_id``.
- Deleted chats are never recreated or resurrected by later message operations.
- No HTTP routes, RAG wiring, streaming lifecycle, or desktop UI code here.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any

from backend.db import Database, _utc_now_iso

DEFAULT_CHAT_TITLE = "New Chat"
MAX_CHAT_TITLE_LENGTH = 120
AUTO_TITLE_MAX_LENGTH = 60
DEFAULT_LIST_LIMIT = 100
MAX_LIST_LIMIT = 500
DEFAULT_FOLLOWUP_TURNS = 4
DEFAULT_FOLLOWUP_MAX_CHARS = 2000

ALLOWED_ROLES = frozenset({"user", "assistant", "system"})
ALLOWED_ANSWER_SOURCES = frozenset({"document", "pretrained", "partial", "conflicting"})
ALLOWED_VERIFICATION_STATUSES = frozenset(
    {
        "supported",
        "partially_supported",
        "unsupported",
        "conflicting",
        "unverified",
        "incomplete",
        "verified",
        "partial",
    }
)


class ChatServiceError(Exception):
    """Raised on invalid chat/message input, missing chat, or constraint conflict."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _collapse_whitespace(text: str) -> str:
    return " ".join((text or "").split())


def derive_chat_title(first_query: str, max_length: int = AUTO_TITLE_MAX_LENGTH) -> str:
    """Derive a concise title from the first user question without calling an LLM."""
    cleaned = _collapse_whitespace(first_query)
    if not cleaned:
        return DEFAULT_CHAT_TITLE
    if len(cleaned) <= max_length:
        return cleaned
    limit = max(1, max_length - 1)
    cut = cleaned[:limit]
    space_idx = cut.rfind(" ")
    if space_idx > 0:
        cut = cut[:space_idx]
    return cut.rstrip(" ,.;:-") + "…"


def _validate_title(title: str | None, *, allow_default: bool) -> str:
    cleaned = _collapse_whitespace(title or "")
    if not cleaned:
        if allow_default:
            return DEFAULT_CHAT_TITLE
        raise ChatServiceError("Chat title must not be empty.", status_code=422)
    if len(cleaned) > MAX_CHAT_TITLE_LENGTH:
        raise ChatServiceError(
            f"Chat title must not exceed {MAX_CHAT_TITLE_LENGTH} characters.",
            status_code=422,
        )
    return cleaned


def _serialize_citations(citations: list[dict[str, Any]] | None) -> str:
    if not citations:
        return "[]"
    return json.dumps(citations, ensure_ascii=False)


def _parse_citations(raw: str | None) -> list[dict[str, Any]]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def _normalize_warnings(warnings: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(warnings, dict):
        return {"retrieval": "", "verification": []}
    retrieval = str(warnings.get("retrieval") or "")
    raw_v = warnings.get("verification")
    if isinstance(raw_v, list):
        verification = [str(item) for item in raw_v if item is not None and str(item)]
    else:
        verification = []
    return {"retrieval": retrieval, "verification": verification}


def _serialize_warnings(warnings: dict[str, Any] | None) -> str:
    return json.dumps(_normalize_warnings(warnings), ensure_ascii=False)


def _parse_warnings(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {"retrieval": "", "verification": []}
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {"retrieval": "", "verification": []}
    return _normalize_warnings(parsed)


def _row_to_chat(row: sqlite3.Row) -> dict[str, Any]:
    keys = set(row.keys())
    data: dict[str, Any] = {
        "id": str(row["id"]),
        "title": str(row["title"]),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }
    if "message_count" in keys:
        data["message_count"] = int(row["message_count"])
    return data


def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "chat_id": str(row["chat_id"]),
        "role": str(row["role"]),
        "content": str(row["content"]),
        "answer_source": str(row["answer_source"]) if row["answer_source"] is not None else None,
        "verification_status": (
            str(row["verification_status"]) if row["verification_status"] is not None else None
        ),
        "citations": _parse_citations(row["citations_json"]),
        "warnings": _parse_warnings(row["warnings_json"]),
        "client_request_id": (
            str(row["client_request_id"]) if row["client_request_id"] is not None else None
        ),
        "created_at": str(row["created_at"]),
    }


def _validate_message_fields(
    *,
    role: str | None = None,
    content: str,
    answer_source: str | None = None,
    verification_status: str | None = None,
) -> None:
    if role is not None and role not in ALLOWED_ROLES:
        raise ChatServiceError(f"Unsupported message role: {role!r}.", status_code=422)
    if not isinstance(content, str):
        raise ChatServiceError("Message content must be a string.", status_code=422)
    if answer_source is not None and answer_source not in ALLOWED_ANSWER_SOURCES:
        raise ChatServiceError(
            f"Unsupported answer_source: {answer_source!r}.", status_code=422
        )
    if (
        verification_status is not None
        and verification_status not in ALLOWED_VERIFICATION_STATUSES
    ):
        raise ChatServiceError(
            f"Unsupported verification_status: {verification_status!r}.",
            status_code=422,
        )


class ChatService:
    """Focused SQLite service for Knowgrid conversations and messages."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def create_chat(self, title: str | None = None) -> dict[str, Any]:
        """Create a new conversation with a UUID ID and UTC ISO timestamps."""
        clean_title = _validate_title(title, allow_default=True)
        chat_id = str(uuid.uuid4())
        now = _utc_now_iso()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO chats (id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (chat_id, clean_title, now, now),
            )
        return {
            "id": chat_id,
            "title": clean_title,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }

    def list_chats(
        self,
        limit: int = DEFAULT_LIST_LIMIT,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List conversations ordered by most recent activity, including empty ones."""
        if not isinstance(limit, int) or isinstance(limit, bool) or not (1 <= limit <= MAX_LIST_LIMIT):
            raise ChatServiceError(
                f"limit must be an integer between 1 and {MAX_LIST_LIMIT}.",
                status_code=422,
            )
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ChatServiceError(
                "offset must be a non-negative integer.",
                status_code=422,
            )

        with self.db.connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM chats").fetchone()[0])
            rows = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM chats AS c
                LEFT JOIN messages AS m ON m.chat_id = c.id
                GROUP BY c.id, c.title, c.created_at, c.updated_at
                ORDER BY c.updated_at DESC, c.rowid DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return {"chats": [_row_to_chat(r) for r in rows], "total": total}

    def get_chat(self, chat_id: str) -> dict[str, Any] | None:
        """Return a single conversation with message count, or None if not found."""
        cleaned_id = (chat_id or "").strip()
        if not cleaned_id:
            return None
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM chats AS c
                LEFT JOIN messages AS m ON m.chat_id = c.id
                WHERE c.id = ?
                GROUP BY c.id, c.title, c.created_at, c.updated_at
                """,
                (cleaned_id,),
            ).fetchone()
        return _row_to_chat(row) if row is not None else None

    def get_messages(self, chat_id: str) -> dict[str, Any] | None:
        """Return a conversation and all its messages in chronological order."""
        cleaned_id = (chat_id or "").strip()
        if not cleaned_id:
            return None
        with self.db.connect() as conn:
            chat_row = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM chats AS c
                LEFT JOIN messages AS m ON m.chat_id = c.id
                WHERE c.id = ?
                GROUP BY c.id, c.title, c.created_at, c.updated_at
                """,
                (cleaned_id,),
            ).fetchone()
            if chat_row is None:
                return None

            msg_rows = conn.execute(
                """
                SELECT
                    id, chat_id, role, content, answer_source,
                    verification_status, citations_json, warnings_json,
                    client_request_id, created_at
                FROM messages
                WHERE chat_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (cleaned_id,),
            ).fetchall()
        return {
            "chat": _row_to_chat(chat_row),
            "messages": [_row_to_message(r) for r in msg_rows],
        }

    def rename_chat(self, chat_id: str, title: str) -> dict[str, Any] | None:
        """Rename an existing conversation; returns None if the chat does not exist."""
        cleaned_id = (chat_id or "").strip()
        clean_title = _validate_title(title, allow_default=False)
        if not cleaned_id:
            return None
        now = _utc_now_iso()
        with self.db.connect() as conn:
            cur = conn.execute(
                "UPDATE chats SET title = ?, updated_at = ? WHERE id = ?",
                (clean_title, now, cleaned_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM chats AS c
                LEFT JOIN messages AS m ON m.chat_id = c.id
                WHERE c.id = ?
                GROUP BY c.id, c.title, c.created_at, c.updated_at
                """,
                (cleaned_id,),
            ).fetchone()
        return _row_to_chat(row) if row is not None else None

    def delete_chat(self, chat_id: str) -> bool:
        """Delete a conversation and cascade-delete its messages only."""
        cleaned_id = (chat_id or "").strip()
        if not cleaned_id:
            return False
        with self.db.connect() as conn:
            cur = conn.execute("DELETE FROM chats WHERE id = ?", (cleaned_id,))
            return cur.rowcount > 0

    def add_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        *,
        answer_source: str | None = None,
        verification_status: str | None = None,
        citations: list[dict[str, Any]] | None = None,
        warnings: dict[str, Any] | None = None,
        client_request_id: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Persist a single message in an existing conversation atomically.

        Raises ``ChatServiceError(404)`` if the chat does not exist (never
        resurrects a deleted chat) and ``ChatServiceError(409)`` if a duplicate
        non-null user ``client_request_id`` violates ``idx_messages_user_req_id``.
        """
        cleaned_chat_id = (chat_id or "").strip()
        if not cleaned_chat_id:
            raise ChatServiceError("Chat not found.", status_code=404)

        _validate_message_fields(
            role=role,
            content=content,
            answer_source=answer_source,
            verification_status=verification_status,
        )
        req_id = (client_request_id or "").strip() or None
        msg_id = str(uuid.uuid4())
        ts = created_at or _utc_now_iso()
        citations_json = _serialize_citations(citations)
        warnings_json = _serialize_warnings(warnings)

        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            exists = conn.execute(
                "SELECT 1 FROM chats WHERE id = ?",
                (cleaned_chat_id,),
            ).fetchone()
            if exists is None:
                raise ChatServiceError("Chat not found.", status_code=404)

            try:
                conn.execute(
                    """
                    INSERT INTO messages (
                        id, chat_id, role, content, answer_source,
                        verification_status, citations_json, warnings_json,
                        client_request_id, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        msg_id,
                        cleaned_chat_id,
                        role,
                        content,
                        answer_source,
                        verification_status,
                        citations_json,
                        warnings_json,
                        req_id,
                        ts,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                msg = str(exc).lower()
                if "unique" in msg or "client_request_id" in msg:
                    raise ChatServiceError(
                        "Duplicate request already recorded for this conversation.",
                        status_code=409,
                    ) from exc
                raise

            conn.execute(
                "UPDATE chats SET updated_at = ? WHERE id = ?",
                (ts, cleaned_chat_id),
            )

        return {
            "id": msg_id,
            "chat_id": cleaned_chat_id,
            "role": role,
            "content": content,
            "answer_source": answer_source,
            "verification_status": verification_status,
            "citations": _parse_citations(citations_json),
            "warnings": _parse_warnings(warnings_json),
            "client_request_id": req_id,
            "created_at": ts,
        }

    def update_message(
        self,
        message_id: str,
        *,
        content: str,
        answer_source: str | None = None,
        verification_status: str | None = None,
        citations: list[dict[str, Any]] | None = None,
        warnings: dict[str, Any] | None = None,
    ) -> bool:
        """Update an existing message; returns False safely if deleted (Audit M-1)."""
        cleaned_id = (message_id or "").strip()
        if not cleaned_id:
            return False

        _validate_message_fields(
            content=content,
            answer_source=answer_source,
            verification_status=verification_status,
        )
        citations_json = _serialize_citations(citations)
        warnings_json = _serialize_warnings(warnings)
        now = _utc_now_iso()

        with self.db.connect() as conn:
            cur = conn.execute(
                """
                UPDATE messages
                SET content = ?,
                    answer_source = ?,
                    verification_status = ?,
                    citations_json = ?,
                    warnings_json = ?
                WHERE id = ?
                """,
                (
                    content,
                    answer_source,
                    verification_status,
                    citations_json,
                    warnings_json,
                    cleaned_id,
                ),
            )
            if cur.rowcount == 0:
                return False
            conn.execute(
                """
                UPDATE chats
                SET updated_at = ?
                WHERE id = (SELECT chat_id FROM messages WHERE id = ?)
                """,
                (now, cleaned_id),
            )
        return True

    def get_followup_history(
        self,
        chat_id: str,
        *,
        max_turns: int = DEFAULT_FOLLOWUP_TURNS,
        max_chars: int = DEFAULT_FOLLOWUP_MAX_CHARS,
    ) -> list[dict[str, str]]:
        """Return bounded chronological completed turns for follow-up context (D-3).

        Excludes ``system`` rows, ``incomplete`` or empty assistant replies, and
        orphaned user prompts without a paired completed assistant reply.
        """
        cleaned_id = (chat_id or "").strip()
        if not cleaned_id or max_turns <= 0 or max_chars <= 0:
            return []

        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, verification_status
                FROM messages
                WHERE chat_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (cleaned_id,),
            ).fetchall()

        pairs: list[tuple[str, str]] = []
        pending_user: str | None = None
        for row in rows:
            role = str(row["role"])
            content = str(row["content"])
            status = str(row["verification_status"]) if row["verification_status"] is not None else None
            if role == "user":
                pending_user = content if content.strip() else None
            elif role == "assistant":
                if (
                    pending_user is not None
                    and status != "incomplete"
                    and content.strip()
                ):
                    pairs.append((pending_user, content))
                pending_user = None
            else:
                continue

        recent = pairs[-max_turns:]
        kept_reversed: list[tuple[str, str]] = []
        used_chars = 0
        for user_text, assistant_text in reversed(recent):
            pair_len = len(user_text) + len(assistant_text)
            if used_chars + pair_len <= max_chars:
                kept_reversed.append((user_text, assistant_text))
                used_chars += pair_len
                continue
            if not kept_reversed:
                remaining = max_chars - len(user_text)
                if remaining > 1:
                    kept_reversed.append((user_text, assistant_text[: remaining - 1] + "…"))
                elif max_chars > 1:
                    kept_reversed.append((user_text[: max_chars - 1] + "…", ""))
            break

        history: list[dict[str, str]] = []
        for user_text, assistant_text in reversed(kept_reversed):
            history.append({"role": "user", "content": user_text})
            if assistant_text:
                history.append({"role": "assistant", "content": assistant_text})
        return history

    def recover_unfinished_messages(self) -> int:
        """Mark unfinished assistant messages (NULL status) as ``incomplete`` (D-5).

        Preserves existing content, citations, warnings, and never alters
        completed or already-``incomplete`` records. Safe to run repeatedly.
        """
        with self.db.connect() as conn:
            cur = conn.execute(
                """
                UPDATE messages
                SET verification_status = 'incomplete'
                WHERE role = 'assistant'
                  AND verification_status IS NULL
                """
            )
            return int(cur.rowcount)
