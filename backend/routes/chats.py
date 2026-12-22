"""Authenticated conversation history CRUD endpoints (Step 14D-C / Stage C).

Scope rules:
- All endpoints require ``require_local_token`` (``X-Knowgrid-Token``).
- Delegates all SQLite operations to ``backend.chats.ChatService``.
- Never exposes SQLite errors, filesystem paths, stack traces, or tokens.
- No RAG ``chat_id`` integration or streaming persistence in this stage.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from backend.auth import require_local_token
from backend.chats import (
    DEFAULT_LIST_LIMIT,
    MAX_CHAT_TITLE_LENGTH,
    MAX_LIST_LIMIT,
    ChatService,
    ChatServiceError,
)

router = APIRouter(
    prefix="/api/v1/chats",
    tags=["chats"],
    dependencies=[Depends(require_local_token)],
)


class ChatCreateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=MAX_CHAT_TITLE_LENGTH)


class ChatRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=MAX_CHAT_TITLE_LENGTH)


def _get_service(request: Request) -> ChatService:
    svc: ChatService | None = getattr(request.app.state, "chat_service", None)
    if svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation history service is not configured.",
        )
    return svc


@router.post("", status_code=status.HTTP_201_CREATED)
def create_chat(
    request: Request,
    payload: ChatCreateRequest | None = None,
) -> dict[str, Any]:
    """Create a new conversation with an optional title."""
    svc = _get_service(request)
    title = payload.title if payload is not None else None
    try:
        return svc.create_chat(title=title)
    except ChatServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Conversation storage error.",
        ) from exc


@router.get("")
def list_chats(
    request: Request,
    limit: int = Query(default=DEFAULT_LIST_LIMIT, ge=1, le=MAX_LIST_LIMIT),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """List conversations ordered by most recent activity."""
    svc = _get_service(request)
    try:
        return svc.list_chats(limit=limit, offset=offset)
    except ChatServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Conversation storage error.",
        ) from exc


@router.get("/{chat_id}/messages")
def get_chat_messages(chat_id: str, request: Request) -> dict[str, Any]:
    """Retrieve a conversation and its messages in chronological order."""
    svc = _get_service(request)
    try:
        result = svc.get_messages(chat_id)
    except ChatServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Conversation storage error.",
        ) from exc
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    return result


@router.patch("/{chat_id}")
def rename_chat(
    chat_id: str,
    payload: ChatRenameRequest,
    request: Request,
) -> dict[str, Any]:
    """Rename an existing conversation."""
    svc = _get_service(request)
    try:
        updated = svc.rename_chat(chat_id, payload.title)
    except ChatServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Conversation storage error.",
        ) from exc
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    return updated


@router.delete("/{chat_id}")
def delete_chat(chat_id: str, request: Request) -> dict[str, str]:
    """Delete a conversation and cascade-delete its messages only."""
    svc = _get_service(request)
    try:
        deleted = svc.delete_chat(chat_id)
    except ChatServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Conversation storage error.",
        ) from exc
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    return {"id": chat_id, "status": "deleted"}
