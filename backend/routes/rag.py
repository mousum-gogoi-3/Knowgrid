"""Token-protected RAG generation endpoint (Step 10B)."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
import time
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.auth import require_local_token
from backend.chats import (
    DEFAULT_FOLLOWUP_MAX_CHARS,
    DEFAULT_FOLLOWUP_TURNS,
    ChatService,
    ChatServiceError,
    derive_chat_title,
)
from backend.llama_client import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE
from backend.rag import RAGError, RAGService

_logger = logging.getLogger("knowgrid_backend")

router = APIRouter(
    prefix="/api/v1/rag",
    tags=["rag"],
    dependencies=[Depends(require_local_token)],
)


class RAGGenerateRequest(BaseModel):
    query: str = Field(..., description="Non-empty user question")
    stream: bool = Field(default=True, description="Stream SSE events when true")
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0)
    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS, ge=1, le=4096)
    chat_id: str | None = Field(
        default=None,
        description="Optional existing conversation ID for follow-up history & user-message persistence",
    )
    create_chat: bool = Field(
        default=False,
        description="When true and chat_id is omitted, lazily create a new conversation",
    )
    client_request_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional nullable client request ID for duplicate user-message protection",
    )


def _build_warnings_dict(
    retrieval_warnings: list[str] | None,
    degraded: bool,
    failed_sources: list[str] | None,
    verification_warnings: list[str] | None,
) -> dict[str, Any]:
    parts: list[str] = []
    if degraded:
        if failed_sources:
            parts.append(
                f"Degraded retrieval (unavailable: {', '.join(str(x) for x in failed_sources)})."
            )
        else:
            parts.append("Degraded retrieval results.")
    for w in retrieval_warnings or []:
        if w:
            parts.append(str(w))
    return {
        "retrieval": " ".join(parts),
        "verification": [str(w) for w in (verification_warnings or []) if w],
    }


def _make_once_finalizer(
    chat_svc: ChatService | None,
    assistant_message_id: str | None,
):
    """Return a thread-safe, exactly-once finalizer for an assistant message (D-5)."""
    lock = threading.Lock()
    state = {"done": False}

    def _finalize(
        *,
        content: str,
        answer_source: str | None,
        verification_status: str,
        citations: list[dict[str, Any]],
        warnings: dict[str, Any],
    ) -> str | None:
        if not assistant_message_id or chat_svc is None:
            return None
        with lock:
            if state["done"]:
                return None
            state["done"] = True
        try:
            chat_svc.update_message(
                assistant_message_id,
                content=content,
                answer_source=answer_source,
                verification_status=verification_status,
                citations=citations,
                warnings=warnings,
            )
            return None
        except Exception:
            return "Answer was generated but could not be saved to history."

    return _finalize


def _prepare_chat_context(
    payload: RAGGenerateRequest,
    request: Request,
) -> tuple[list[dict[str, str]] | None, dict[str, str], ChatService | None]:
    """Validate chat_id, load bounded history, persist user & assistant placeholder.

    Returns ``(history, chat_meta, chat_svc)``. When neither ``chat_id`` nor
    ``create_chat`` is supplied, returns ``(None, {}, None)`` without touching
    SQLite so existing stateless callers remain 100% unchanged.
    """
    raw_chat_id = (payload.chat_id or "").strip() if payload.chat_id is not None else None
    if payload.chat_id is not None and not raw_chat_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    if raw_chat_id is None and not payload.create_chat:
        return None, {}, None

    chat_svc: ChatService | None = getattr(request.app.state, "chat_service", None)
    if chat_svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation history service is not configured.",
        )

    cleaned_query = (payload.query or "").strip()
    if not cleaned_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query must not be empty.",
        )

    try:
        if raw_chat_id is not None:
            existing = chat_svc.get_chat(raw_chat_id)
            if existing is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Conversation not found.",
                )
            resolved_chat_id = str(existing["id"])
        else:
            created = chat_svc.create_chat(title=derive_chat_title(cleaned_query))
            resolved_chat_id = str(created["id"])

        history = chat_svc.get_followup_history(
            resolved_chat_id,
            max_turns=DEFAULT_FOLLOWUP_TURNS,
            max_chars=DEFAULT_FOLLOWUP_MAX_CHARS,
        )
        user_msg = chat_svc.add_message(
            resolved_chat_id,
            "user",
            cleaned_query,
            client_request_id=payload.client_request_id,
        )
        assistant_msg = chat_svc.add_message(
            resolved_chat_id,
            "assistant",
            "",
            verification_status="incomplete",
        )
    except HTTPException:
        raise
    except ChatServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Conversation storage error.",
        ) from exc

    return (
        history,
        {
            "chat_id": resolved_chat_id,
            "user_message_id": str(user_msg["id"]),
            "assistant_message_id": str(assistant_msg["id"]),
        },
        chat_svc,
    )


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/generate")
async def generate_answer(payload: RAGGenerateRequest, request: Request) -> Any:
    """Run grounded RAG generation (SSE stream or JSON response)."""
    rag_svc: RAGService | None = getattr(request.app.state, "rag_service", None)
    if rag_svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG generation service is not configured.",
        )
    embed_fn = getattr(request.app.state, "embed_fn", None)
    rerank_fn = getattr(request.app.state, "rerank_fn", None)
    generate_fn = getattr(request.app.state, "generate_fn", None)
    generate_stream_fn = getattr(request.app.state, "generate_stream_fn", None)

    if not payload.stream:
        if generate_fn is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Generation function is not configured.",
            )
        history, chat_meta, chat_svc = _prepare_chat_context(payload, request)
        finalize_once = _make_once_finalizer(
            chat_svc, chat_meta.get("assistant_message_id")
        )
        try:
            result = await asyncio.to_thread(
                rag_svc.generate,
                payload.query,
                embed_fn,
                rerank_fn,
                generate_fn,
                payload.temperature,
                payload.max_tokens,
                history,
            )
        except RAGError as exc:
            finalize_once(
                content="",
                answer_source=None,
                verification_status="incomplete",
                citations=[],
                warnings={"retrieval": "", "verification": []},
            )
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

        retrieval_info = result.get("retrieval") or {}
        v_info = result.get("verification") or {}
        warning_msg = finalize_once(
            content=str(result.get("answer") or ""),
            answer_source=result.get("answer_source_hint"),
            verification_status=str(result.get("verification_status") or "unverified"),
            citations=list(result.get("citations") or []),
            warnings=_build_warnings_dict(
                retrieval_info.get("warnings"),
                bool(retrieval_info.get("degraded", False)),
                list(retrieval_info.get("failed_sources") or []),
                list(v_info.get("warnings") or []),
            ),
        )
        if chat_meta:
            result = {**result, **chat_meta}
        if warning_msg:
            result["history_warning"] = warning_msg
        return result

    # Pre-validate query & prepare stream before returning 200 SSE response.
    if not (payload.query or "").strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query must not be empty.",
        )
    if generate_stream_fn is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Generation stream function is not configured.",
        )
    history, chat_meta, chat_svc = _prepare_chat_context(payload, request)
    finalize_once = _make_once_finalizer(
        chat_svc, chat_meta.get("assistant_message_id")
    )

    cancel_event = threading.Event()

    def _is_cancelled() -> bool:
        return cancel_event.is_set()

    async def _event_stream() -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def _push(kind: str, value: Any) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, (kind, value))
            except RuntimeError:
                # Event loop already closed during shutdown.
                return

        def _worker() -> None:
            iterator = None
            t_start = time.monotonic()
            token_count = 0
            chat_label = "persisted" if chat_meta.get("chat_id") else "stateless"
            _logger.info(
                "RAG stream start (mode=%s, has_history=%s)",
                chat_label,
                bool(history),
            )
            assistant_parts: list[str] = []
            saved_citations: list[dict[str, Any]] = []
            saved_source: str | None = None
            saved_retrieval_warnings: list[str] = []
            saved_degraded = False
            saved_failed_sources: list[str] = []
            saved_v_warnings: list[str] = []
            final_status = "incomplete"
            try:
                iterator = rag_svc.generate_stream_events(
                    query=payload.query,
                    embed_fn=embed_fn,
                    rerank_fn=rerank_fn,
                    generate_stream_fn=generate_stream_fn,
                    temperature=payload.temperature,
                    max_tokens=payload.max_tokens,
                    history=history,
                    is_cancelled=_is_cancelled,
                )
                for event_name, event_payload in iterator:
                    if event_name == "meta":
                        saved_citations = list(event_payload.get("citations") or [])
                        saved_source = event_payload.get("answer_source_hint")
                        saved_retrieval_warnings = list(event_payload.get("warnings") or [])
                        saved_degraded = bool(event_payload.get("degraded", False))
                        saved_failed_sources = list(event_payload.get("failed_sources") or [])
                        _logger.info(
                            "RAG stream meta (mode=%s, citations=%d, degraded=%s)",
                            chat_label,
                            len(saved_citations),
                            saved_degraded,
                        )
                        if chat_meta:
                            event_payload = {**event_payload, **chat_meta}
                    elif event_name == "token":
                        delta = event_payload.get("delta")
                        if delta:
                            token_count += 1
                            assistant_parts.append(str(delta))
                    elif event_name == "verification":
                        saved_v_warnings = list(event_payload.get("warnings") or [])
                    elif event_name == "done":
                        done_state = event_payload.get("status")
                        elapsed_ms = (time.monotonic() - t_start) * 1000.0
                        if done_state == "complete" and not cancel_event.is_set():
                            final_status = str(event_payload.get("verification_status") or "unverified")
                            if token_count == 0:
                                _logger.warning(
                                    "RAG stream completed with zero tokens (mode=%s, elapsed_ms=%.0f)",
                                    chat_label,
                                    elapsed_ms,
                                )
                        else:
                            final_status = "incomplete"
                        _logger.info(
                            "RAG stream done (mode=%s, status=%s, verification=%s, tokens=%d, elapsed_ms=%.0f)",
                            chat_label,
                            done_state,
                            final_status,
                            token_count,
                            elapsed_ms,
                        )
                        history_warning = finalize_once(
                            content="".join(assistant_parts),
                            answer_source=saved_source,
                            verification_status=final_status,
                            citations=saved_citations,
                            warnings=_build_warnings_dict(
                                saved_retrieval_warnings,
                                saved_degraded,
                                saved_failed_sources,
                                saved_v_warnings,
                            ),
                        )
                        if chat_meta:
                            event_payload = {
                                **event_payload,
                                "assistant_message_id": chat_meta["assistant_message_id"],
                            }
                        if history_warning:
                            event_payload = {**event_payload, "history_warning": history_warning}
                    _push("item", (event_name, event_payload))
                    if cancel_event.is_set():
                        break
            except RAGError as exc:
                _logger.warning(
                    "RAG stream failed (mode=%s, type=RAGError, status=%d, elapsed_ms=%.0f)",
                    chat_label,
                    exc.status_code,
                    (time.monotonic() - t_start) * 1000.0,
                )
                _push("rag_error", exc)
            except Exception as exc:
                _logger.error(
                    "RAG stream error (mode=%s, type=%s, elapsed_ms=%.0f)",
                    chat_label,
                    type(exc).__name__,
                    (time.monotonic() - t_start) * 1000.0,
                )
                _push("error", exc)
            finally:
                if iterator is not None:
                    close_fn = getattr(iterator, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
                # Exactly-once finalization guarantees partial text is saved on
                # cancel, disconnect, exception, or shutdown.
                finalize_once(
                    content="".join(assistant_parts),
                    answer_source=saved_source,
                    verification_status="incomplete",
                    citations=saved_citations,
                    warnings=_build_warnings_dict(
                        saved_retrieval_warnings,
                        saved_degraded,
                        saved_failed_sources,
                        saved_v_warnings,
                    ),
                )
                _push("end", None)

        worker = threading.Thread(
            target=_worker,
            name="knowgrid-rag-stream",
            daemon=True,
        )
        worker.start()

        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    yield _format_sse(
                        "done",
                        {"status": "stopped", "verification_status": "incomplete"},
                    )
                    return
                try:
                    kind, value = await asyncio.wait_for(queue.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    continue
                if kind == "item":
                    event_name, event_payload = value
                    yield _format_sse(event_name, event_payload)
                    if event_name == "done":
                        return
                elif kind == "rag_error":
                    yield _format_sse(
                        "done",
                        {
                            "status": "error",
                            "verification_status": "incomplete",
                            "message": value.message,
                        },
                    )
                    return
                elif kind == "error":
                    yield _format_sse(
                        "done",
                        {
                            "status": "error",
                            "verification_status": "incomplete",
                            "message": f"Generation failed ({type(value).__name__}).",
                        },
                    )
                    return
                elif kind == "end":
                    return
        finally:
            cancel_event.set()
            try:
                await asyncio.to_thread(worker.join, 5.0)
            except asyncio.CancelledError:
                worker.join(timeout=1.0)

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
