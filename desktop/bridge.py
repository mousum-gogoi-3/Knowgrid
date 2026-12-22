"""PySide6 QObject bridge for Knowgrid desktop shell & read-only library (Step 12C1B).

Boundary rules:
- Zero imports from ``backend.*``.
- Never exposes authentication tokens, secrets, or filesystem paths to QML.
- Marshals background callbacks and HTTP results onto the Qt thread via
  ``Qt.QueuedConnection``.
- Prevents overlapping refresh calls and preserves last good document data on
  transient refresh failures.
"""

from __future__ import annotations

import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QObject, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QGuiApplication

from desktop.api_client import (
    MAX_UPLOAD_FILE_BYTES,
    SUPPORTED_UPLOAD_EXTENSIONS,
    ApiClientError,
    BackendApiClient,
    StreamCancelHandle,
    redact_text,
)
from desktop.backend_process import BackendProcess, BackendState

INDEX_STATUS_UNKNOWN = "unknown"
INDEX_STATUS_IN_SYNC = "in_sync"
INDEX_STATUS_OUT_OF_SYNC = "out_of_sync"
INDEX_STATUS_UNAVAILABLE = "unavailable"


def _sanitize_document(raw: Any) -> dict[str, Any] | None:
    """Keep only safe, user-facing document metadata fields for QML display."""
    if not isinstance(raw, dict):
        return None
    err_msg = raw.get("error_message")
    return {
        "id": str(raw.get("id", "")),
        "original_filename": str(raw.get("original_filename", "unnamed")),
        "file_type": str(raw.get("file_type", "")),
        "file_size_bytes": int(raw.get("file_size_bytes") or 0),
        "status": str(raw.get("status", "unknown")),
        "chunk_count": int(raw.get("chunk_count") or 0),
        "extraction_method": str(raw.get("extraction_method") or ""),
        "error_message": redact_text(str(err_msg)) if err_msg else "",
        "replaces_doc_id": str(raw.get("replaces_doc_id") or ""),
        "updated_at": str(raw.get("updated_at") or ""),
    }


def _map_index_status(payload: dict[str, Any]) -> str:
    if not payload.get("available"):
        return INDEX_STATUS_UNAVAILABLE
    in_sync = payload.get("in_sync")
    if in_sync is True:
        return INDEX_STATUS_IN_SYNC
    if in_sync is False:
        return INDEX_STATUS_OUT_OF_SYNC
    return INDEX_STATUS_UNKNOWN


def _sanitize_citation(raw: Any) -> dict[str, Any] | None:
    """Keep only safe, user-facing citation fields (no internal paths)."""
    if not isinstance(raw, dict):
        return None
    page = raw.get("page_number")
    section = raw.get("section_title")
    return {
        "index": int(raw.get("index") or 0),
        "document_id": str(raw.get("document_id") or ""),
        "chunk_id": str(raw.get("chunk_id") or ""),
        "filename": str(raw.get("filename") or "unknown"),
        "page_number": int(page) if isinstance(page, int) and not isinstance(page, bool) else None,
        "section_title": redact_text(str(section)) if section else "",
        "snippet": redact_text(str(raw.get("snippet") or "")),
    }


def _sanitize_search_result(raw: Any) -> dict[str, Any] | None:
    """Keep only safe, user-facing hybrid search result fields."""
    if not isinstance(raw, dict):
        return None
    page = raw.get("page_number")
    section = raw.get("section_title")
    v_rank = raw.get("vector_rank")
    b_rank = raw.get("bm25_rank")
    rrf = raw.get("rrf_score")
    rerank = raw.get("rerank_score")
    return {
        "chunk_id": str(raw.get("chunk_id") or ""),
        "document_id": str(raw.get("document_id") or ""),
        "filename": str(raw.get("filename") or "unknown"),
        "page_number": int(page) if isinstance(page, int) and not isinstance(page, bool) else None,
        "section_title": redact_text(str(section)) if section else "",
        "text": redact_text(str(raw.get("text") or "")),
        "vector_rank": int(v_rank) if isinstance(v_rank, int) and not isinstance(v_rank, bool) else None,
        "bm25_rank": int(b_rank) if isinstance(b_rank, int) and not isinstance(b_rank, bool) else None,
        "rrf_score": float(rrf) if isinstance(rrf, (int, float)) and not isinstance(rrf, bool) else None,
        "rerank_score": float(rerank) if isinstance(rerank, (int, float)) and not isinstance(rerank, bool) else None,
    }


def _sanitize_chat(raw: Any) -> dict[str, Any] | None:
    """Keep only safe, user-facing conversation metadata fields."""
    if not isinstance(raw, dict) or not raw.get("id"):
        return None
    return {
        "id": str(raw["id"]),
        "title": redact_text(str(raw.get("title") or "New Chat")),
        "created_at": str(raw.get("created_at") or ""),
        "updated_at": str(raw.get("updated_at") or ""),
        "message_count": int(raw.get("message_count") or 0),
    }


def _sanitize_chat_message(raw: Any) -> dict[str, Any] | None:
    """Keep only safe, user-facing persisted message fields."""
    if not isinstance(raw, dict) or not raw.get("id"):
        return None
    raw_cites = raw.get("citations") or []
    sanitized_cites = [
        c for c in (_sanitize_citation(item) for item in raw_cites) if c is not None
    ] if isinstance(raw_cites, list) else []
    raw_warnings = raw.get("warnings") if isinstance(raw.get("warnings"), dict) else {}
    v_warnings = [
        redact_text(str(w))
        for w in (raw_warnings.get("verification") or [])
        if w
    ] if isinstance(raw_warnings.get("verification"), list) else []
    return {
        "id": str(raw["id"]),
        "chat_id": str(raw.get("chat_id") or ""),
        "role": str(raw.get("role") or ""),
        "content": str(raw.get("content") or ""),
        "answer_source": str(raw["answer_source"]) if raw.get("answer_source") else "",
        "verification_status": (
            str(raw["verification_status"]) if raw.get("verification_status") else ""
        ),
        "citations": sanitized_cites,
        "retrieval_warning": redact_text(str(raw_warnings.get("retrieval") or "")),
        "verification_warnings": v_warnings,
        "created_at": str(raw.get("created_at") or ""),
    }


def _derive_local_chat_title(query: str, max_length: int = 60) -> str:
    cleaned = " ".join((query or "").split())
    if not cleaned:
        return "New Chat"
    if len(cleaned) <= max_length:
        return cleaned
    cut = cleaned[: max(1, max_length - 1)]
    sp = cut.rfind(" ")
    if sp > 0:
        cut = cut[:sp]
    return cut.rstrip(" ,.;:-") + "…"


class AppBridge(QObject):
    """QObject exposing backend lifecycle state and read-only Source Library state."""

    # Existing Step 12B1 signals
    backendStateChanged = Signal(str)
    connectedChanged = Signal(bool)
    statusMessageChanged = Signal(str)
    errorMessageChanged = Signal(str)
    backendPortChanged = Signal(int)

    # Approved Step 12C1A/12C1B signals
    databaseReadyChanged = Signal(bool)
    indexStatusChanged = Signal(str)
    documentsChanged = Signal()
    fileCountChanged = Signal(int)
    maxFilesChanged = Signal(int)
    storageUsedBytesChanged = Signal(float)
    storageLimitBytesChanged = Signal(float)
    storageRemainingBytesChanged = Signal(float)
    libraryLoadingChanged = Signal(bool)
    libraryErrorChanged = Signal(str)
    lastRefreshedAtChanged = Signal(str)

    # Approved Step 12C2A/12C2B Chat/RAG signals
    chatStreamingChanged = Signal(bool)
    chatAnswerChanged = Signal(str)
    chatCitationsChanged = Signal()
    chatVerificationStatusChanged = Signal(str)
    chatVerificationWarningsChanged = Signal()
    chatRetrievalWarningChanged = Signal(str)
    chatErrorChanged = Signal(str)
    chatIncompleteChanged = Signal(bool)

    # Approved Step 12C3A/12C3B upload signals
    uploadingChanged = Signal(bool)
    uploadErrorChanged = Signal(str)
    uploadStatusChanged = Signal(str)

    # Approved Step 12C4A/12C4B document management signals
    managingDocumentChanged = Signal(bool)
    rebuildingIndexesChanged = Signal(bool)
    manageStatusChanged = Signal(str)
    manageErrorChanged = Signal(str)

    # Approved Step 12C5A/12C5B search signals (separate from Chat/RAG)
    searchingChanged = Signal(bool)
    searchResultsChanged = Signal()
    searchStatusChanged = Signal(str)
    searchWarningChanged = Signal(str)
    searchErrorChanged = Signal(str)
    searchScoreNoteChanged = Signal(str)

    # Step 14D-F conversation history signals (no QML UI changes in Stage F)
    chatsChanged = Signal()
    activeChatIdChanged = Signal(str)
    chatMessagesChanged = Signal()
    chatsLoadingChanged = Signal(bool)
    chatsErrorChanged = Signal(str)
    chatHistoryWarningChanged = Signal(str)
    activeUserMessageIdChanged = Signal(str)
    activeAssistantMessageIdChanged = Signal(str)

    # Internal signals ensuring thread-safe updates onto the Qt thread.
    _stateUpdateRequested = Signal(str, str, int)
    _systemStatusUpdated = Signal(bool, str)
    _libraryUpdateRequested = Signal(object)
    _chatEventReceived = Signal(int, str, object)
    _uploadFinished = Signal(int, object)
    _manageFinished = Signal(int, str, object)
    _searchFinished = Signal(int, object)
    _chatsListFinished = Signal(int, object)
    _chatListRefreshRequested = Signal()
    _activeMessagesFinished = Signal(int, str, object)
    _openChatFinished = Signal(int, object)
    _chatActionFinished = Signal(int, str, object)

    def __init__(
        self,
        backend_process: BackendProcess | None = None,
        api_client: BackendApiClient | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._api_client = api_client or (
            backend_process.api_client if backend_process is not None else BackendApiClient()
        )
        # Existing lifecycle state
        self._backend_state: str = BackendState.STOPPED
        self._status_message: str = "Backend stopped."
        self._error_message: str = ""
        self._backend_port: int = 0

        # Read-only status & Source Library state
        self._database_ready: bool = False
        self._index_status: str = INDEX_STATUS_UNKNOWN
        self._documents: list[dict[str, Any]] = []
        self._file_count: int = 0
        self._max_files: int = 500
        self._storage_used_bytes: float = 0.0
        self._storage_limit_bytes: float = 1024.0 * 1024.0 * 1024.0
        self._storage_remaining_bytes: float = 1024.0 * 1024.0 * 1024.0
        self._library_loading: bool = False
        self._library_error: str = ""
        self._last_refreshed_at: str = ""

        # Single-active-session Chat/RAG state (Step 12C2B)
        self._chat_streaming: bool = False
        self._chat_answer: str = ""
        self._chat_citations: list[dict[str, Any]] = []
        self._chat_verification_status: str = "none"
        self._chat_verification_warnings: list[str] = []
        self._chat_retrieval_warning: str = ""
        self._chat_error: str = ""
        self._chat_incomplete: bool = False

        # Single-file upload state (Step 12C3B)
        self._uploading: bool = False
        self._upload_error: str = ""
        self._upload_status: str = ""

        # Document management state (Step 12C4B)
        self._managing_document: bool = False
        self._rebuilding_indexes: bool = False
        self._manage_status: str = ""
        self._manage_error: str = ""

        # Search state (Step 12C5B — strictly separate from Chat/RAG)
        self._searching: bool = False
        self._search_results: list[dict[str, Any]] = []
        self._search_status: str = ""
        self._search_warning: str = ""
        self._search_error: str = ""
        self._search_score_note: str = ""

        # Step 14D-F conversation history state
        self._chats: list[dict[str, Any]] = []
        self._active_chat_id: str = ""
        self._chat_messages: list[dict[str, Any]] = []
        self._chats_loading: bool = False
        self._chats_error: str = ""
        self._chat_history_warning: str = ""
        self._active_user_message_id: str = ""
        self._active_assistant_message_id: str = ""
        self._pending_query_text: str = ""
        self._pending_client_request_id: str = ""
        self._pending_retryable_error: bool = False
        self._saw_meta_for_pending: bool = False
        self._last_chat_worker: threading.Thread | None = None
        self._chats_lock = threading.Lock()
        self._chats_refresh_in_flight: bool = False
        self._chats_refresh_pending: bool = False
        self._chats_request_id: int = 0
        self._active_messages_request_id: int = 0
        self._open_chat_request_id: int = 0
        self._chat_action_request_id: int = 0

        # Concurrency & non-overlapping refresh guards
        self._action_lock = threading.Lock()
        self._action_threads: list[threading.Thread] = []
        self._refresh_lock = threading.Lock()
        self._status_refresh_in_flight: bool = False
        self._library_refresh_in_flight: bool = False
        self._chat_lock = threading.Lock()
        self._chat_in_flight: bool = False
        self._chat_request_id: int = 0
        self._chat_cancel_handle = StreamCancelHandle()
        self._chat_cancel_event = self._chat_cancel_handle.event
        self._upload_lock = threading.Lock()
        self._upload_in_flight: bool = False
        self._upload_request_id: int = 0
        self._manage_lock = threading.Lock()
        self._manage_in_flight: bool = False
        self._manage_request_id: int = 0
        self._rebuild_lock = threading.Lock()
        self._rebuild_in_flight: bool = False
        self._rebuild_request_id: int = 0
        self._search_lock = threading.Lock()
        self._search_in_flight: bool = False
        self._search_request_id: int = 0

        self._stateUpdateRequested.connect(
            self._apply_state_update, Qt.ConnectionType.QueuedConnection
        )
        self._systemStatusUpdated.connect(
            self._apply_system_status, Qt.ConnectionType.QueuedConnection
        )
        self._libraryUpdateRequested.connect(
            self._apply_library_update, Qt.ConnectionType.QueuedConnection
        )
        self._chatEventReceived.connect(
            self._apply_chat_event, Qt.ConnectionType.QueuedConnection
        )
        self._uploadFinished.connect(
            self._apply_upload_result, Qt.ConnectionType.QueuedConnection
        )
        self._manageFinished.connect(
            self._apply_manage_result, Qt.ConnectionType.QueuedConnection
        )
        self._searchFinished.connect(
            self._apply_search_result, Qt.ConnectionType.QueuedConnection
        )
        self._chatsListFinished.connect(
            self._apply_chats_list, Qt.ConnectionType.QueuedConnection
        )
        self._chatListRefreshRequested.connect(
            self.refreshChats, Qt.ConnectionType.QueuedConnection
        )
        self._activeMessagesFinished.connect(
            self._apply_active_chat_messages, Qt.ConnectionType.QueuedConnection
        )
        self._openChatFinished.connect(
            self._apply_open_chat, Qt.ConnectionType.QueuedConnection
        )
        self._chatActionFinished.connect(
            self._apply_chat_action, Qt.ConnectionType.QueuedConnection
        )

        self._backend_process = backend_process or BackendProcess(
            api_client=self._api_client,
            on_state_change=self._on_backend_state_change,
        )
        if backend_process is not None and backend_process._on_state_change is None:
            backend_process._on_state_change = self._on_backend_state_change

    # ---- Existing Step 12B1 Qt Properties (no token exposure) ----

    @Property(str, notify=backendStateChanged)
    def backendState(self) -> str:
        return self._backend_state

    @Property(bool, notify=connectedChanged)
    def connected(self) -> bool:
        return self._backend_state == BackendState.RUNNING

    @Property(str, notify=statusMessageChanged)
    def statusMessage(self) -> str:
        return self._status_message

    @Property(str, notify=errorMessageChanged)
    def errorMessage(self) -> str:
        return self._error_message

    @Property(int, notify=backendPortChanged)
    def backendPort(self) -> int:
        return self._backend_port

    # ---- Approved Step 12C1A/12C1B Read-Only Qt Properties ----

    @Property(bool, notify=databaseReadyChanged)
    def databaseReady(self) -> bool:
        return self._database_ready

    @Property(str, notify=indexStatusChanged)
    def indexStatus(self) -> str:
        return self._index_status

    @Property("QVariantList", notify=documentsChanged)
    def documents(self) -> list[dict[str, Any]]:
        return list(self._documents)

    @Property(int, notify=fileCountChanged)
    def fileCount(self) -> int:
        return self._file_count

    @Property(int, notify=maxFilesChanged)
    def maxFiles(self) -> int:
        return self._max_files

    @Property(float, notify=storageUsedBytesChanged)
    def storageUsedBytes(self) -> float:
        return self._storage_used_bytes

    @Property(float, notify=storageLimitBytesChanged)
    def storageLimitBytes(self) -> float:
        return self._storage_limit_bytes

    @Property(float, notify=storageRemainingBytesChanged)
    def storageRemainingBytes(self) -> float:
        return self._storage_remaining_bytes

    @Property(bool, notify=libraryLoadingChanged)
    def libraryLoading(self) -> bool:
        return self._library_loading

    @Property(str, notify=libraryErrorChanged)
    def libraryError(self) -> str:
        return self._library_error

    @Property(str, notify=lastRefreshedAtChanged)
    def lastRefreshedAt(self) -> str:
        return self._last_refreshed_at

    # ---- Approved Step 12C2A/12C2B Chat/RAG Qt Properties ----

    @Property(bool, notify=chatStreamingChanged)
    def chatStreaming(self) -> bool:
        return self._chat_streaming

    @Property(str, notify=chatAnswerChanged)
    def chatAnswer(self) -> str:
        return self._chat_answer

    @Property("QVariantList", notify=chatCitationsChanged)
    def chatCitations(self) -> list[dict[str, Any]]:
        return list(self._chat_citations)

    @Property(str, notify=chatVerificationStatusChanged)
    def chatVerificationStatus(self) -> str:
        return self._chat_verification_status

    @Property("QVariantList", notify=chatVerificationWarningsChanged)
    def chatVerificationWarnings(self) -> list[str]:
        return list(self._chat_verification_warnings)

    @Property(str, notify=chatRetrievalWarningChanged)
    def chatRetrievalWarning(self) -> str:
        return self._chat_retrieval_warning

    @Property(str, notify=chatErrorChanged)
    def chatError(self) -> str:
        return self._chat_error

    @Property(bool, notify=chatIncompleteChanged)
    def chatIncomplete(self) -> bool:
        return self._chat_incomplete

    # ---- Approved Step 12C3A/12C3B Upload Qt Properties ----

    @Property(bool, notify=uploadingChanged)
    def uploading(self) -> bool:
        return self._uploading

    @Property(str, notify=uploadErrorChanged)
    def uploadError(self) -> str:
        return self._upload_error

    @Property(str, notify=uploadStatusChanged)
    def uploadStatus(self) -> str:
        return self._upload_status

    # ---- Approved Step 12C4A/12C4B Document Management Qt Properties ----

    @Property(bool, notify=managingDocumentChanged)
    def managingDocument(self) -> bool:
        return self._managing_document

    @Property(bool, notify=rebuildingIndexesChanged)
    def rebuildingIndexes(self) -> bool:
        return self._rebuilding_indexes

    @Property(str, notify=manageStatusChanged)
    def manageStatus(self) -> str:
        return self._manage_status

    @Property(str, notify=manageErrorChanged)
    def manageError(self) -> str:
        return self._manage_error

    # ---- Approved Step 12C5A/12C5B Search Qt Properties ----

    @Property(bool, notify=searchingChanged)
    def searching(self) -> bool:
        return self._searching

    @Property("QVariantList", notify=searchResultsChanged)
    def searchResults(self) -> list[dict[str, Any]]:
        return list(self._search_results)

    @Property(str, notify=searchStatusChanged)
    def searchStatus(self) -> str:
        return self._search_status

    @Property(str, notify=searchWarningChanged)
    def searchWarning(self) -> str:
        return self._search_warning

    @Property(str, notify=searchErrorChanged)
    def searchError(self) -> str:
        return self._search_error

    @Property(str, notify=searchScoreNoteChanged)
    def searchScoreNote(self) -> str:
        return self._search_score_note

    # ---- Step 14D-F Conversation History Qt Properties ----

    @Property("QVariantList", notify=chatsChanged)
    def chats(self) -> list[dict[str, Any]]:
        return list(self._chats)

    @Property(str, notify=activeChatIdChanged)
    def activeChatId(self) -> str:
        return self._active_chat_id

    @Property("QVariantList", notify=chatMessagesChanged)
    def chatMessages(self) -> list[dict[str, Any]]:
        return list(self._chat_messages)

    @Property(bool, notify=chatsLoadingChanged)
    def chatsLoading(self) -> bool:
        return self._chats_loading

    @Property(str, notify=chatsErrorChanged)
    def chatsError(self) -> str:
        return self._chats_error

    @Property(str, notify=chatHistoryWarningChanged)
    def chatHistoryWarning(self) -> str:
        return self._chat_history_warning

    @Property(str, notify=activeUserMessageIdChanged)
    def activeUserMessageId(self) -> str:
        return self._active_user_message_id

    @Property(str, notify=activeAssistantMessageIdChanged)
    def activeAssistantMessageId(self) -> str:
        return self._active_assistant_message_id

    # ---- Internal thread-safe state marshalling ----

    def _on_backend_state_change(self, state: str, message: str) -> None:
        safe_msg = redact_text(message)
        port = self._backend_process.port or 0
        self._stateUpdateRequested.emit(state, safe_msg, port)

    @Slot(str, str, int)
    def _apply_state_update(self, state: str, message: str, port: int) -> None:
        was_connected = self.connected
        safe_msg = redact_text(message)

        if state != self._backend_state:
            self._backend_state = state
            self.backendStateChanged.emit(state)

        now_connected = self.connected
        if now_connected != was_connected:
            self.connectedChanged.emit(now_connected)

        if port != self._backend_port:
            self._backend_port = port
            self.backendPortChanged.emit(port)

        if safe_msg != self._status_message:
            self._status_message = safe_msg
            self.statusMessageChanged.emit(safe_msg)

        new_error = safe_msg if state == BackendState.ERROR else ""
        if new_error != self._error_message:
            self._error_message = new_error
            self.errorMessageChanged.emit(new_error)

        if not was_connected and now_connected:
            self.refreshSystemStatus()
        elif was_connected and not now_connected:
            self._set_database_ready(False)
            self._set_index_status(INDEX_STATUS_UNKNOWN)
            with self._chat_lock:
                cancel_handle = self._chat_cancel_handle
                was_streaming = self._chat_streaming
                self._chat_request_id += 1
            cancel_handle.cancel()
            if was_streaming:
                self._set_chat_streaming(False)
                if self._chat_answer:
                    self._set_chat_incomplete(True)
                    self._set_chat_verification_status("incomplete")
                self._set_chat_error("Connection to local backend lost.")
            with self._upload_lock:
                was_uploading = self._upload_in_flight
                self._upload_request_id += 1
                self._upload_in_flight = False
            if was_uploading:
                self._set_uploading(False)
                self._set_upload_status("")
                self._set_upload_error("Connection to local backend lost during upload.")
            with self._manage_lock:
                was_managing = self._manage_in_flight
                self._manage_request_id += 1
                self._manage_in_flight = False
            if was_managing:
                self._set_managing_document(False)
                self._set_manage_status("")
                self._set_manage_error("Connection to local backend lost during document operation.")
            with self._rebuild_lock:
                was_rebuilding = self._rebuild_in_flight
                self._rebuild_request_id += 1
                self._rebuild_in_flight = False
            if was_rebuilding:
                self._set_rebuilding_indexes(False)
                self._set_manage_status("")
                self._set_manage_error("Connection to local backend lost during index rebuild.")
            with self._search_lock:
                was_searching = self._search_in_flight
                self._search_request_id += 1
                self._search_in_flight = False
            if was_searching:
                self._set_searching(False)
                self._set_search_error("Connection to local backend lost during search.")

    def _set_database_ready(self, ready: bool) -> None:
        val = bool(ready)
        if val != self._database_ready:
            self._database_ready = val
            self.databaseReadyChanged.emit(val)

    def _set_index_status(self, status: str) -> None:
        if status != self._index_status:
            self._index_status = status
            self.indexStatusChanged.emit(status)

    def _set_library_loading(self, loading: bool) -> None:
        val = bool(loading)
        if val != self._library_loading:
            self._library_loading = val
            self.libraryLoadingChanged.emit(val)

    def _set_library_error(self, message: str) -> None:
        safe = redact_text(message)
        if safe != self._library_error:
            self._library_error = safe
            self.libraryErrorChanged.emit(safe)

    def _set_chat_streaming(self, streaming: bool) -> None:
        val = bool(streaming)
        if val != self._chat_streaming:
            self._chat_streaming = val
            self.chatStreamingChanged.emit(val)

    def _set_chat_answer(self, text: str) -> None:
        if text != self._chat_answer:
            self._chat_answer = text
            self.chatAnswerChanged.emit(text)

    def _set_chat_verification_status(self, status: str) -> None:
        if status != self._chat_verification_status:
            self._chat_verification_status = status
            self.chatVerificationStatusChanged.emit(status)

    def _set_chat_retrieval_warning(self, warning: str) -> None:
        safe = redact_text(warning)
        if safe != self._chat_retrieval_warning:
            self._chat_retrieval_warning = safe
            self.chatRetrievalWarningChanged.emit(safe)

    def _set_chat_error(self, message: str) -> None:
        safe = redact_text(message)
        if safe != self._chat_error:
            self._chat_error = safe
            self.chatErrorChanged.emit(safe)

    def _set_chat_incomplete(self, incomplete: bool) -> None:
        val = bool(incomplete)
        if val != self._chat_incomplete:
            self._chat_incomplete = val
            self.chatIncompleteChanged.emit(val)

    def _set_uploading(self, uploading: bool) -> None:
        val = bool(uploading)
        if val != self._uploading:
            self._uploading = val
            self.uploadingChanged.emit(val)

    def _set_upload_error(self, message: str) -> None:
        safe = redact_text(message)
        if safe != self._upload_error:
            self._upload_error = safe
            self.uploadErrorChanged.emit(safe)

    def _set_upload_status(self, message: str) -> None:
        safe = redact_text(message)
        if safe != self._upload_status:
            self._upload_status = safe
            self.uploadStatusChanged.emit(safe)

    @Slot(int, object)
    def _apply_upload_result(self, req_id: int, result: object) -> None:
        with self._upload_lock:
            if req_id != self._upload_request_id:
                return
            self._upload_in_flight = False

        self._set_uploading(False)
        if not isinstance(result, dict):
            self._set_upload_status("")
            self._set_upload_error("Unexpected upload result.")
            return

        if not result.get("ok"):
            self._set_upload_status("")
            self._set_upload_error(str(result.get("error") or "Upload failed."))
            return

        filename = str(result.get("filename") or "document")
        doc_status = str(result.get("status") or "pending")
        self._set_upload_error("")
        self._set_upload_status(f"Uploaded {filename} ({doc_status}) — awaiting processing.")
        self.refreshLibrary()

    def _set_managing_document(self, managing: bool) -> None:
        val = bool(managing)
        if val != self._managing_document:
            self._managing_document = val
            self.managingDocumentChanged.emit(val)

    def _set_rebuilding_indexes(self, rebuilding: bool) -> None:
        val = bool(rebuilding)
        if val != self._rebuilding_indexes:
            self._rebuilding_indexes = val
            self.rebuildingIndexesChanged.emit(val)

    def _set_manage_status(self, message: str) -> None:
        safe = redact_text(message)
        if safe != self._manage_status:
            self._manage_status = safe
            self.manageStatusChanged.emit(safe)

    def _set_manage_error(self, message: str) -> None:
        safe = redact_text(message)
        if safe != self._manage_error:
            self._manage_error = safe
            self.manageErrorChanged.emit(safe)

    def _set_searching(self, searching: bool) -> None:
        val = bool(searching)
        if val != self._searching:
            self._searching = val
            self.searchingChanged.emit(val)

    def _set_search_status(self, status: str) -> None:
        if status != self._search_status:
            self._search_status = status
            self.searchStatusChanged.emit(status)

    def _set_search_warning(self, warning: str) -> None:
        safe = redact_text(warning)
        if safe != self._search_warning:
            self._search_warning = safe
            self.searchWarningChanged.emit(safe)

    def _set_search_error(self, message: str) -> None:
        safe = redact_text(message)
        if safe != self._search_error:
            self._search_error = safe
            self.searchErrorChanged.emit(safe)

    def _set_search_score_note(self, note: str) -> None:
        if note != self._search_score_note:
            self._search_score_note = note
            self.searchScoreNoteChanged.emit(note)

    @Slot(int, object)
    def _apply_search_result(self, req_id: int, result: object) -> None:
        with self._search_lock:
            if req_id != self._search_request_id:
                return
            self._search_in_flight = False

        self._set_searching(False)
        if not isinstance(result, dict):
            self._set_search_error("Unexpected search result.")
            return

        if not result.get("ok"):
            self._set_search_warning("")
            self._set_search_status("")
            self._search_results = []
            self.searchResultsChanged.emit()
            self._set_search_error(str(result.get("error") or "Search failed."))
            return

        self._set_search_error("")
        self._search_results = list(result.get("results") or [])
        self.searchResultsChanged.emit()
        self._set_search_status(str(result.get("status") or "ok"))
        self._set_search_warning(str(result.get("warning") or ""))
        self._set_search_score_note(str(result.get("score_note") or ""))

    @Slot(int, str, object)
    def _apply_manage_result(self, req_id: int, op_kind: str, result: object) -> None:
        if op_kind == "rebuild":
            with self._rebuild_lock:
                if req_id != self._rebuild_request_id:
                    return
                self._rebuild_in_flight = False
            self._set_rebuilding_indexes(False)
        else:
            with self._manage_lock:
                if req_id != self._manage_request_id:
                    return
                self._manage_in_flight = False
            self._set_managing_document(False)

        if not isinstance(result, dict):
            self._set_manage_status("")
            self._set_manage_error("Unexpected operation result.")
            return

        if not result.get("ok"):
            self._set_manage_status("")
            self._set_manage_error(str(result.get("error") or "Operation failed."))
            return

        if op_kind == "delete":
            cleanup_pending = bool(result.get("cleanup_pending"))
            self._set_manage_error("")
            if cleanup_pending:
                self._set_manage_status(
                    "Deleted from library, but index/file cleanup is pending (will reconcile on next restart)."
                )
            else:
                self._set_manage_status("Document deleted from Source Library.")
            self.refreshLibrary()
            return

        if op_kind == "replace":
            filename = str(result.get("filename") or "replacement")
            doc_status = str(result.get("status") or "pending")
            self._set_manage_error("")
            self._set_manage_status(
                f"Replacement staged ({filename}, {doc_status}) — old version remains active until processing finishes."
            )
            self.refreshLibrary()
            return

        if op_kind == "rebuild":
            if not result.get("available"):
                self._set_manage_status("")
                self._set_manage_error(
                    "Index rebuild unavailable: indexing or embedding service is not configured."
                )
                self._set_index_status(INDEX_STATUS_UNAVAILABLE)
                return
            indexed_docs = int(result.get("indexed_docs") or 0)
            total_chunks = int(result.get("total_chunks") or 0)
            missing = result.get("missing_chunk_files") or []
            failed = result.get("failed_docs") or []
            self._set_manage_error("")
            if missing or failed:
                self._set_manage_status(
                    f"Rebuilt indexes ({indexed_docs} docs, {total_chunks} chunks) with issues: "
                    f"{len(missing)} missing chunk file(s), {len(failed)} failed doc(s)."
                )
            else:
                self._set_manage_status(
                    f"Indexes rebuilt ({indexed_docs} docs, {total_chunks} chunks)."
                )
            self.refreshSystemStatus()
            self.refreshLibrary()

    @Slot(int, str, object)
    def _apply_chat_event(self, req_id: int, event_name: str, payload: object) -> None:
        with self._chat_lock:
            if req_id != self._chat_request_id:
                return
        if not isinstance(payload, dict):
            return

        if event_name == "meta":
            self._saw_meta_for_pending = True
            ev_chat_id = str(payload.get("chat_id") or "")
            if ev_chat_id:
                if self._active_chat_id and ev_chat_id != self._active_chat_id:
                    return
                self._set_active_chat_id(ev_chat_id)
            ev_user_id = str(payload.get("user_message_id") or "")
            if ev_user_id:
                self._set_active_user_message_id(ev_user_id)
            ev_asst_id = str(payload.get("assistant_message_id") or "")
            if ev_asst_id:
                self._set_active_assistant_message_id(ev_asst_id)
            raw_citations = payload.get("citations") or []
            sanitized = [c for c in (_sanitize_citation(item) for item in raw_citations) if c is not None]
            self._chat_citations = sanitized
            self.chatCitationsChanged.emit()

            warnings: list[str] = []
            if payload.get("degraded"):
                failed = payload.get("failed_sources") or []
                if failed:
                    warnings.append(f"Degraded retrieval (unavailable: {', '.join(str(x) for x in failed)}).")
                else:
                    warnings.append("Degraded retrieval results.")
            for w in payload.get("warnings") or []:
                if w:
                    warnings.append(redact_text(str(w)))
            if payload.get("answer_source_hint") == "pretrained":
                warnings.append("No matching documents found; answer uses pretrained knowledge.")
            self._set_chat_retrieval_warning(" ".join(warnings))
            self._set_chat_verification_status("unverified")
            return

        if event_name == "token":
            delta = payload.get("delta")
            if delta:
                self._set_chat_answer(self._chat_answer + str(delta))
            return

        if event_name == "verification":
            status = str(payload.get("status") or "unverified")
            self._set_chat_verification_status(status)
            v_warnings = [redact_text(str(w)) for w in (payload.get("warnings") or []) if w]
            invalid_cites = payload.get("invalid_citations") or []
            if invalid_cites:
                v_warnings.append(
                    f"Invalid citations detected: {', '.join(str(c) for c in invalid_cites)}."
                )
            self._chat_verification_warnings = v_warnings
            self.chatVerificationWarningsChanged.emit()
            return

        if event_name == "done":
            done_status = str(payload.get("status") or "error")
            v_status = str(payload.get("verification_status") or "unverified")
            msg = str(payload.get("message") or "")
            ev_asst_id = str(payload.get("assistant_message_id") or "")
            if ev_asst_id:
                self._set_active_assistant_message_id(ev_asst_id)
            hist_warn = str(payload.get("history_warning") or "")
            if hist_warn:
                self._set_chat_history_warning(hist_warn)
            self._set_chat_streaming(False)
            if done_status == "complete":
                self._pending_query_text = ""
                self._pending_client_request_id = ""
                self._pending_retryable_error = False
                self._saw_meta_for_pending = False
                self._set_chat_incomplete(False)
                if not self._chat_answer.strip():
                    # Issue 5: Never silently present an empty answer as successful.
                    self._set_chat_verification_status("unverified")
                    self._set_chat_error(
                        "No answer text was returned. Please try submitting your question again."
                    )
                else:
                    self._set_chat_verification_status(v_status)
                    self._set_chat_error("")
                self._sync_history_after_turn()
            elif done_status == "stopped":
                self._pending_query_text = ""
                self._pending_client_request_id = ""
                self._pending_retryable_error = False
                self._saw_meta_for_pending = False
                if self._chat_answer:
                    self._set_chat_incomplete(True)
                    self._set_chat_verification_status("incomplete")
                else:
                    self._set_chat_incomplete(False)
                    self._set_chat_verification_status("unverified")
                self._set_chat_error("")
                self._sync_history_after_turn()
            else:
                retryable = bool(payload.get("retryable_error", False))
                if not (retryable and not self._saw_meta_for_pending):
                    # Issue 1: Clear pending request ID after definitive failures
                    # (409/400/500/503 or post-meta errors) so intentional repeats succeed.
                    self._pending_query_text = ""
                    self._pending_client_request_id = ""
                    self._pending_retryable_error = False
                    self._saw_meta_for_pending = False
                else:
                    self._pending_retryable_error = True
                if self._chat_answer:
                    self._set_chat_incomplete(True)
                    self._set_chat_verification_status("incomplete")
                else:
                    self._set_chat_incomplete(False)
                    self._set_chat_verification_status("unverified")
                self._set_chat_error(msg or "Generation interrupted before completion.")
                self._sync_history_after_turn()

    @Slot(bool, str)
    def _apply_system_status(self, db_ready: bool, index_status: str) -> None:
        self._set_database_ready(db_ready)
        self._set_index_status(index_status)

    @Slot(object)
    def _apply_library_update(self, result: object) -> None:
        self._set_library_loading(False)
        if not isinstance(result, dict):
            self._set_library_error("Unexpected refresh result.")
            return

        if not result.get("ok"):
            # Preserve previously loaded document rows & quota on transient errors.
            self._set_library_error(str(result.get("error") or "Failed to refresh Source Library."))
            if result.get("index_status") is not None:
                self._set_index_status(str(result["index_status"]))
            return

        docs = result.get("documents", [])
        self._documents = docs
        self.documentsChanged.emit()

        quota = result.get("quota") or {}
        file_count = int(quota.get("file_count", 0))
        max_files = int(quota.get("max_files", 500))
        used_bytes = float(quota.get("total_bytes", 0))
        limit_bytes = float(quota.get("max_bytes", 1024 * 1024 * 1024))
        remaining_bytes = float(quota.get("remaining_bytes", max(0.0, limit_bytes - used_bytes)))

        if file_count != self._file_count:
            self._file_count = file_count
            self.fileCountChanged.emit(file_count)
        if max_files != self._max_files:
            self._max_files = max_files
            self.maxFilesChanged.emit(max_files)
        if used_bytes != self._storage_used_bytes:
            self._storage_used_bytes = used_bytes
            self.storageUsedBytesChanged.emit(used_bytes)
        if limit_bytes != self._storage_limit_bytes:
            self._storage_limit_bytes = limit_bytes
            self.storageLimitBytesChanged.emit(limit_bytes)
        if remaining_bytes != self._storage_remaining_bytes:
            self._storage_remaining_bytes = remaining_bytes
            self.storageRemainingBytesChanged.emit(remaining_bytes)

        if result.get("index_status") is not None:
            self._set_index_status(str(result["index_status"]))

        self._set_library_error("")
        refreshed = str(result.get("refreshed_at") or datetime.now().strftime("%H:%M:%S"))
        if refreshed != self._last_refreshed_at:
            self._last_refreshed_at = refreshed
            self.lastRefreshedAtChanged.emit(refreshed)

    def _run_background(self, target_name: str, fn) -> None:
        def _wrapped() -> None:
            try:
                fn()
            except Exception as exc:
                safe = redact_text(f"Backend operation failed ({type(exc).__name__}).")
                self._stateUpdateRequested.emit(BackendState.ERROR, safe, 0)

        thread = threading.Thread(target=_wrapped, name=target_name, daemon=True)
        with self._action_lock:
            self._action_threads = [t for t in self._action_threads if t.is_alive()]
            self._action_threads.append(thread)
        thread.start()

    # ---- Public Slots ----

    @Slot()
    def startBackend(self) -> None:
        """Start the local FastAPI backend asynchronously."""
        self._run_background("knowgrid-bridge-start", self._backend_process.start)

    @Slot()
    def stopBackend(self) -> None:
        """Stop the local FastAPI backend asynchronously."""
        self._run_background("knowgrid-bridge-stop", self._backend_process.stop)

    @Slot()
    def restartBackend(self) -> None:
        """Restart the local FastAPI backend asynchronously."""
        self._run_background("knowgrid-bridge-restart", self._backend_process.restart)

    @Slot()
    def clearError(self) -> None:
        """Clear the last user-facing error message."""
        if self._error_message:
            self._error_message = ""
            self.errorMessageChanged.emit("")

    @Slot()
    def refreshSystemStatus(self) -> None:
        """Fetch authenticated DB readiness and global index status off UI thread."""
        if not self.connected:
            self._set_database_ready(False)
            self._set_index_status(INDEX_STATUS_UNKNOWN)
            return
        with self._refresh_lock:
            if self._status_refresh_in_flight:
                return
            self._status_refresh_in_flight = True

        def _worker() -> None:
            db_ready = False
            idx_status = INDEX_STATUS_UNKNOWN
            try:
                status_payload = self._api_client.get_status()
                db_ready = status_payload.get("database_ready") is True
            except ApiClientError:
                db_ready = False

            try:
                idx_payload = self._api_client.get_index_status()
                idx_status = _map_index_status(idx_payload)
            except ApiClientError:
                idx_status = INDEX_STATUS_UNAVAILABLE
            finally:
                with self._refresh_lock:
                    self._status_refresh_in_flight = False
            self._systemStatusUpdated.emit(db_ready, idx_status)

        self._run_background("knowgrid-bridge-status-refresh", _worker)

    @Slot()
    def refreshLibrary(self) -> None:
        """Fetch Source Library document list, quota, and index status off UI thread."""
        if not self.connected:
            self._set_library_error("Backend is not connected.")
            return
        with self._refresh_lock:
            if self._library_refresh_in_flight:
                return
            self._library_refresh_in_flight = True

        self._set_library_loading(True)

        def _worker() -> None:
            result: dict[str, Any]
            try:
                docs_payload = self._api_client.list_documents()
                quota_payload = self._api_client.get_quota()
                raw_docs = docs_payload.get("documents", [])
                sanitized = [d for d in (_sanitize_document(item) for item in raw_docs) if d is not None]

                idx_status: str
                try:
                    idx_payload = self._api_client.get_index_status()
                    idx_status = _map_index_status(idx_payload)
                except ApiClientError:
                    idx_status = INDEX_STATUS_UNAVAILABLE

                result = {
                    "ok": True,
                    "documents": sanitized,
                    "quota": quota_payload,
                    "index_status": idx_status,
                    "refreshed_at": datetime.now().strftime("%H:%M:%S"),
                }
            except ApiClientError as exc:
                result = {
                    "ok": False,
                    "error": redact_text(exc.message),
                }
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": redact_text(f"Failed to refresh Source Library ({type(exc).__name__})."),
                }
            finally:
                with self._refresh_lock:
                    self._library_refresh_in_flight = False
            self._libraryUpdateRequested.emit(result)

        self._run_background("knowgrid-bridge-library-refresh", _worker)

    @Slot(str)
    def askQuestion(self, query: str) -> None:
        """Start streaming a grounded RAG answer for ``query`` off the UI thread."""
        cleaned = (query or "").strip()
        if not cleaned:
            self._set_chat_error("Please enter a question.")
            return
        if not self.connected:
            self._set_chat_error("Backend is not connected.")
            return

        with self._chat_lock:
            if self._chat_in_flight:
                return
            self._chat_request_id += 1
            req_id = self._chat_request_id
            cancel_handle = StreamCancelHandle()
            self._chat_cancel_handle = cancel_handle
            cancel_event = cancel_handle.event
            self._chat_cancel_event = cancel_event
            self._chat_in_flight = True
            target_chat_id = self._active_chat_id
            # Reuse client_request_id ONLY when retrying an uncertain network/timeout
            # failure where the server had not yet confirmed receipt (Issue 1 + M-1).
            if (
                self._pending_retryable_error
                and not self._saw_meta_for_pending
                and self._pending_query_text == cleaned
                and self._pending_client_request_id
            ):
                client_req_id = self._pending_client_request_id
            else:
                client_req_id = str(uuid.uuid4())
                self._pending_query_text = cleaned
                self._pending_client_request_id = client_req_id
            self._pending_retryable_error = False
            self._saw_meta_for_pending = False

        self._set_chat_answer("")
        self._chat_citations = []
        self.chatCitationsChanged.emit()
        self._chat_verification_warnings = []
        self.chatVerificationWarningsChanged.emit()
        self._set_chat_retrieval_warning("")
        self._set_chat_history_warning("")
        self._set_active_user_message_id("")
        self._set_active_assistant_message_id("")
        self._set_chat_error("")
        self._set_chat_incomplete(False)
        self._set_chat_verification_status("none")
        self._set_chat_streaming(True)

        def _worker() -> None:
            resolved_chat_id = target_chat_id
            try:
                # Stage D Audit M-1 fix: explicitly create the chat before streaming
                # so a timeout/retry targets the SAME chat_id + client_request_id.
                if (
                    not resolved_chat_id
                    and hasattr(self._api_client, "create_chat")
                    and not cancel_event.is_set()
                ):
                    created = self._api_client.create_chat(
                        title=_derive_local_chat_title(cleaned)
                    )
                    if isinstance(created, dict) and created.get("id"):
                        resolved_chat_id = str(created["id"])
                        with self._chat_lock:
                            if req_id == self._chat_request_id:
                                self._active_chat_id = resolved_chat_id
                        self.activeChatIdChanged.emit(resolved_chat_id)
                        self._chatListRefreshRequested.emit()
                if cancel_event.is_set():
                    return
                try:
                    self._api_client.stream_rag_generate(
                        cleaned,
                        cancel_event=cancel_event,
                        cancel_handle=cancel_handle,
                        chat_id=resolved_chat_id or None,
                        client_request_id=client_req_id,
                        on_event=lambda name, payload: self._chatEventReceived.emit(
                            req_id, name, payload
                        ),
                    )
                except TypeError:
                    # Backwards compatibility for simple fake/mock API clients in tests.
                    self._api_client.stream_rag_generate(
                        cleaned,
                        cancel_event=cancel_event,
                        on_event=lambda name, payload: self._chatEventReceived.emit(
                            req_id, name, payload
                        ),
                    )
            except ApiClientError as exc:
                if not cancel_event.is_set():
                    self._chatEventReceived.emit(
                        req_id,
                        "done",
                        {
                            "status": "error",
                            "verification_status": "incomplete",
                            "message": redact_text(exc.message),
                            "retryable_error": bool(exc.is_timeout or exc.is_connection_error),
                        },
                    )
            except Exception as exc:
                if not cancel_event.is_set():
                    self._chatEventReceived.emit(
                        req_id,
                        "done",
                        {
                            "status": "error",
                            "verification_status": "incomplete",
                            "message": redact_text(f"Generation failed ({type(exc).__name__})."),
                        },
                    )
            finally:
                with self._chat_lock:
                    if req_id == self._chat_request_id or self._chat_cancel_handle is cancel_handle:
                        self._chat_in_flight = False

        self._run_background("knowgrid-bridge-rag-stream", _worker)
        with self._action_lock:
            self._last_chat_worker = self._action_threads[-1] if self._action_threads else None

    @Slot()
    def stopGeneration(self) -> None:
        """Cancel the active streaming answer promptly and preserve partial text."""
        with self._chat_lock:
            if not self._chat_in_flight and not self._chat_streaming:
                return
            cancel_handle = self._chat_cancel_handle
            self._chat_request_id += 1
        cancel_handle.cancel()
        self._set_chat_streaming(False)
        if self._chat_answer:
            self._set_chat_incomplete(True)
            self._set_chat_verification_status("incomplete")
        else:
            self._set_chat_incomplete(False)
            self._set_chat_verification_status("unverified")

    @Slot(str, result=bool)
    def copyToClipboard(self, text: str) -> bool:
        """Copy non-empty plain text to the system clipboard."""
        if not isinstance(text, str) or not text or not text.strip():
            return False
        clipboard = QGuiApplication.clipboard()
        if clipboard is None:
            return False
        clipboard.setText(text)
        return True

    # ---- Step 14D-F Conversation History helpers & slots ----

    def _set_active_chat_id(self, chat_id: str) -> None:
        if chat_id != self._active_chat_id:
            self._active_chat_id = chat_id
            self.activeChatIdChanged.emit(chat_id)

    def _set_chats_loading(self, loading: bool) -> None:
        val = bool(loading)
        if val != self._chats_loading:
            self._chats_loading = val
            self.chatsLoadingChanged.emit(val)

    def _set_chats_error(self, message: str) -> None:
        safe = redact_text(message)
        if safe != self._chats_error:
            self._chats_error = safe
            self.chatsErrorChanged.emit(safe)

    def _set_chat_history_warning(self, message: str) -> None:
        safe = redact_text(message)
        if safe != self._chat_history_warning:
            self._chat_history_warning = safe
            self.chatHistoryWarningChanged.emit(safe)

    def _set_active_user_message_id(self, message_id: str) -> None:
        if message_id != self._active_user_message_id:
            self._active_user_message_id = message_id
            self.activeUserMessageIdChanged.emit(message_id)

    def _set_active_assistant_message_id(self, message_id: str) -> None:
        if message_id != self._active_assistant_message_id:
            self._active_assistant_message_id = message_id
            self.activeAssistantMessageIdChanged.emit(message_id)

    @Slot(int, object)
    def _apply_chats_list(self, req_id: int, result: object) -> None:
        with self._chats_lock:
            if req_id != self._chats_request_id:
                return
            self._chats_refresh_in_flight = False
            should_rerun = self._chats_refresh_pending
            self._chats_refresh_pending = False
        self._set_chats_loading(False)
        if not isinstance(result, dict) or not result.get("ok"):
            err = str(result.get("error") if isinstance(result, dict) else "Failed to load conversations.")
            self._set_chats_error(err)
        else:
            self._set_chats_error("")
            self._chats = list(result.get("chats") or [])
            self.chatsChanged.emit()
        if should_rerun and self.connected:
            self.refreshChats()

    def _sync_history_after_turn(self) -> None:
        """Event-driven history list + active thread sync after a terminal turn event."""
        if not (self.connected and self._active_chat_id):
            return
        if hasattr(self._api_client, "list_chats"):
            self.refreshChats()
        if hasattr(self._api_client, "get_chat_messages"):
            self._refresh_active_chat_messages(self._active_chat_id)

    def _refresh_active_chat_messages(self, chat_id: str) -> None:
        """Fetch latest persisted messages for ``chat_id`` without clobbering live banners."""
        if not (self.connected and chat_id):
            return
        with self._chats_lock:
            self._active_messages_request_id += 1
            req_id = self._active_messages_request_id

        def _worker() -> None:
            try:
                payload = self._api_client.get_chat_messages(chat_id)
                raw_msgs = payload.get("messages") or []
                sanitized = [
                    m for m in (_sanitize_chat_message(item) for item in raw_msgs) if m is not None
                ]
                result: dict[str, Any] = {"ok": True, "messages": sanitized}
            except Exception:
                result = {"ok": False}
            self._activeMessagesFinished.emit(req_id, chat_id, result)

        self._run_background("knowgrid-bridge-sync-messages", _worker)

    @Slot(int, str, object)
    def _apply_active_chat_messages(self, req_id: int, chat_id: str, result: object) -> None:
        with self._chats_lock:
            if req_id != self._active_messages_request_id:
                return
        if chat_id != self._active_chat_id:
            return
        if not isinstance(result, dict) or not result.get("ok"):
            return
        self._chat_messages = list(result.get("messages") or [])
        self.chatMessagesChanged.emit()

    @Slot(int, object)
    def _apply_open_chat(self, req_id: int, result: object) -> None:
        with self._chats_lock:
            if req_id != self._open_chat_request_id:
                return
            self._active_messages_request_id += 1
        self._set_chats_loading(False)
        if not isinstance(result, dict) or not result.get("ok"):
            err = str(result.get("error") if isinstance(result, dict) else "Failed to load conversation.")
            self._set_chats_error(err)
            return
        self._set_chats_error("")
        chat_obj = result.get("chat") or {}
        messages = list(result.get("messages") or [])
        self._set_active_chat_id(str(chat_obj.get("id") or ""))
        self._chat_messages = messages
        self.chatMessagesChanged.emit()
        self._pending_query_text = ""
        self._pending_client_request_id = ""
        self._set_chat_history_warning("")
        self._set_chat_error("")

        # Sync latest assistant message into single-answer display properties.
        last_asst = next((m for m in reversed(messages) if m.get("role") == "assistant"), None)
        if last_asst is not None:
            v_status = str(last_asst.get("verification_status") or "unverified")
            self._set_chat_answer(str(last_asst.get("content") or ""))
            self._chat_citations = list(last_asst.get("citations") or [])
            self.chatCitationsChanged.emit()
            self._chat_verification_warnings = list(last_asst.get("verification_warnings") or [])
            self.chatVerificationWarningsChanged.emit()
            self._set_chat_retrieval_warning(str(last_asst.get("retrieval_warning") or ""))
            self._set_chat_incomplete(v_status == "incomplete")
            self._set_chat_verification_status(v_status)
            self._set_active_assistant_message_id(str(last_asst.get("id") or ""))
        else:
            self._set_chat_answer("")
            self._chat_citations = []
            self.chatCitationsChanged.emit()
            self._chat_verification_warnings = []
            self.chatVerificationWarningsChanged.emit()
            self._set_chat_retrieval_warning("")
            self._set_chat_incomplete(False)
            self._set_chat_verification_status("none")
            self._set_active_assistant_message_id("")

    @Slot(int, str, object)
    def _apply_chat_action(self, req_id: int, action: str, result: object) -> None:
        with self._chats_lock:
            if req_id != self._chat_action_request_id:
                return
        if not isinstance(result, dict) or not result.get("ok"):
            err = str(result.get("error") if isinstance(result, dict) else "Conversation action failed.")
            self._set_chats_error(err)
            return
        self._set_chats_error("")
        if action == "create":
            created = result.get("chat")
            if isinstance(created, dict) and created.get("id"):
                self._set_active_chat_id(str(created["id"]))
                self._chat_messages = []
                self.chatMessagesChanged.emit()
        elif action == "delete":
            deleted_id = str(result.get("chat_id") or "")
            if deleted_id and deleted_id == self._active_chat_id:
                self._reset_active_chat_view()
        self.refreshChats()

    def _reset_active_chat_view(self) -> None:
        with self._chats_lock:
            self._active_messages_request_id += 1
        self._set_active_chat_id("")
        self._chat_messages = []
        self.chatMessagesChanged.emit()
        self._pending_query_text = ""
        self._pending_client_request_id = ""
        self._set_active_user_message_id("")
        self._set_active_assistant_message_id("")
        self._set_chat_history_warning("")
        self._set_chat_streaming(False)
        self._set_chat_answer("")
        self._chat_citations = []
        self.chatCitationsChanged.emit()
        self._chat_verification_warnings = []
        self.chatVerificationWarningsChanged.emit()
        self._set_chat_retrieval_warning("")
        self._set_chat_error("")
        self._set_chat_incomplete(False)
        self._set_chat_verification_status("none")

    @Slot()
    def refreshChats(self) -> None:
        """Fetch conversation list off the UI thread."""
        if not self.connected:
            self._set_chats_error("Backend is not connected.")
            return
        with self._chats_lock:
            if self._chats_refresh_in_flight:
                self._chats_refresh_pending = True
                return
            self._chats_refresh_in_flight = True
            self._chats_refresh_pending = False
            self._chats_request_id += 1
            req_id = self._chats_request_id
        self._set_chats_loading(True)

        def _worker() -> None:
            result: dict[str, Any]
            try:
                payload = self._api_client.list_chats()
                sanitized = [
                    c for c in (_sanitize_chat(item) for item in (payload.get("chats") or [])) if c is not None
                ]
                result = {"ok": True, "chats": sanitized}
            except ApiClientError as exc:
                result = {"ok": False, "error": redact_text(exc.message)}
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": redact_text(f"Failed to load conversations ({type(exc).__name__})."),
                }
            self._chatsListFinished.emit(req_id, result)

        self._run_background("knowgrid-bridge-list-chats", _worker)

    @Slot()
    def newChat(self) -> None:
        """Cancel any active stream and reset view to a clean unsaved conversation."""
        with self._chat_lock:
            cancel_handle = self._chat_cancel_handle
            self._chat_request_id += 1
        cancel_handle.cancel()
        self._reset_active_chat_view()

    @Slot(str)
    def createChat(self, title: str = "") -> None:
        """Explicitly create a conversation off the UI thread."""
        if not self.connected:
            self._set_chats_error("Backend is not connected.")
            return
        with self._chats_lock:
            self._chat_action_request_id += 1
            req_id = self._chat_action_request_id

        def _worker() -> None:
            try:
                payload = self._api_client.create_chat(title=title.strip() or None)
                result = {"ok": True, "chat": _sanitize_chat(payload)}
            except ApiClientError as exc:
                result = {"ok": False, "error": redact_text(exc.message)}
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": redact_text(f"Failed to create conversation ({type(exc).__name__})."),
                }
            self._chatActionFinished.emit(req_id, "create", result)

        self._run_background("knowgrid-bridge-create-chat", _worker)

    @Slot(str)
    def openChat(self, chat_id: str) -> None:
        """Cancel any active stream, wait for its worker off-GUI-thread, and load ``chat_id``."""
        cleaned = (chat_id or "").strip()
        if not cleaned:
            self._set_chats_error("Invalid conversation ID.")
            return
        if not self.connected:
            self._set_chats_error("Backend is not connected.")
            return

        with self._chat_lock:
            cancel_handle = self._chat_cancel_handle
            self._chat_request_id += 1
            prev_worker = self._last_chat_worker
        cancel_handle.cancel()
        self._set_chat_streaming(False)

        with self._chats_lock:
            self._open_chat_request_id += 1
            req_id = self._open_chat_request_id
        self._set_chats_loading(True)

        def _worker() -> None:
            # D-2: Wait for previous desktop stream worker to exit before loading target chat.
            if prev_worker is not None and prev_worker.is_alive() and prev_worker is not threading.current_thread():
                prev_worker.join(timeout=2.0)
            result: dict[str, Any]
            try:
                payload = self._api_client.get_chat_messages(cleaned)
                chat_obj = _sanitize_chat(payload.get("chat")) or {"id": cleaned, "title": "Chat"}
                msgs = [
                    m for m in (_sanitize_chat_message(item) for item in (payload.get("messages") or [])) if m is not None
                ]
                result = {"ok": True, "chat": chat_obj, "messages": msgs}
            except ApiClientError as exc:
                result = {"ok": False, "error": redact_text(exc.message)}
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": redact_text(f"Failed to open conversation ({type(exc).__name__})."),
                }
            self._openChatFinished.emit(req_id, result)

        self._run_background("knowgrid-bridge-open-chat", _worker)

    @Slot(str, str)
    def renameChat(self, chat_id: str, title: str) -> None:
        """Rename a conversation off the UI thread."""
        cleaned_id = (chat_id or "").strip()
        cleaned_title = (title or "").strip()
        if not cleaned_id or not cleaned_title:
            self._set_chats_error("Conversation ID and title must not be empty.")
            return
        if not self.connected:
            self._set_chats_error("Backend is not connected.")
            return
        with self._chats_lock:
            self._chat_action_request_id += 1
            req_id = self._chat_action_request_id

        def _worker() -> None:
            try:
                self._api_client.rename_chat(cleaned_id, cleaned_title)
                result = {"ok": True, "chat_id": cleaned_id}
            except ApiClientError as exc:
                result = {"ok": False, "error": redact_text(exc.message)}
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": redact_text(f"Failed to rename conversation ({type(exc).__name__})."),
                }
            self._chatActionFinished.emit(req_id, "rename", result)

        self._run_background("knowgrid-bridge-rename-chat", _worker)

    @Slot(str)
    def deleteChat(self, chat_id: str) -> None:
        """Delete a conversation off the UI thread (cancels stream if deleting active chat)."""
        cleaned_id = (chat_id or "").strip()
        if not cleaned_id:
            self._set_chats_error("Invalid conversation ID.")
            return
        if not self.connected:
            self._set_chats_error("Backend is not connected.")
            return
        if cleaned_id == self._active_chat_id:
            with self._chat_lock:
                cancel_handle = self._chat_cancel_handle
                self._chat_request_id += 1
            cancel_handle.cancel()
            self._set_chat_streaming(False)
        with self._chats_lock:
            self._chat_action_request_id += 1
            req_id = self._chat_action_request_id

        def _worker() -> None:
            try:
                self._api_client.delete_chat(cleaned_id)
                result = {"ok": True, "chat_id": cleaned_id}
            except ApiClientError as exc:
                result = {"ok": False, "error": redact_text(exc.message)}
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": redact_text(f"Failed to delete conversation ({type(exc).__name__})."),
                }
            self._chatActionFinished.emit(req_id, "delete", result)

        self._run_background("knowgrid-bridge-delete-chat", _worker)

    @Slot()
    def clearChat(self) -> None:
        """Clear the active single-session answer, citations, and warnings."""
        with self._chat_lock:
            cancel_handle = self._chat_cancel_handle
            self._chat_request_id += 1
        cancel_handle.cancel()
        self._set_chat_streaming(False)
        self._set_chat_answer("")
        self._chat_citations = []
        self.chatCitationsChanged.emit()
        self._chat_verification_warnings = []
        self.chatVerificationWarningsChanged.emit()
        self._set_chat_retrieval_warning("")
        self._set_chat_error("")
        self._set_chat_incomplete(False)
        self._set_chat_verification_status("none")

    @Slot(str)
    def uploadDocument(self, file_url_or_path: str) -> None:
        """Validate and upload one PDF, TXT, or DOCX file off the UI thread."""
        raw = (file_url_or_path or "").strip()
        if not raw:
            self._set_upload_status("")
            self._set_upload_error("No file was selected.")
            return
        if not self.connected:
            self._set_upload_status("")
            self._set_upload_error("Backend is not connected.")
            return

        # Convert Qt file:/// URLs to local filesystem path safely in Python.
        if raw.lower().startswith("file:"):
            local_str = QUrl(raw).toLocalFile()
        else:
            local_str = raw
        target = Path(local_str) if local_str else Path("")

        if not local_str or not target.exists() or not target.is_file():
            self._set_upload_status("")
            self._set_upload_error("Selected file does not exist or cannot be read.")
            return

        if target.suffix.lower() not in SUPPORTED_UPLOAD_EXTENSIONS:
            self._set_upload_status("")
            self._set_upload_error(
                "Unsupported file type. Only PDF, TXT, and DOCX files are allowed."
            )
            return

        try:
            size_bytes = target.stat().st_size
        except OSError:
            self._set_upload_status("")
            self._set_upload_error("Selected file could not be read.")
            return

        if size_bytes <= 0:
            self._set_upload_status("")
            self._set_upload_error("Empty files are not allowed.")
            return

        if size_bytes > MAX_UPLOAD_FILE_BYTES:
            self._set_upload_status("")
            self._set_upload_error("File exceeds the maximum allowed size of 100 MB.")
            return

        with self._upload_lock:
            if self._upload_in_flight:
                return
            self._upload_request_id += 1
            req_id = self._upload_request_id
            self._upload_in_flight = True

        display_name = target.name
        self._set_upload_error("")
        self._set_upload_status(f"Uploading {display_name}…")
        self._set_uploading(True)

        def _worker() -> None:
            result: dict[str, Any]
            try:
                payload = self._api_client.upload_document(target)
                result = {
                    "ok": True,
                    "filename": str(payload.get("original_filename") or display_name),
                    "status": str(payload.get("status") or "pending"),
                }
            except ApiClientError as exc:
                result = {
                    "ok": False,
                    "error": redact_text(exc.message),
                }
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": redact_text(f"Upload failed ({type(exc).__name__})."),
                }
            self._uploadFinished.emit(req_id, result)

        self._run_background("knowgrid-bridge-upload", _worker)

    @Slot(str)
    def openDocument(self, doc_id: str) -> None:
        """Open a Source Library document in the Windows default app off the UI thread."""
        cleaned = (doc_id or "").strip()
        if not cleaned:
            self._set_manage_status("")
            self._set_manage_error("Invalid document ID.")
            return
        if not self.connected:
            self._set_manage_status("")
            self._set_manage_error("Backend is not connected.")
            return

        def _worker() -> None:
            try:
                self._api_client.open_document(cleaned)
                result = {"ok": True, "action": "open"}
            except ApiClientError as exc:
                result = {"ok": False, "error": redact_text(exc.message)}
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": redact_text(f"Could not open document ({type(exc).__name__})."),
                }
            if not result.get("ok"):
                with self._manage_lock:
                    self._manage_request_id += 1
                    req_id = self._manage_request_id
                self._manageFinished.emit(req_id, "open", result)

        self._run_background("knowgrid-bridge-open-doc", _worker)

    @Slot(str)
    def deleteDocument(self, doc_id: str) -> None:
        """Delete a document off the UI thread and report cleanup_pending honestly."""
        cleaned = (doc_id or "").strip()
        if not cleaned:
            self._set_manage_status("")
            self._set_manage_error("Invalid document ID.")
            return
        if not self.connected:
            self._set_manage_status("")
            self._set_manage_error("Backend is not connected.")
            return

        with self._manage_lock:
            if self._manage_in_flight:
                return
            self._manage_request_id += 1
            req_id = self._manage_request_id
            self._manage_in_flight = True

        self._set_manage_error("")
        self._set_manage_status("Deleting document…")
        self._set_managing_document(True)

        def _worker() -> None:
            result: dict[str, Any]
            try:
                payload = self._api_client.delete_document(cleaned)
                result = {
                    "ok": True,
                    "cleanup_pending": bool(payload.get("cleanup_pending")),
                }
            except ApiClientError as exc:
                result = {"ok": False, "error": redact_text(exc.message)}
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": redact_text(f"Delete failed ({type(exc).__name__})."),
                }
            self._manageFinished.emit(req_id, "delete", result)

        self._run_background("knowgrid-bridge-delete", _worker)

    @Slot(str, str)
    def replaceDocument(self, doc_id: str, file_url_or_path: str) -> None:
        """Stage a replacement PDF, TXT, or DOCX for an active document off the UI thread."""
        cleaned = (doc_id or "").strip()
        raw = (file_url_or_path or "").strip()
        if not cleaned:
            self._set_manage_status("")
            self._set_manage_error("Invalid document ID.")
            return
        if not raw:
            self._set_manage_status("")
            self._set_manage_error("No replacement file was selected.")
            return
        if not self.connected:
            self._set_manage_status("")
            self._set_manage_error("Backend is not connected.")
            return

        local_str = QUrl(raw).toLocalFile() if raw.lower().startswith("file:") else raw
        target = Path(local_str) if local_str else Path("")
        if not local_str or not target.exists() or not target.is_file():
            self._set_manage_status("")
            self._set_manage_error("Selected replacement file does not exist or cannot be read.")
            return
        if target.suffix.lower() not in SUPPORTED_UPLOAD_EXTENSIONS:
            self._set_manage_status("")
            self._set_manage_error(
                "Unsupported file type. Only PDF, TXT, and DOCX files are allowed."
            )
            return
        try:
            size_bytes = target.stat().st_size
        except OSError:
            self._set_manage_status("")
            self._set_manage_error("Selected replacement file could not be read.")
            return
        if size_bytes <= 0:
            self._set_manage_status("")
            self._set_manage_error("Empty files are not allowed.")
            return
        if size_bytes > MAX_UPLOAD_FILE_BYTES:
            self._set_manage_status("")
            self._set_manage_error("File exceeds the maximum allowed size of 100 MB.")
            return

        with self._manage_lock:
            if self._manage_in_flight:
                return
            self._manage_request_id += 1
            req_id = self._manage_request_id
            self._manage_in_flight = True

        display_name = target.name
        self._set_manage_error("")
        self._set_manage_status(f"Uploading replacement {display_name}…")
        self._set_managing_document(True)

        def _worker() -> None:
            result: dict[str, Any]
            try:
                payload = self._api_client.replace_document(cleaned, target)
                result = {
                    "ok": True,
                    "filename": str(payload.get("original_filename") or display_name),
                    "status": str(payload.get("status") or "pending"),
                }
            except ApiClientError as exc:
                result = {"ok": False, "error": redact_text(exc.message)}
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": redact_text(f"Replacement failed ({type(exc).__name__})."),
                }
            self._manageFinished.emit(req_id, "replace", result)

        self._run_background("knowgrid-bridge-replace", _worker)

    @Slot()
    def rebuildIndexes(self) -> None:
        """Rebuild vector and keyword indexes synchronously off the UI thread."""
        if not self.connected:
            self._set_manage_status("")
            self._set_manage_error("Backend is not connected.")
            return
        with self._rebuild_lock:
            if self._rebuild_in_flight:
                return
            self._rebuild_request_id += 1
            req_id = self._rebuild_request_id
            self._rebuild_in_flight = True

        self._set_manage_error("")
        self._set_manage_status("Rebuilding indexes… This may take a minute.")
        self._set_rebuilding_indexes(True)

        def _worker() -> None:
            result: dict[str, Any]
            try:
                payload = self._api_client.rebuild_indexes()
                if not payload.get("available"):
                    result = {"ok": True, "available": False}
                else:
                    result = {
                        "ok": True,
                        "available": True,
                        "indexed_docs": int(payload.get("indexed_docs") or 0),
                        "total_chunks": int(payload.get("total_chunks") or 0),
                        "missing_chunk_files": list(payload.get("missing_chunk_files") or []),
                        "failed_docs": list(payload.get("failed_docs") or []),
                    }
            except ApiClientError as exc:
                result = {"ok": False, "error": redact_text(exc.message)}
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": redact_text(f"Index rebuild failed ({type(exc).__name__})."),
                }
            self._manageFinished.emit(req_id, "rebuild", result)

        self._run_background("knowgrid-bridge-rebuild", _worker)

    @Slot(str)
    def searchDocuments(self, query: str) -> None:
        """Run hybrid retrieval search off the UI thread (separate from Chat/RAG)."""
        cleaned = (query or "").strip()
        if not cleaned:
            self._set_search_error("Please enter a search query.")
            return
        if not self.connected:
            self._set_search_error("Backend is not connected.")
            return
        with self._search_lock:
            if self._search_in_flight:
                return
            self._search_request_id += 1
            req_id = self._search_request_id
            self._search_in_flight = True

        self._set_search_error("")
        self._set_search_warning("")
        self._set_search_status("")
        self._set_searching(True)

        def _worker() -> None:
            result: dict[str, Any]
            try:
                payload = self._api_client.search_documents(cleaned)
                raw_results = payload.get("results") or []
                sanitized = [
                    r for r in (_sanitize_search_result(item) for item in raw_results) if r is not None
                ]
                warning_parts: list[str] = []
                if payload.get("degraded"):
                    failed = payload.get("failed_sources") or []
                    if failed:
                        warning_parts.append(
                            f"Degraded retrieval (unavailable: {', '.join(str(x) for x in failed)})."
                        )
                    else:
                        warning_parts.append("Degraded retrieval results.")
                for w in payload.get("warnings") or []:
                    if w:
                        warning_parts.append(redact_text(str(w)))

                result = {
                    "ok": True,
                    "status": str(payload.get("status") or "ok"),
                    "results": sanitized,
                    "warning": " ".join(warning_parts),
                    "score_note": str(payload.get("score_note") or ""),
                }
            except ApiClientError as exc:
                result = {"ok": False, "error": redact_text(exc.message)}
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": redact_text(f"Search failed ({type(exc).__name__})."),
                }
            self._searchFinished.emit(req_id, result)

        self._run_background("knowgrid-bridge-search", _worker)

    @Slot()
    def clearSearch(self) -> None:
        """Clear Search state and discard any in-flight stale search result."""
        with self._search_lock:
            self._search_request_id += 1
            self._search_in_flight = False
        self._set_searching(False)
        self._search_results = []
        self.searchResultsChanged.emit()
        self._set_search_status("")
        self._set_search_warning("")
        self._set_search_error("")
        self._set_search_score_note("")

    def shutdown(self) -> None:
        """Synchronously stop backend and join short-lived bridge threads on exit."""
        with self._chat_lock:
            cancel_handle = self._chat_cancel_handle
            self._chat_request_id += 1
        cancel_handle.cancel()
        with self._upload_lock:
            self._upload_request_id += 1
            self._upload_in_flight = False
        with self._manage_lock:
            self._manage_request_id += 1
            self._manage_in_flight = False
        with self._rebuild_lock:
            self._rebuild_request_id += 1
            self._rebuild_in_flight = False
        with self._search_lock:
            self._search_request_id += 1
            self._search_in_flight = False
        self._backend_process.stop()
        with self._action_lock:
            threads = list(self._action_threads)
            self._action_threads.clear()
        for thread in threads:
            if thread is not threading.current_thread():
                thread.join(timeout=2.0)
