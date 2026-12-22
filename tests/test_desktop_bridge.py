"""Focused tests for desktop/bridge.py and import boundaries (Step 12B1)."""

from __future__ import annotations

import ast
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QGuiApplication

from desktop.backend_process import BackendState
from desktop.bridge import AppBridge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DESKTOP_DIR = PROJECT_ROOT / "desktop"


def _ensure_qt_app() -> QGuiApplication:
    app = QGuiApplication.instance()
    if app is None:
        app = QGuiApplication([])
    return app  # type: ignore[return-value]


def test_desktop_never_imports_backend() -> None:
    py_files = sorted(DESKTOP_DIR.rglob("*.py"))
    assert py_files
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("backend"), (
                        f"{path} imports forbidden module {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("backend"), (
                    f"{path} imports from forbidden module {node.module}"
                )


def test_bridge_exposes_no_token_properties_signals_or_slots() -> None:
    _ensure_qt_app()
    bridge = AppBridge()
    meta = bridge.metaObject()

    for i in range(meta.propertyCount()):
        name = meta.property(i).name().lower()
        assert "token" not in name and "secret" not in name

    for i in range(meta.methodCount()):
        sig = meta.method(i).name().data().decode("utf-8").lower()
        assert "token" not in sig and "secret" not in sig


def test_bridge_state_updates_and_clear_error() -> None:
    _ensure_qt_app()
    bridge = AppBridge()
    seen_states: list[str] = []
    bridge.backendStateChanged.connect(lambda s: seen_states.append(s))

    assert bridge.backendState == BackendState.STOPPED
    assert bridge.connected is False
    assert bridge.backendPort == 0

    bridge._on_backend_state_change(BackendState.STARTING, "Starting backend…")
    QCoreApplication.processEvents()
    assert bridge.backendState == BackendState.STARTING
    assert bridge.connected is False

    bridge._on_backend_state_change(BackendState.RUNNING, "Connected (127.0.0.1)")
    QCoreApplication.processEvents()
    assert bridge.backendState == BackendState.RUNNING
    assert bridge.connected is True
    assert bridge.errorMessage == ""

    bridge._on_backend_state_change(
        BackendState.ERROR,
        "Backend failed at D:\\Knowgrid\\secret.db",
    )
    QCoreApplication.processEvents()
    assert bridge.backendState == BackendState.ERROR
    assert bridge.connected is False
    assert "D:\\Knowgrid" not in bridge.errorMessage
    assert "[PATH]" in bridge.errorMessage

    bridge.clearError()
    assert bridge.errorMessage == ""
    assert seen_states == [
        BackendState.STARTING,
        BackendState.RUNNING,
        BackendState.ERROR,
    ]


def test_bridge_refresh_library_preserves_data_and_prevents_overlap() -> None:
    import threading
    import time
    from desktop.api_client import ApiClientError

    _ensure_qt_app()

    class _FakeApiClient:
        def __init__(self) -> None:
            self.fail_next = False
            self.index_503 = False
            self.list_calls = 0
            self.gate = threading.Event()
            self.block = False

        def get_status(self):
            return {"status": "ok", "ready": True, "database_ready": True}

        def clear_credentials(self):
            return None

        def get_index_status(self):
            if self.index_503:
                return {"available": False, "in_sync": None}
            return {"available": True, "in_sync": True}

        def list_documents(self):
            self.list_calls += 1
            if self.block:
                self.gate.wait(timeout=2.0)
            if self.fail_next:
                raise ApiClientError("Temporary failure at D:\\Knowgrid\\db")
            return {
                "documents": [
                    {
                        "id": "abc",
                        "original_filename": "guide.pdf",
                        "file_type": "pdf",
                        "file_size_bytes": 1024,
                        "status": "active",
                        "chunk_count": 7,
                        "error_message": None,
                    }
                ]
            }

        def get_quota(self):
            return {
                "file_count": 1,
                "max_files": 500,
                "total_bytes": 1024,
                "max_bytes": 1073741824,
                "remaining_bytes": 1073740799,
            }

    api = _FakeApiClient()
    bridge = AppBridge(api_client=api)  # type: ignore[arg-type]

    def _pump_until(pred, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            QCoreApplication.processEvents()
            if pred():
                return
            time.sleep(0.01)

    # Simulate backend connected -> triggers refreshSystemStatus automatically.
    bridge._apply_state_update(BackendState.RUNNING, "Connected (127.0.0.1:9000)", 9000)
    _pump_until(lambda: bridge.databaseReady is True and bridge.indexStatus == "in_sync")
    assert bridge.databaseReady is True
    assert bridge.indexStatus == "in_sync"

    # Successful library refresh.
    bridge.refreshLibrary()
    _pump_until(lambda: len(bridge.documents) == 1 and not bridge.libraryLoading)
    assert bridge.fileCount == 1
    assert bridge.maxFiles == 500
    assert bridge.storageUsedBytes == 1024.0
    assert bridge.lastRefreshedAt != ""
    assert bridge.libraryError == ""

    # Transient failure preserves previous documents & redacts path.
    api.fail_next = True
    api.index_503 = True
    bridge.refreshLibrary()
    _pump_until(lambda: bridge.libraryError != "" and not bridge.libraryLoading)
    assert len(bridge.documents) == 1
    assert bridge.documents[0]["original_filename"] == "guide.pdf"
    assert "D:\\Knowgrid" not in bridge.libraryError
    assert "[PATH]" in bridge.libraryError

    # Index 503 maps cleanly to "unavailable".
    bridge.refreshSystemStatus()
    _pump_until(lambda: bridge.indexStatus == "unavailable")
    assert bridge.indexStatus == "unavailable"

    # Non-overlapping guard blocks concurrent second refresh.
    api.fail_next = False
    api.block = True
    before_calls = api.list_calls
    bridge.refreshLibrary()
    bridge.refreshLibrary()
    assert bridge.libraryLoading is True
    api.gate.set()
    _pump_until(lambda: not bridge.libraryLoading)
    assert api.list_calls == before_calls + 1

    # Disconnect resets databaseReady & indexStatus but preserves read-only list.
    bridge._apply_state_update(BackendState.STOPPED, "Backend stopped.", 0)
    assert bridge.connected is False
    assert bridge.databaseReady is False
    assert bridge.indexStatus == "unknown"
    assert len(bridge.documents) == 1

    bridge.shutdown()


def test_bridge_chat_streaming_stop_stale_events_and_disconnect() -> None:
    import threading
    import time

    _ensure_qt_app()

    class _FakeRagApi:
        def __init__(self) -> None:
            self.calls = 0
            self.mode = "ok"
            self.gate = threading.Event()

        def get_status(self):
            return {"status": "ok", "ready": True, "database_ready": True}

        def get_index_status(self):
            return {"available": False, "in_sync": None}

        def clear_credentials(self):
            return None

        def stream_rag_generate(self, query, *, cancel_event, on_event):
            self.calls += 1
            on_event(
                "meta",
                {
                    "citations": [
                        {
                            "index": 1,
                            "document_id": "d1",
                            "chunk_id": "c1",
                            "filename": "notes.pdf",
                            "page_number": 3,
                            "section_title": "Intro",
                            "snippet": "Sample from D:\\Knowgrid\\internal.pdf",
                        }
                    ],
                    "degraded": True,
                    "failed_sources": ["bm25"],
                    "warnings": [],
                    "answer_source_hint": "document",
                    "verification_status": "unverified",
                },
            )
            on_event("token", {"delta": "Partial "})
            if self.mode == "wait":
                self.gate.wait(timeout=2.0)
                if cancel_event.is_set():
                    on_event("done", {"status": "stopped", "verification_status": "incomplete"})
                    return
            on_event("token", {"delta": "answer."})
            if self.mode == "verified":
                on_event(
                    "verification",
                    {
                        "status": "partially_supported",
                        "warnings": ["Claim 2 lacked overlap."],
                        "invalid_citations": [2],
                    },
                )
                on_event("done", {"status": "complete", "verification_status": "partially_supported"})
            elif self.mode == "error":
                on_event(
                    "done",
                    {
                        "status": "error",
                        "verification_status": "incomplete",
                        "message": "Stream interrupted before completion.",
                    },
                )
            else:
                on_event("done", {"status": "complete", "verification_status": "unverified"})

    api = _FakeRagApi()
    bridge = AppBridge(api_client=api)  # type: ignore[arg-type]

    def _pump_until(pred, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            QCoreApplication.processEvents()
            if pred():
                return
            time.sleep(0.01)

    bridge._apply_state_update(BackendState.RUNNING, "Connected", 9010)
    QCoreApplication.processEvents()

    # Absent verification stays "unverified" (never claimed supported).
    bridge.askQuestion("Tell me about notes")
    _pump_until(lambda: not bridge.chatStreaming)
    assert bridge.chatAnswer == "Partial answer."
    assert bridge.chatVerificationStatus == "unverified"
    assert bridge.chatIncomplete is False
    assert "bm25" in bridge.chatRetrievalWarning
    assert len(bridge.chatCitations) == 1
    assert "D:\\Knowgrid" not in bridge.chatCitations[0]["snippet"]

    # Verification event updates status and warnings.
    api.mode = "verified"
    bridge.askQuestion("Verify this")
    _pump_until(lambda: not bridge.chatStreaming)
    assert bridge.chatVerificationStatus == "partially_supported"
    assert len(bridge.chatVerificationWarnings) == 2

    # Interruption preserves partial answer and sets incomplete.
    api.mode = "error"
    bridge.askQuestion("Interrupt this")
    _pump_until(lambda: not bridge.chatStreaming)
    assert bridge.chatAnswer == "Partial answer."
    assert bridge.chatIncomplete is True
    assert bridge.chatVerificationStatus == "incomplete"
    assert "interrupted" in bridge.chatError.lower()

    # Stop/cancellation + concurrent ask guard + stale event rejection.
    api.mode = "wait"
    api.gate.clear()
    before_calls = api.calls
    bridge.askQuestion("Stop me")
    _pump_until(lambda: bridge.chatAnswer == "Partial ")
    bridge.askQuestion("Should be ignored while active")
    assert api.calls == before_calls + 1

    old_req_id = bridge._chat_request_id
    bridge.stopGeneration()
    assert bridge.chatStreaming is False
    assert bridge.chatIncomplete is True
    assert bridge.chatVerificationStatus == "incomplete"
    assert bridge.chatAnswer == "Partial "

    # Inject a stale queued event from old_req_id -> must be ignored.
    bridge._apply_chat_event(old_req_id, "token", {"delta": "STALE"})
    assert bridge.chatAnswer == "Partial "
    api.gate.set()
    _pump_until(lambda: not bridge._chat_in_flight)

    # Clear chat discards answer and blocks stale events.
    bridge.clearChat()
    assert bridge.chatAnswer == ""
    assert bridge.chatCitations == []
    assert bridge.chatVerificationStatus == "none"

    # Disconnect during active stream marks answer incomplete.
    api.gate.clear()
    bridge.askQuestion("Disconnect mid-stream")
    _pump_until(lambda: bridge.chatAnswer == "Partial ")
    bridge._apply_state_update(BackendState.STOPPED, "Stopped", 0)
    assert bridge.chatStreaming is False
    assert bridge.chatIncomplete is True
    assert bridge.chatVerificationStatus == "incomplete"
    assert "lost" in bridge.chatError.lower()
    api.gate.set()
    bridge.shutdown()


def test_bridge_upload_validation_overlap_stale_refresh_and_disconnect(tmp_path) -> None:
    import threading
    import time
    from desktop.api_client import ApiClientError, MAX_UPLOAD_FILE_BYTES

    _ensure_qt_app()

    class _FakeUploadApi:
        def __init__(self) -> None:
            self.upload_calls = 0
            self.list_calls = 0
            self.mode = "ok"
            self.gate = threading.Event()
            self.block = False

        def get_status(self):
            return {"status": "ok", "ready": True, "database_ready": True}

        def get_index_status(self):
            return {"available": True, "in_sync": True}

        def list_documents(self):
            self.list_calls += 1
            return {
                "documents": [
                    {
                        "id": "u1",
                        "original_filename": "guide.txt",
                        "file_type": "txt",
                        "file_size_bytes": 12,
                        "status": "pending",
                        "chunk_count": 0,
                        "error_message": None,
                    }
                ]
            }

        def get_quota(self):
            return {
                "file_count": 1,
                "max_files": 500,
                "total_bytes": 12,
                "max_bytes": 1073741824,
                "remaining_bytes": 1073741812,
            }

        def clear_credentials(self):
            return None

        def upload_document(self, path):
            self.upload_calls += 1
            if self.block:
                self.gate.wait(timeout=2.0)
            if self.mode == "409":
                raise ApiClientError("Duplicate document already exists.", status_code=409)
            if self.mode == "422":
                raise ApiClientError("Storage quota exceeded.", status_code=422)
            return {"id": "u1", "original_filename": path.name, "status": "pending"}

    api = _FakeUploadApi()
    bridge = AppBridge(api_client=api)  # type: ignore[arg-type]

    def _pump_until(pred, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            QCoreApplication.processEvents()
            if pred():
                return
            time.sleep(0.01)

    valid_file = tmp_path / "guide.txt"
    valid_file.write_text("hello world!", encoding="utf-8")

    # Disconnected rejects upload cleanly.
    bridge.uploadDocument(str(valid_file))
    assert "not connected" in bridge.uploadError.lower()
    assert api.upload_calls == 0

    bridge._apply_state_update(BackendState.RUNNING, "Connected", 9030)
    QCoreApplication.processEvents()

    # Local validation checks.
    bridge.uploadDocument(str(tmp_path / "does_not_exist.pdf"))
    assert "does not exist" in bridge.uploadError.lower()

    bad_ext = tmp_path / "notes.md"
    bad_ext.write_text("# hi", encoding="utf-8")
    bridge.uploadDocument(str(bad_ext))
    assert "unsupported file type" in bridge.uploadError.lower()

    # Oversized >100 MB sparse file check.
    big_file = tmp_path / "huge.pdf"
    with big_file.open("wb") as fh:
        fh.seek(MAX_UPLOAD_FILE_BYTES + 1)
        fh.write(b"\x00")
    bridge.uploadDocument(str(big_file))
    assert "100 mb" in bridge.uploadError.lower()
    assert api.upload_calls == 0

    # Valid upload using file:/// URL triggers refreshLibrary & uses basename only.
    before_list = api.list_calls
    bridge.uploadDocument(valid_file.as_uri())
    _pump_until(lambda: not bridge.uploading and api.list_calls > before_list)
    assert bridge.uploadError == ""
    assert "guide.txt" in bridge.uploadStatus
    assert "awaiting processing" in bridge.uploadStatus.lower()
    assert str(tmp_path) not in bridge.uploadStatus

    # Duplicate (409) & quota (422) error propagation.
    api.mode = "409"
    bridge.uploadDocument(str(valid_file))
    _pump_until(lambda: not bridge.uploading and bridge.uploadError != "")
    assert "duplicate" in bridge.uploadError.lower()

    api.mode = "422"
    bridge.uploadDocument(str(valid_file))
    _pump_until(lambda: not bridge.uploading and "quota" in bridge.uploadError.lower())

    # Single active upload guard + stale event rejection.
    api.mode = "ok"
    api.block = True
    api.gate.clear()
    before_uploads = api.upload_calls
    bridge.uploadDocument(str(valid_file))
    bridge.uploadDocument(str(valid_file))
    assert bridge.uploading is True
    assert api.upload_calls == before_uploads + 1

    old_id = bridge._upload_request_id
    bridge._apply_state_update(BackendState.STOPPED, "Stopped", 0)
    assert bridge.uploading is False
    assert "lost" in bridge.uploadError.lower()
    bridge._apply_upload_result(old_id, {"ok": True, "filename": "STALE.txt", "status": "pending"})
    assert "STALE" not in bridge.uploadStatus
    api.gate.set()
    bridge.shutdown()


def test_bridge_delete_replace_rebuild_overlap_stale_and_disconnect(tmp_path) -> None:
    import threading
    import time
    from desktop.api_client import ApiClientError

    _ensure_qt_app()

    class _FakeManageApi:
        def __init__(self) -> None:
            self.delete_calls = 0
            self.replace_calls = 0
            self.rebuild_calls = 0
            self.list_calls = 0
            self.status_calls = 0
            self.cleanup_pending = False
            self.rebuild_mode = "ok"
            self.block = False
            self.gate = threading.Event()

        def get_status(self):
            self.status_calls += 1
            return {"status": "ok", "ready": True, "database_ready": True}

        def get_index_status(self):
            return {"available": True, "in_sync": True}

        def list_documents(self):
            self.list_calls += 1
            return {
                "documents": [
                    {
                        "id": "doc-a",
                        "original_filename": "old.pdf",
                        "file_type": "pdf",
                        "file_size_bytes": 100,
                        "status": "active",
                        "chunk_count": 3,
                        "error_message": None,
                    }
                ]
            }

        def get_quota(self):
            return {
                "file_count": 1,
                "max_files": 500,
                "total_bytes": 100,
                "max_bytes": 1073741824,
                "remaining_bytes": 1073741724,
            }

        def clear_credentials(self):
            return None

        def delete_document(self, doc_id):
            self.delete_calls += 1
            if self.block:
                self.gate.wait(timeout=2.0)
            return {"id": doc_id, "status": "deleted", "cleanup_pending": self.cleanup_pending, "index_in_sync": not self.cleanup_pending}

        def replace_document(self, doc_id, file_path):
            self.replace_calls += 1
            return {"id": "doc-b", "original_filename": file_path.name, "status": "pending", "replaces_doc_id": doc_id}

        def rebuild_indexes(self):
            self.rebuild_calls += 1
            if self.block:
                self.gate.wait(timeout=2.0)
            if self.rebuild_mode == "503":
                return {"available": False, "detail": "Not configured"}
            if self.rebuild_mode == "500":
                raise ApiClientError("Rebuild failed.", status_code=500)
            return {"available": True, "indexed_docs": 2, "total_chunks": 12, "missing_chunk_files": [], "failed_docs": []}

    api = _FakeManageApi()
    bridge = AppBridge(api_client=api)  # type: ignore[arg-type]

    def _pump_until(pred, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            QCoreApplication.processEvents()
            if pred():
                return
            time.sleep(0.01)

    bridge._apply_state_update(BackendState.RUNNING, "Connected", 9040)
    QCoreApplication.processEvents()

    # Delete clean -> refreshes library.
    before_list = api.list_calls
    bridge.deleteDocument("doc-a")
    _pump_until(lambda: not bridge.managingDocument and api.list_calls > before_list)
    assert "deleted" in bridge.manageStatus.lower()
    assert "pending" not in bridge.manageStatus.lower()

    # Delete cleanup_pending -> honest warning.
    api.cleanup_pending = True
    bridge.deleteDocument("doc-a")
    _pump_until(lambda: not bridge.managingDocument and "pending" in bridge.manageStatus.lower())
    assert "cleanup is pending" in bridge.manageStatus.lower()

    # Replace staged -> explicitly notes old version remains active.
    rep = tmp_path / "new.txt"
    rep.write_text("replacement body", encoding="utf-8")
    before_list = api.list_calls
    bridge.replaceDocument("doc-a", rep.as_uri())
    _pump_until(lambda: not bridge.managingDocument and api.list_calls > before_list)
    assert "remains active" in bridge.manageStatus.lower()
    assert "new.txt" in bridge.manageStatus
    assert str(tmp_path) not in bridge.manageStatus

    # Rebuild 200 -> refreshes status & library.
    before_status = api.status_calls
    before_list = api.list_calls
    bridge.rebuildIndexes()
    _pump_until(lambda: not bridge.rebuildingIndexes and api.status_calls > before_status and api.list_calls > before_list)
    assert "2 docs" in bridge.manageStatus
    assert bridge.manageError == ""

    # Rebuild 503 -> unavailable message & indexStatus=unavailable.
    api.rebuild_mode = "503"
    bridge.rebuildIndexes()
    _pump_until(lambda: not bridge.rebuildingIndexes and "unavailable" in bridge.manageError.lower())
    assert bridge.indexStatus == "unavailable"

    # Rebuild 500 -> error message.
    api.rebuild_mode = "500"
    bridge.rebuildIndexes()
    _pump_until(lambda: not bridge.rebuildingIndexes and "failed" in bridge.manageError.lower())

    # Overlap guard + stale rejection on disconnect.
    api.rebuild_mode = "ok"
    api.block = True
    api.gate.clear()
    before_rb = api.rebuild_calls
    bridge.rebuildIndexes()
    bridge.rebuildIndexes()
    assert bridge.rebuildingIndexes is True
    assert api.rebuild_calls == before_rb + 1

    old_rb_id = bridge._rebuild_request_id
    bridge._apply_state_update(BackendState.STOPPED, "Stopped", 0)
    assert bridge.rebuildingIndexes is False
    assert "lost" in bridge.manageError.lower()
    bridge._apply_manage_result(old_rb_id, "rebuild", {"ok": True, "available": True, "indexed_docs": 99, "total_chunks": 99})
    assert "99 docs" not in bridge.manageStatus
    api.gate.set()
    bridge.shutdown()


def test_bridge_search_states_overlap_stale_disconnect_and_chat_isolation() -> None:
    import threading
    import time
    from desktop.api_client import ApiClientError

    _ensure_qt_app()

    class _FakeSearchApi:
        def __init__(self) -> None:
            self.calls = 0
            self.mode = "ok"
            self.block = False
            self.gate = threading.Event()

        def get_status(self):
            return {"status": "ok", "ready": True, "database_ready": True}

        def get_index_status(self):
            return {"available": True, "in_sync": True}

        def clear_credentials(self):
            return None

        def search_documents(self, query):
            self.calls += 1
            if self.block:
                self.gate.wait(timeout=2.0)
            if self.mode == "error":
                raise ApiClientError("Search failed at D:\\Knowgrid\\idx", status_code=503)
            if self.mode == "empty_library":
                return {"status": "empty_library", "degraded": False, "failed_sources": [], "warnings": [], "score_note": "", "results": []}
            return {
                "status": "degraded",
                "degraded": True,
                "failed_sources": ["bm25"],
                "warnings": ["BM25 unavailable."],
                "score_note": "rerank_score is an uncalibrated relevance score, not a probability",
                "results": [
                    {
                        "chunk_id": "c1",
                        "document_id": "d1",
                        "filename": "notes.pdf",
                        "page_number": 4,
                        "section_title": "Summary",
                        "text": "Found text from D:\\Knowgrid\\notes.pdf",
                        "vector_rank": 1,
                        "bm25_rank": None,
                        "rrf_score": 0.0163,
                        "rerank_score": None,
                    }
                ],
            }

    api = _FakeSearchApi()
    bridge = AppBridge(api_client=api)  # type: ignore[arg-type]

    def _pump_until(pred, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            QCoreApplication.processEvents()
            if pred():
                return
            time.sleep(0.01)

    # Seed Chat state to confirm Search stays independent.
    bridge._set_chat_answer("Existing chat answer.")

    # Disconnected rejects search.
    bridge.searchDocuments("query")
    assert "not connected" in bridge.searchError.lower()
    assert api.calls == 0

    bridge._apply_state_update(BackendState.RUNNING, "Connected", 9050)
    QCoreApplication.processEvents()

    # Blank query rejected.
    bridge.searchDocuments("   ")
    assert "enter a search query" in bridge.searchError.lower()

    # Degraded result populates results + warning + scoreNote + redacts path.
    bridge.searchDocuments("notes")
    _pump_until(lambda: not bridge.searching and len(bridge.searchResults) == 1)
    assert bridge.searchStatus == "degraded"
    assert "bm25" in bridge.searchWarning.lower()
    assert "uncalibrated" in bridge.searchScoreNote.lower()
    assert "D:\\Knowgrid" not in bridge.searchResults[0]["text"]
    assert bridge.chatAnswer == "Existing chat answer."

    # Empty library state.
    api.mode = "empty_library"
    bridge.searchDocuments("notes")
    _pump_until(lambda: not bridge.searching and bridge.searchStatus == "empty_library")
    assert bridge.searchResults == []

    # Error state.
    api.mode = "error"
    bridge.searchDocuments("notes")
    _pump_until(lambda: not bridge.searching and bridge.searchError != "")
    assert "D:\\Knowgrid" not in bridge.searchError
    assert "[PATH]" in bridge.searchError

    # Overlap guard + clearSearch stale rejection.
    api.mode = "ok"
    api.block = True
    api.gate.clear()
    before = api.calls
    bridge.searchDocuments("first")
    bridge.searchDocuments("second")
    assert bridge.searching is True
    assert api.calls == before + 1

    old_id = bridge._search_request_id
    bridge.clearSearch()
    assert bridge.searching is False
    assert bridge.searchResults == []
    bridge._apply_search_result(old_id, {"ok": True, "status": "ok", "results": [{"chunk_id": "STALE"}]})
    assert bridge.searchResults == []

    # Disconnect during active search.
    bridge.searchDocuments("disconnect")
    assert bridge.searching is True
    bridge._apply_state_update(BackendState.STOPPED, "Stopped", 0)
    assert bridge.searching is False
    assert "lost" in bridge.searchError.lower()
    assert bridge.chatAnswer == "Existing chat answer."
    api.gate.set()
    bridge.shutdown()
