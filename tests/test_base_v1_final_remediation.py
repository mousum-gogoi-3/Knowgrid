"""Focused isolated tests for Base V1.0 final remediation (Issues 1–6)."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

from fastapi.testclient import TestClient
from PySide6.QtCore import QCoreApplication, QObject, Qt, QUrl
from PySide6.QtGui import QGuiApplication, QKeyEvent
from PySide6.QtQml import QQmlApplicationEngine, QQmlComponent

from backend.auth import TOKEN_HEADER_NAME, generate_launch_token
from backend.db import Database
from backend.main import create_app
from config.paths import AppPaths
from desktop.api_client import ApiClientError
from desktop.backend_process import BackendState
from desktop.bridge import AppBridge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QML_DIR = PROJECT_ROOT / "desktop" / "qml"


def _ensure_qt_app() -> QGuiApplication:
    app = QGuiApplication.instance()
    if app is None:
        app = QGuiApplication([])
    return app  # type: ignore[return-value]


def _pump_until(pred, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if pred():
            return
        time.sleep(0.01)


def test_issue1_and_issue5_repeat_after_server_error_and_empty_answer_error() -> None:
    _ensure_qt_app()

    class _FakeApi:
        def __init__(self) -> None:
            self.ids: list[str | None] = []
            self.mode = "409"

        def get_status(self):
            return {"status": "ok", "ready": True, "database_ready": True}

        def get_index_status(self):
            return {"available": False, "in_sync": None}

        def clear_credentials(self):
            return None

        def create_chat(self, title=None):
            return {"id": "c1", "title": title or "Chat", "message_count": 0}

        def list_chats(self):
            return {"chats": [{"id": "c1", "title": "Chat", "message_count": 2}], "total": 1}

        def stream_rag_generate(self, query, *, cancel_event, on_event, cancel_handle=None, chat_id=None, client_request_id=None):
            self.ids.append(client_request_id)
            if self.mode == "409":
                raise ApiClientError("Duplicate request already recorded.", status_code=409)
            if self.mode == "empty":
                on_event("meta", {"chat_id": chat_id, "citations": []})
                on_event("done", {"status": "complete", "verification_status": "unverified"})
                return
            on_event("meta", {"chat_id": chat_id, "citations": []})
            on_event("token", {"delta": "OK answer."})
            on_event("done", {"status": "complete", "verification_status": "unverified"})

    api = _FakeApi()
    bridge = AppBridge(api_client=api)  # type: ignore[arg-type]
    bridge._apply_state_update(BackendState.RUNNING, "Connected", 9060)
    QCoreApplication.processEvents()

    # Definitive 409 error clears pending client_request_id -> next identical Ask uses a NEW UUID.
    bridge.askQuestion("Same query")
    _pump_until(lambda: not bridge.chatStreaming and not bridge._chat_in_flight)
    assert "duplicate" in bridge.chatError.lower()

    api.mode = "empty"
    bridge.askQuestion("Same query")
    _pump_until(lambda: not bridge.chatStreaming and not bridge._chat_in_flight)
    assert api.ids[0] != api.ids[1]
    # Issue 5: Empty complete answer surfaces explicit error rather than blank silence.
    assert "no answer text" in bridge.chatError.lower()

    api.mode = "ok"
    bridge.askQuestion("Same query")
    _pump_until(lambda: not bridge.chatStreaming and bridge.chatAnswer == "OK answer.")
    assert api.ids[1] != api.ids[2]
    assert bridge.chatError == ""
    bridge.shutdown()


def test_issue2_open_document_auth_validation_and_traversal_blocked(tmp_path: Path, monkeypatch) -> None:
    token = generate_launch_token()
    paths = AppPaths.from_root(tmp_path)
    paths.source_library_dir.mkdir(parents=True, exist_ok=True)
    valid_file = paths.source_library_dir / "sample.pdf"
    valid_file.write_bytes(b"%PDF-1.4\n%test\n")

    opened: list[str] = []
    monkeypatch.setattr(os, "startfile", lambda p: opened.append(p), raising=False)

    app = create_app(auth_token=token, db_path=paths.sqlite_db, paths=paths)
    headers = {TOKEN_HEADER_NAME: token}
    with TestClient(app) as client:
        db: Database = app.state.database
        now = "2026-12-22T00:00:00+00:00"
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO documents (id, original_filename, relative_path, file_type, file_size_bytes, status, created_at, updated_at) "
                "VALUES ('d-ok', 'sample.pdf', 'data/source_library/sample.pdf', 'pdf', 14, 'active', ?, ?)",
                (now, now),
            )
            conn.execute(
                "INSERT INTO documents (id, original_filename, relative_path, file_type, file_size_bytes, status, created_at, updated_at) "
                "VALUES ('d-evil', 'evil.pdf', '../../Windows/System32/drivers/etc/hosts', 'pdf', 14, 'active', ?, ?)",
                (now, now),
            )
            conn.execute(
                "INSERT INTO documents (id, original_filename, relative_path, file_type, file_size_bytes, status, created_at, updated_at) "
                "VALUES ('d-del', 'gone.pdf', 'data/source_library/sample.pdf', 'pdf', 14, 'deleted', ?, ?)",
                (now, now),
            )

        assert client.post("/api/v1/documents/d-ok/open").status_code == 401
        assert client.post("/api/v1/documents/missing/open", headers=headers).status_code == 404
        assert client.post("/api/v1/documents/d-del/open", headers=headers).status_code == 404
        assert client.post("/api/v1/documents/d-evil/open", headers=headers).status_code == 403

        r_ok = client.post("/api/v1/documents/d-ok/open", headers=headers)
        assert r_ok.status_code == 200
        assert r_ok.json() == {"id": "d-ok", "status": "opened"}
        assert opened == [str(valid_file.resolve())]


def test_issue4_shutdown_endpoint_requires_auth_and_invokes_callback(tmp_path: Path) -> None:
    token = generate_launch_token()
    paths = AppPaths.from_root(tmp_path)
    app = create_app(auth_token=token, db_path=paths.sqlite_db, paths=paths)
    called: list[bool] = []
    app.state.shutdown_callback = lambda: called.append(True)
    with TestClient(app) as client:
        assert client.post("/api/v1/shutdown").status_code == 401
        assert called == []
        r_ok = client.post("/api/v1/shutdown", headers={TOKEN_HEADER_NAME: token})
        assert r_ok.status_code == 200
        assert r_ok.json() == {"status": "shutdown_requested"}
        assert called == [True]


def test_issue3_and_issue6_dialogs_contrast_and_enter_shift_enter() -> None:
    qt_app = _ensure_qt_app()

    class _CountingApi:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def get_status(self):
            return {"status": "ok", "ready": True, "database_ready": True}

        def get_index_status(self):
            return {"available": False, "in_sync": None}

        def clear_credentials(self):
            return None

        def stream_rag_generate(self, query, *, cancel_event, on_event):
            self.queries.append(query)
            on_event("meta", {"citations": []})
            on_event("token", {"delta": "Hi"})
            on_event("done", {"status": "complete", "verification_status": "unverified"})

    api = _CountingApi()
    bridge = AppBridge(api_client=api)  # type: ignore[arg-type]
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("appBridge", bridge)
    comp = QQmlComponent(engine, QUrl.fromLocalFile(str(QML_DIR / "ChatPage.qml")))
    assert comp.status() == QQmlComponent.Status.Ready, [e.toString() for e in comp.errors()]
    page = comp.create()
    try:
        # Issue 3: explicit white background on both dialogs.
        qml_text = (QML_DIR / "ChatPage.qml").read_text(encoding="utf-8")
        assert qml_text.count('color: "#FFFFFF"') >= 4

        bridge._apply_state_update(BackendState.RUNNING, "Connected", 9070)
        QCoreApplication.processEvents()

        q_input = page.findChild(QObject, "questionInput")
        assert q_input is not None
        q_input.forceActiveFocus()

        # Empty Enter does not submit.
        ev_enter = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier, "\r")
        qt_app.sendEvent(q_input, ev_enter)
        QCoreApplication.processEvents()
        assert api.queries == []

        # Shift+Enter inserts newline without submitting.
        q_input.setProperty("text", "Line1")
        ev_shift = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier, "\r")
        qt_app.sendEvent(q_input, ev_shift)
        QCoreApplication.processEvents()
        assert "\n" in q_input.property("text")
        assert api.queries == []

        # Enter submits exactly once.
        ev_submit = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier, "\r")
        qt_app.sendEvent(q_input, ev_submit)
        _pump_until(lambda: len(api.queries) == 1)
        assert api.queries == ["Line1"]
    finally:
        bridge.shutdown()
        del comp
        del engine
