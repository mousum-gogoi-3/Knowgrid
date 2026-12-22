"""Isolated Stage G headless QML tests for conversation history UI."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

from PySide6.QtCore import QCoreApplication, QObject, QUrl, qInstallMessageHandler
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine, QQmlComponent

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


def _load_chat_page(bridge: AppBridge) -> tuple[QQmlApplicationEngine, QQmlComponent, QObject]:
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("appBridge", bridge)
    comp = QQmlComponent(engine, QUrl.fromLocalFile(str(QML_DIR / "ChatPage.qml")))
    assert comp.status() == QQmlComponent.Status.Ready, [e.toString() for e in comp.errors()]
    page = comp.create()
    assert page is not None
    QCoreApplication.processEvents()
    return engine, comp, page


def test_chat_page_history_controls_empty_state_and_no_style_warnings() -> None:
    _ensure_qt_app()
    msgs: list[str] = []
    prev = qInstallMessageHandler(lambda _m, _c, s: msgs.append(s))
    bridge = AppBridge()
    engine = comp = None
    try:
        engine, comp, page = _load_chat_page(bridge)
        bad = [m for m in msgs if "does not support customization" in m]
        assert not bad, bad

        history_toggle = page.findChild(QObject, "historyToggleButton")
        new_chat_btn = page.findChild(QObject, "newChatButton")
        history_panel = page.findChild(QObject, "historyPanel")
        rename_dialog = page.findChild(QObject, "renameChatDialog")
        delete_dialog = page.findChild(QObject, "deleteChatDialog")
        assert history_toggle is not None
        assert new_chat_btn is not None
        assert history_panel is not None
        assert rename_dialog is not None
        assert delete_dialog is not None

        assert page.property("historyOpen") is False
        history_toggle.clicked.emit()
        QCoreApplication.processEvents()
        assert page.property("historyOpen") is True

        # Empty interrupted assistant placeholder displays approved message & disables Copy.
        copy_btn = page.findChild(QObject, "copyAnswerButton")
        answer_text = page.findChild(QObject, "answerText")
        bridge._set_chat_answer("")
        bridge._set_chat_incomplete(True)
        bridge._set_chat_verification_status("incomplete")
        QCoreApplication.processEvents()
        assert answer_text.property("text") == "(Generation interrupted before output.)"
        assert copy_btn.property("enabled") is False

        # Partial interrupted assistant output remains visible & copyable.
        bridge._set_chat_answer("Partial output.")
        QCoreApplication.processEvents()
        assert answer_text.property("text") == "Partial output."
        assert copy_btn.property("enabled") is True
    finally:
        qInstallMessageHandler(prev)
        bridge.shutdown()
        del comp
        del engine


def test_chat_page_new_chat_open_rename_delete_flow() -> None:
    _ensure_qt_app()

    class _FakeHistoryApi:
        def __init__(self) -> None:
            self.renamed: list[tuple[str, str]] = []
            self.deleted: list[str] = []

        def get_status(self):
            return {"status": "ok", "ready": True, "database_ready": True}

        def get_index_status(self):
            return {"available": False, "in_sync": None}

        def clear_credentials(self):
            return None

        def list_chats(self):
            return {
                "chats": [
                    {"id": "c1", "title": "First", "message_count": 2, "updated_at": "2026-12-22T12:00:00+00:00"},
                    {"id": "c-empty", "title": "Empty", "message_count": 0, "updated_at": "2026-12-22T11:00:00+00:00"},
                ],
                "total": 2,
            }

        def get_chat_messages(self, chat_id):
            if chat_id == "c-empty":
                return {"chat": {"id": "c-empty", "title": "Empty", "message_count": 0}, "messages": []}
            return {
                "chat": {"id": "c1", "title": "First", "message_count": 2},
                "messages": [
                    {"id": "u1", "chat_id": "c1", "role": "user", "content": "Hello", "citations": [], "warnings": {}},
                    {"id": "a1", "chat_id": "c1", "role": "assistant", "content": "", "verification_status": "incomplete", "citations": [], "warnings": {}},
                ],
            }

        def rename_chat(self, chat_id, title):
            self.renamed.append((chat_id, title))
            return {"id": chat_id, "title": title}

        def delete_chat(self, chat_id):
            self.deleted.append(chat_id)
            return {"id": chat_id, "status": "deleted"}

    api = _FakeHistoryApi()
    bridge = AppBridge(api_client=api)  # type: ignore[arg-type]
    engine, comp, page = _load_chat_page(bridge)
    try:
        bridge._apply_state_update(BackendState.RUNNING, "Connected", 9040)
        QCoreApplication.processEvents()

        # Refresh populates both normal & empty chat entries (Stage F L-1).
        bridge.refreshChats()
        _pump_until(lambda: len(bridge.chats) == 2)

        # Open c1 with empty incomplete assistant message.
        bridge.openChat("c1")
        _pump_until(lambda: bridge.activeChatId == "c1" and len(bridge.chatMessages) == 2)
        assert page.messageDisplayText(bridge.chatMessages[1]) == "(Generation interrupted before output.)"

        # New Chat button uses appBridge.newChat() (Stage F L-3) and resets activeChatId.
        new_chat_btn = page.findChild(QObject, "newChatButton")
        new_chat_btn.clicked.emit()
        QCoreApplication.processEvents()
        assert bridge.activeChatId == ""
        assert bridge.chatMessages == []

        # Rename & delete active chat flow.
        bridge.openChat("c1")
        _pump_until(lambda: bridge.activeChatId == "c1")
        bridge.renameChat("c1", "Renamed First")
        _pump_until(lambda: api.renamed == [("c1", "Renamed First")])
        bridge.deleteChat("c1")
        _pump_until(lambda: bridge.activeChatId == "" and api.deleted == ["c1"])
        assert bridge.chatAnswer == ""
    finally:
        bridge.shutdown()
        del comp
        del engine
