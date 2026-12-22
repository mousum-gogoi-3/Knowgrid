"""Focused tests for Step 14B: Copy Answer and selectable answer text."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

from PySide6.QtCore import QCoreApplication, QObject, QUrl, qInstallMessageHandler
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine, QQmlComponent

from desktop.bridge import AppBridge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QML_DIR = PROJECT_ROOT / "desktop" / "qml"


def _ensure_qt_app() -> QGuiApplication:
    app = QGuiApplication.instance()
    if app is None:
        app = QGuiApplication([])
    return app  # type: ignore[return-value]


def _load_chat_page(bridge: AppBridge) -> tuple[QQmlApplicationEngine, QQmlComponent, QObject]:
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("appBridge", bridge)
    comp = QQmlComponent(engine, QUrl.fromLocalFile(str(QML_DIR / "ChatPage.qml")))
    assert comp.status() == QQmlComponent.Status.Ready, [e.toString() for e in comp.errors()]
    page = comp.create()
    assert page is not None
    QCoreApplication.processEvents()
    return engine, comp, page


def test_bridge_copy_to_clipboard_valid_empty_and_multiline() -> None:
    app = _ensure_qt_app()
    clipboard = app.clipboard()
    assert clipboard is not None
    clipboard.setText("initial")

    bridge = AppBridge()
    try:
        assert bridge.copyToClipboard("") is False
        assert clipboard.text() == "initial"

        assert bridge.copyToClipboard("   \n\t  ") is False
        assert clipboard.text() == "initial"

        assert bridge.copyToClipboard(None) is False  # type: ignore[arg-type]
        assert clipboard.text() == "initial"

        multiline = "Line 1 [1]\nLine 2: details.\n\nLine 3."
        assert bridge.copyToClipboard(multiline) is True
        assert clipboard.text() == multiline
    finally:
        bridge.shutdown()


def test_chat_page_selectable_text_and_copy_answer_button() -> None:
    app = _ensure_qt_app()
    clipboard = app.clipboard()
    assert clipboard is not None
    clipboard.setText("old")

    bridge = AppBridge()
    engine, comp, page = _load_chat_page(bridge)
    try:
        answer_text = page.findChild(QObject, "answerText")
        copy_btn = page.findChild(QObject, "copyAnswerButton")
        assert answer_text is not None
        assert copy_btn is not None

        assert answer_text.property("readOnly") is True
        assert answer_text.property("selectByMouse") is True
        assert answer_text.property("selectByKeyboard") is True
        qml_text = (QML_DIR / "ChatPage.qml").read_text(encoding="utf-8")
        assert "textFormat: TextEdit.PlainText" in qml_text

        # Empty answer keeps Copy Answer disabled.
        assert copy_btn.property("enabled") is False
        assert copy_btn.property("text") == "Copy Answer"

        answer = "First line [1].\nSecond line with details."
        bridge._chat_citations = [
            {
                "index": 1,
                "document_id": "d1",
                "chunk_id": "c1",
                "filename": "hidden_meta.pdf",
                "page_number": 2,
                "section_title": "Sec",
                "snippet": "CITATION SNIPPET MUST NOT BE COPIED",
            }
        ]
        bridge.chatCitationsChanged.emit()
        bridge._set_chat_answer(answer)
        QCoreApplication.processEvents()

        assert copy_btn.property("enabled") is True
        assert answer_text.property("text") == answer

        copy_btn.clicked.emit()
        QCoreApplication.processEvents()
        assert clipboard.text() == answer
        assert "CITATION SNIPPET" not in clipboard.text()
        assert "hidden_meta.pdf" not in clipboard.text()
        assert page.property("answerCopied") is True
        assert copy_btn.property("text") == "Copied!"

        # Clearing answer resets feedback and disables button.
        bridge.clearChat()
        QCoreApplication.processEvents()
        assert page.property("answerCopied") is False
        assert copy_btn.property("enabled") is False
        assert copy_btn.property("text") == "Copy Answer"
    finally:
        bridge.shutdown()
        del comp
        del engine


def test_chat_page_context_menu_copy_selected_copy_all_and_select_all() -> None:
    app = _ensure_qt_app()
    clipboard = app.clipboard()
    assert clipboard is not None
    clipboard.setText("")

    bridge = AppBridge()
    engine, comp, page = _load_chat_page(bridge)
    try:
        answer_text = page.findChild(QObject, "answerText")
        copy_item = page.findChild(QObject, "copyMenuItem")
        select_all_item = page.findChild(QObject, "selectAllMenuItem")
        assert answer_text is not None
        assert copy_item is not None
        assert select_all_item is not None

        # Disabled when no answer exists.
        assert copy_item.property("enabled") is False
        assert select_all_item.property("enabled") is False

        answer = "Alpha beta gamma.\nDelta epsilon."
        bridge._set_chat_answer(answer)
        QCoreApplication.processEvents()

        assert copy_item.property("enabled") is True
        assert select_all_item.property("enabled") is True

        # Context-menu Copy with no selection copies complete answer.
        answer_text.deselect()
        copy_item.triggered.emit()
        QCoreApplication.processEvents()
        assert clipboard.text() == answer

        # Context-menu Copy with partial selection copies ONLY the selection.
        answer_text.select(6, 10)  # "beta"
        assert answer_text.property("selectedText") == "beta"
        copy_item.triggered.emit()
        QCoreApplication.processEvents()
        assert clipboard.text() == "beta"

        # Context-menu Select All selects entire answer text.
        answer_text.deselect()
        select_all_item.triggered.emit()
        QCoreApplication.processEvents()
        assert answer_text.property("selectedText") == answer
    finally:
        bridge.shutdown()
        del comp
        del engine


def test_chat_page_no_style_customization_warnings() -> None:
    _ensure_qt_app()
    messages: list[str] = []
    prev_handler = qInstallMessageHandler(lambda _mode, _ctx, msg: messages.append(msg))
    bridge = AppBridge()
    engine = None
    try:
        engine, comp, _page = _load_chat_page(bridge)
        bad = [m for m in messages if "does not support customization" in m]
        assert not bad, bad
    finally:
        qInstallMessageHandler(prev_handler)
        bridge.shutdown()
        del comp
        del engine
