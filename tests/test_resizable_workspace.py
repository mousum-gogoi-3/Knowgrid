"""Focused Qt Quick geometry tests for the resizable Ask / RAG workspace."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

from PySide6.QtCore import QObject, QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine

from desktop.bridge import AppBridge


def _ensure_qapp() -> QGuiApplication:
    app = QGuiApplication.instance()
    if app is None:
        app = QGuiApplication([])
    return app  # type: ignore[return-value]


def _pump(ms: int = 80) -> None:
    app = _ensure_qapp()
    deadline = time.monotonic() + ms / 1000.0
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)


def _load_main_window():
    _ensure_qapp()
    engine = QQmlApplicationEngine()
    bridge = AppBridge()
    engine.rootContext().setContextProperty("appBridge", bridge)
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.load(QUrl.fromLocalFile(str(Path("D:/Knowgrid/desktop/qml/Main.qml"))))
    _pump(100)
    assert engine.rootObjects(), f"Main.qml failed to load: {warnings}"
    return engine, engine.rootObjects()[0], bridge, warnings


def test_split_views_present_and_handles_configured() -> None:
    engine, root, _bridge, warnings = _load_main_window()
    assert not warnings, f"Unexpected QML warnings: {warnings}"

    h_split = root.findChild(QObject, "workspaceSplitView")
    v_split = root.findChild(QObject, "chatVerticalSplitView")
    history = root.findChild(QObject, "historyPanel")
    workspace = root.findChild(QObject, "chatWorkspace")
    query_panel = root.findChild(QObject, "queryPanel")
    answer_area = root.findChild(QObject, "answerAreaContainer")

    assert h_split is not None
    assert v_split is not None
    assert history is not None
    assert workspace is not None
    assert query_panel is not None
    assert answer_area is not None

    qml_src = Path("D:/Knowgrid/desktop/qml/ChatPage.qml").read_text(encoding="utf-8")
    assert "Qt.SplitHCursor" in qml_src
    assert "Qt.SplitVCursor" in qml_src
    assert "SplitHandle.hovered" in qml_src
    assert "SplitHandle.pressed" in qml_src
    del engine


def test_history_open_closed_and_horizontal_constraints() -> None:
    engine, root, _bridge, _warnings = _load_main_window()
    h_split = root.findChild(QObject, "workspaceSplitView")
    history = root.findChild(QObject, "historyPanel")
    workspace = root.findChild(QObject, "chatWorkspace")
    toggle_btn = root.findChild(QObject, "historyToggleButton")

    # Closed by default -> workspace fills available width.
    closed_workspace_w = float(workspace.property("width"))
    assert history.property("visible") is False
    assert closed_workspace_w >= float(h_split.property("width")) - 2.0

    # Open history -> both visible and non-overlapping.
    toggle_btn.clicked.emit()
    _pump(80)
    assert history.property("visible") is True
    hist_w = float(history.property("width"))
    ws_w = float(workspace.property("width"))
    assert hist_w >= 190.0
    assert hist_w <= max(190.0, min(460.0, float(h_split.property("width")) * 0.45)) + 2.0
    assert ws_w >= 380.0
    assert float(workspace.property("x")) >= float(history.property("x")) + hist_w - 1.0

    # Verify min/max constraints are bound on SplitView attached properties & enforced.
    qml_src = Path("D:/Knowgrid/desktop/qml/ChatPage.qml").read_text(encoding="utf-8")
    assert "SplitView.minimumWidth: 190" in qml_src
    assert "SplitView.maximumWidth: Math.max(190, Math.min(460, Math.floor(workspaceSplitView.width * 0.45)))" in qml_src
    assert "SplitView.minimumWidth: 380" in qml_src

    # Shrinking window to minimum width while History is open keeps both panes within bounds.
    root.setProperty("width", 860)
    _pump(80)
    assert float(history.property("width")) >= 190.0
    assert float(workspace.property("width")) >= 380.0
    max_allowed = max(190.0, min(460.0, float(h_split.property("width")) * 0.45))
    assert float(history.property("width")) <= max_allowed + 2.0
    assert float(workspace.property("x")) >= float(history.property("x")) + float(history.property("width")) - 1.0

    # Toggle closed again -> workspace reclaims width.
    root.setProperty("width", 1100)
    toggle_btn.clicked.emit()
    _pump(80)
    assert history.property("visible") is False
    assert float(workspace.property("width")) >= float(h_split.property("width")) - 2.0
    del engine


def test_query_answer_vertical_constraints_and_min_window_size() -> None:
    engine, root, _bridge, _warnings = _load_main_window()
    v_split = root.findChild(QObject, "chatVerticalSplitView")
    query_panel = root.findChild(QObject, "queryPanel")
    answer_area = root.findChild(QObject, "answerAreaContainer")
    history = root.findChild(QObject, "historyPanel")
    workspace = root.findChild(QObject, "chatWorkspace")
    toggle_btn = root.findChild(QObject, "historyToggleButton")

    # Initial minimum window size preserved.
    assert int(root.property("minimumWidth")) == 860
    assert int(root.property("minimumHeight")) == 560

    # Verify vertical SplitView constraints and non-overlapping layout.
    qml_src = Path("D:/Knowgrid/desktop/qml/ChatPage.qml").read_text(encoding="utf-8")
    assert "SplitView.minimumHeight: 112" in qml_src
    assert "SplitView.maximumHeight: Math.max(120, Math.floor(chatVerticalSplitView.height * 0.55))" in qml_src
    assert "SplitView.minimumHeight: 160" in qml_src

    assert float(query_panel.property("height")) >= 112.0
    assert float(answer_area.property("height")) >= 160.0
    assert float(answer_area.property("y")) >= float(query_panel.property("y")) + float(query_panel.property("height")) - 1.0

    # Shrink window to minimum dimensions with History open.
    toggle_btn.clicked.emit()
    root.setProperty("width", 860)
    root.setProperty("height", 560)
    _pump(100)
    assert float(history.property("width")) >= 190.0
    assert float(workspace.property("width")) >= 380.0
    assert float(v_split.property("width")) <= float(workspace.property("width")) + 0.5
    assert float(query_panel.property("width")) <= float(workspace.property("width")) + 0.5
    assert float(answer_area.property("width")) <= float(workspace.property("width")) + 0.5
    assert float(query_panel.property("height")) >= 112.0
    assert float(answer_area.property("height")) >= 160.0
    assert float(v_split.property("height")) >= 272.0
    del engine


def test_transcript_answer_vertical_splitter_and_zero_overflow() -> None:
    engine, root, bridge, warnings = _load_main_window()
    assert not warnings, f"Unexpected QML warnings: {warnings}"

    t_split = root.findChild(QObject, "transcriptAnswerSplitView")
    thread_frame = root.findChild(QObject, "threadFrame")
    ac_row = root.findChild(QObject, "answerCitationsRow")
    answer_area = root.findChild(QObject, "answerAreaContainer")
    toggle_btn = root.findChild(QObject, "historyToggleButton")

    assert t_split is not None
    assert thread_frame is not None
    assert ac_row is not None

    # No messages -> transcript hidden, Answer/Citations fills full height.
    assert thread_frame.property("visible") is False
    assert float(ac_row.property("height")) >= float(t_split.property("height")) - 1.0

    # Populate messages -> transcript visible above Answer/Citations.
    bridge._chat_messages = [
        {"id": "m1", "role": "user", "content": "Hello"},
        {"id": "m2", "role": "assistant", "content": "World", "verification_status": "unverified"},
    ]
    bridge.chatMessagesChanged.emit()
    _pump(100)
    assert thread_frame.property("visible") is True

    # Check constraints declared on SplitView.
    qml_src = Path("D:/Knowgrid/desktop/qml/ChatPage.qml").read_text(encoding="utf-8")
    assert "SplitView.minimumHeight: 60" in qml_src
    assert "SplitView.maximumHeight: Math.max(60, Math.floor(transcriptAnswerSplitView.height * 0.65))" in qml_src
    assert "SplitView.minimumHeight: 90" in qml_src

    # Verify zero horizontal/vertical overflow across all 4 required window sizes.
    for w, h, open_hist in [
        (860, 560, True),
        (860, 560, False),
        (1100, 720, True),
        (1400, 900, True),
    ]:
        if bool(root.findChild(QObject, "historyPanel").property("visible")) != open_hist:
            toggle_btn.clicked.emit()
        root.setProperty("width", w)
        root.setProperty("height", h)
        _pump(100)
        assert float(t_split.property("width")) <= float(answer_area.property("width")) + 0.5
        assert float(thread_frame.property("height")) >= 60.0
        assert float(ac_row.property("height")) >= 90.0
        assert float(ac_row.property("y")) >= float(thread_frame.property("y")) + float(thread_frame.property("height")) - 1.0
        assert float(ac_row.property("y")) + float(ac_row.property("height")) <= float(t_split.property("height")) + 1.0

    del engine
