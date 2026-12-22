"""Focused headless tests for Step 12B2B QML Desktop Shell."""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication, QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine, QQmlComponent

from desktop.backend_process import BackendProcess, BackendState
from desktop.bridge import AppBridge
from desktop.main import QML_MAIN_FILE, create_desktop_engine, main as desktop_main

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DESKTOP_DIR = PROJECT_ROOT / "desktop"
QML_DIR = DESKTOP_DIR / "qml"


def _ensure_qt_app() -> QGuiApplication:
    app = QGuiApplication.instance()
    if app is None:
        app = QGuiApplication([])
    return app  # type: ignore[return-value]


class _FakeBackendProcess:
    """Minimal in-memory stand-in for testing shell lifecycle without spawning."""

    def __init__(self) -> None:
        self.api_client = None
        self._on_state_change = None
        self.port: int | None = None
        self.start_calls = 0
        self.stop_calls = 0
        self.restart_calls = 0

    def start(self) -> bool:
        self.start_calls += 1
        self.port = 8765
        if self._on_state_change:
            self._on_state_change(BackendState.RUNNING, "Connected (127.0.0.1:8765)")
        return True

    def stop(self) -> None:
        self.stop_calls += 1
        self.port = None
        if self._on_state_change:
            self._on_state_change(BackendState.STOPPED, "Backend stopped.")

    def restart(self) -> bool:
        self.restart_calls += 1
        self.port = 8766
        if self._on_state_change:
            self._on_state_change(BackendState.RUNNING, "Connected (127.0.0.1:8766)")
        return True


def test_desktop_py_files_have_no_backend_imports() -> None:
    for path in sorted(DESKTOP_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("backend"), f"{path}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("backend"), f"{path}: {node.module}"


def test_qml_files_contain_no_token_or_backend_references() -> None:
    qml_files = sorted(QML_DIR.rglob("*.qml"))
    assert {p.name for p in qml_files} == {
        "Main.qml",
        "ChatPage.qml",
        "SearchPage.qml",
        "SourceLibraryPage.qml",
        "StatusBadge.qml",
        "ConfirmDialog.qml",
    }
    forbidden_re = re.compile(r"\b(KNOWGRID_AUTH_TOKEN|X-Knowgrid-Token|auth_token|backend\.)\b", re.I)
    for path in qml_files:
        text = path.read_text(encoding="utf-8")
        assert forbidden_re.search(text) is None, f"Forbidden reference in {path.name}"
        assert "token" not in text.lower(), f"Token reference in {path.name}"


def test_each_qml_file_compiles_cleanly() -> None:
    _ensure_qt_app()
    engine = QQmlApplicationEngine()
    bridge = AppBridge(backend_process=_FakeBackendProcess())  # type: ignore[arg-type]
    engine.rootContext().setContextProperty("appBridge", bridge)

    for qml_name in ("StatusBadge.qml", "ChatPage.qml", "SearchPage.qml", "SourceLibraryPage.qml", "Main.qml"):
        component = QQmlComponent(engine, QUrl.fromLocalFile(str(QML_DIR / qml_name)))
        assert component.status() == QQmlComponent.Status.Ready, (
            f"{qml_name} failed: {[e.toString() for e in component.errors()]}"
        )


def test_launcher_exposes_bridge_switches_pages_and_binds_states() -> None:
    qt_app = _ensure_qt_app()
    fake_bp = _FakeBackendProcess()
    bridge = AppBridge(backend_process=fake_bp)  # type: ignore[arg-type]

    _, engine, returned_bridge = create_desktop_engine(
        app=qt_app,
        qml_file=QML_MAIN_FILE,
        backend_process=fake_bp,  # type: ignore[arg-type]
        bridge=bridge,
        auto_start_backend=True,
    )
    try:
        assert returned_bridge is bridge
        assert engine.rootContext().contextProperty("appBridge") is bridge

        root = engine.rootObjects()[0]
        assert root.property("title") == "Knowgrid"
        assert root.property("width") == 1100
        assert root.property("height") == 720
        assert root.property("minimumWidth") == 860
        assert root.property("minimumHeight") == 560

        # Wait briefly for startBackend background thread to emit state update.
        for _ in range(40):
            QCoreApplication.processEvents()
            if bridge.backendState == BackendState.RUNNING:
                break
            os.sys.modules["time"].sleep(0.02)

        assert fake_bp.start_calls == 1
        assert bridge.connected is True
        assert bridge.backendPort == 8765
        assert "127.0.0.1:8765" in root.connectionLabel()
        assert root.showBanner() is False

        # Switch all three pages in StackLayout.
        for idx in (0, 1, 2, 0):
            root.setProperty("currentPage", idx)
            QCoreApplication.processEvents()
            assert root.property("currentPage") == idx

        # Drive restarting and error states.
        bridge._on_backend_state_change(BackendState.RESTARTING, "Backend exited unexpectedly. Restarting…")
        QCoreApplication.processEvents()
        assert root.showBanner() is True

        bridge._on_backend_state_change(BackendState.ERROR, "Backend stopped unexpectedly.")
        QCoreApplication.processEvents()
        assert root.showBanner() is True
        assert bridge.errorMessage == "Backend stopped unexpectedly."

        bridge.clearError()
        QCoreApplication.processEvents()
        assert bridge.errorMessage == ""
    finally:
        bridge.shutdown()
        QCoreApplication.processEvents()
        assert fake_bp.stop_calls >= 1


def test_qml_load_failure_shuts_down_bridge_without_starting_backend(tmp_path: Path) -> None:
    qt_app = _ensure_qt_app()
    fake_bp = _FakeBackendProcess()
    bridge = AppBridge(backend_process=fake_bp)  # type: ignore[arg-type]
    bad_qml = tmp_path / "Broken.qml"
    bad_qml.write_text("import QtQuick\nItem { invalid syntax !!! }\n", encoding="utf-8")

    with pytest.raises(RuntimeError):
        create_desktop_engine(
            app=qt_app,
            qml_file=bad_qml,
            backend_process=fake_bp,  # type: ignore[arg-type]
            bridge=bridge,
            auto_start_backend=True,
        )

    assert fake_bp.start_calls == 0
    assert fake_bp.stop_calls == 1


def test_desktop_main_returns_nonzero_on_qml_error(tmp_path: Path) -> None:
    bad_qml = tmp_path / "Missing.qml"
    exit_code = desktop_main(qml_file=bad_qml, auto_start_backend=False)
    assert exit_code == 1


def test_qml_status_badges_and_source_library_states() -> None:
    class _StubApiClient:
        def get_status(self):
            return {"status": "ok", "ready": True, "database_ready": True}

        def get_index_status(self):
            return {"available": True, "in_sync": False}

    qt_app = _ensure_qt_app()
    fake_bp = _FakeBackendProcess()
    bridge = AppBridge(backend_process=fake_bp, api_client=_StubApiClient())  # type: ignore[arg-type]

    _, engine, _ = create_desktop_engine(
        app=qt_app,
        qml_file=QML_MAIN_FILE,
        backend_process=fake_bp,  # type: ignore[arg-type]
        bridge=bridge,
        auto_start_backend=False,
    )
    try:
        root = engine.rootObjects()[0]
        assert root.dbBadgeText() == "DB: Unavailable"
        assert root.indexBadgeText() == "Index: Unavailable"

        # Simulate connected with ready DB and out_of_sync index.
        bridge._apply_state_update(BackendState.RUNNING, "Connected (127.0.0.1:8765)", 8765)
        import time
        for _ in range(40):
            QCoreApplication.processEvents()
            if bridge.databaseReady and bridge.indexStatus == "out_of_sync":
                break
            time.sleep(0.01)
        assert root.dbBadgeText() == "DB: Ready"
        assert root.indexBadgeText() == "Index: Out of Sync"

        # Populate a pending doc and verify SourceLibraryPage reports it.
        bridge._apply_library_update(
            {
                "ok": True,
                "documents": [
                    {
                        "id": "d1",
                        "original_filename": "report.pdf",
                        "file_type": "pdf",
                        "file_size_bytes": 2048,
                        "status": "pending",
                        "chunk_count": 0,
                        "error_message": "",
                    }
                ],
                "quota": {
                    "file_count": 1,
                    "max_files": 500,
                    "total_bytes": 2048,
                    "max_bytes": 1073741824,
                    "remaining_bytes": 1073739776,
                },
                "index_status": "in_sync",
                "refreshed_at": "12:00:00",
            }
        )
        QCoreApplication.processEvents()
        assert root.indexBadgeText() == "Index: In Sync"
        assert len(bridge.documents) == 1
        assert bridge.lastRefreshedAt == "12:00:00"
    finally:
        bridge.shutdown()
        QCoreApplication.processEvents()


def test_chat_page_verification_badge_helper() -> None:
    qt_app = _ensure_qt_app()
    fake_bp = _FakeBackendProcess()
    bridge = AppBridge(backend_process=fake_bp)  # type: ignore[arg-type]

    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("appBridge", bridge)
    comp = QQmlComponent(engine, QUrl.fromLocalFile(str(QML_DIR / "ChatPage.qml")))
    assert comp.status() == QQmlComponent.Status.Ready, [e.toString() for e in comp.errors()]
    page = comp.create()
    try:
        assert page.verificationBadgeText() == "Unverified"

        bridge._set_chat_verification_status("supported")
        assert page.verificationBadgeText() == "Supported"

        bridge._set_chat_verification_status("partially_supported")
        assert page.verificationBadgeText() == "Partially Supported"

        bridge._set_chat_verification_status("unsupported")
        assert page.verificationBadgeText() == "Unsupported"

        bridge._set_chat_verification_status("conflicting")
        assert page.verificationBadgeText() == "Conflicting Evidence"

        bridge._set_chat_verification_status("supported")
        bridge._set_chat_incomplete(True)
        assert page.verificationBadgeText() == "Incomplete & Unverified"
    finally:
        bridge.shutdown()


def test_source_library_page_file_dialog_and_upload_states() -> None:
    _ensure_qt_app()
    fake_bp = _FakeBackendProcess()
    bridge = AppBridge(backend_process=fake_bp)  # type: ignore[arg-type]

    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("appBridge", bridge)
    comp = QQmlComponent(engine, QUrl.fromLocalFile(str(QML_DIR / "SourceLibraryPage.qml")))
    assert comp.status() == QQmlComponent.Status.Ready, [e.toString() for e in comp.errors()]
    page = comp.create()
    try:
        qml_text = (QML_DIR / "SourceLibraryPage.qml").read_text(encoding="utf-8")
        assert "import QtQuick.Dialogs" in qml_text
        assert "FileDialog" in qml_text
        assert "*.pdf *.txt *.docx" in qml_text
        assert "appBridge.uploadDocument" in qml_text

        bridge._set_uploading(True)
        bridge._set_upload_status("Uploading report.pdf…")
        assert bridge.uploading is True
        assert bridge.uploadStatus == "Uploading report.pdf…"

        bridge._set_uploading(False)
        bridge._set_upload_error("Duplicate document already exists.")
        assert bridge.uploadError == "Duplicate document already exists."
        assert page is not None
    finally:
        bridge.shutdown()


def test_source_library_page_management_dialogs_and_states() -> None:
    _ensure_qt_app()
    fake_bp = _FakeBackendProcess()
    bridge = AppBridge(backend_process=fake_bp)  # type: ignore[arg-type]

    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("appBridge", bridge)
    comp = QQmlComponent(engine, QUrl.fromLocalFile(str(QML_DIR / "SourceLibraryPage.qml")))
    assert comp.status() == QQmlComponent.Status.Ready, [e.toString() for e in comp.errors()]
    page = comp.create()
    try:
        qml_text = (QML_DIR / "SourceLibraryPage.qml").read_text(encoding="utf-8")
        assert "deleteConfirmDialog" in qml_text
        assert "replaceFileDialog" in qml_text
        assert "rebuildConfirmDialog" in qml_text
        assert "appBridge.deleteDocument" in qml_text
        assert "appBridge.replaceDocument" in qml_text
        assert "appBridge.rebuildIndexes" in qml_text

        bridge._set_managing_document(True)
        assert bridge.managingDocument is True
        bridge._set_rebuilding_indexes(True)
        assert bridge.rebuildingIndexes is True
        bridge._set_manage_status("Deleted from library, but index/file cleanup is pending.")
        assert "pending" in bridge.manageStatus
        bridge._set_manage_error("Index rebuild unavailable.")
        assert "unavailable" in bridge.manageError.lower()
        assert page is not None
    finally:
        bridge.shutdown()


def test_search_page_compiles_and_binds_states() -> None:
    _ensure_qt_app()
    fake_bp = _FakeBackendProcess()
    bridge = AppBridge(backend_process=fake_bp)  # type: ignore[arg-type]

    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("appBridge", bridge)
    comp = QQmlComponent(engine, QUrl.fromLocalFile(str(QML_DIR / "SearchPage.qml")))
    assert comp.status() == QQmlComponent.Status.Ready, [e.toString() for e in comp.errors()]
    page = comp.create()
    try:
        assert page.formatScore(0.03219, 4) == "0.0322"
        assert page.formatScore(None, 3) == "N/A"
        qml_text = (QML_DIR / "SearchPage.qml").read_text(encoding="utf-8")
        assert "onAccepted" in qml_text
        assert "appBridge.searchDocuments" in qml_text
        assert "appBridge.clearSearch" in qml_text
        assert "appBridge.searchScoreNote" in qml_text
        assert "empty_library" in qml_text
    finally:
        bridge.shutdown()


def test_default_style_basic_no_warnings_and_inputs_accept_typing() -> None:
    """Verify default Basic style in a fresh subprocess so Qt caches do not mask warnings."""
    import subprocess
    import sys

    script = (
        "import os\n"
        "os.environ['QT_QPA_PLATFORM'] = 'offscreen'\n"
        "os.environ.pop('QT_QUICK_CONTROLS_STYLE', None)\n"
        "from PySide6.QtCore import Qt, qInstallMessageHandler\n"
        "from PySide6.QtGui import QGuiApplication, QKeyEvent\n"
        "from PySide6.QtQuick import QQuickItem\n"
        "from desktop.main import create_desktop_engine\n"
        "msgs = []\n"
        "qInstallMessageHandler(lambda _m, _c, s: msgs.append(s))\n"
        "qt_app, engine, bridge = create_desktop_engine(auto_start_backend=False)\n"
        "try:\n"
        "    assert os.environ.get('QT_QUICK_CONTROLS_STYLE') == 'Basic'\n"
        "    bad = [m for m in msgs if 'does not support customization' in m]\n"
        "    assert not bad, bad\n"
        "    root = engine.rootObjects()[0]\n"
        "    found = []\n"
        "    def walk(item):\n"
        "        cls = item.metaObject().className()\n"
        "        if 'TextArea' in cls or 'TextField' in cls:\n"
        "            assert item.property('enabled') is True\n"
        "            assert item.property('readOnly') is False\n"
        "            assert item.property('color').name().lower() == '#111827'\n"
        "            assert item.property('placeholderTextColor').name().lower() == '#6b7280'\n"
        "            item.forceActiveFocus()\n"
        "            ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_A, Qt.KeyboardModifier.NoModifier, 'a')\n"
        "            QGuiApplication.sendEvent(item, ev)\n"
        "            assert item.property('text') == 'a'\n"
        "            found.append(cls)\n"
        "        for ch in item.childItems():\n"
        "            walk(ch)\n"
        "    walk(root.property('contentItem'))\n"
        "    assert any('TextArea' in c for c in found)\n"
        "    assert any('TextField' in c for c in found)\n"
        "finally:\n"
        "    bridge.shutdown()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_explicit_qt_quick_controls_style_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QUICK_CONTROLS_STYLE", "Fusion")
    qt_app = _ensure_qt_app()
    fake_bp = _FakeBackendProcess()
    bridge = AppBridge(backend_process=fake_bp)  # type: ignore[arg-type]
    _, _, _ = create_desktop_engine(
        app=qt_app,
        qml_file=QML_MAIN_FILE,
        backend_process=fake_bp,  # type: ignore[arg-type]
        bridge=bridge,
        auto_start_backend=False,
    )
    try:
        assert os.environ.get("QT_QUICK_CONTROLS_STYLE") == "Fusion"
    finally:
        bridge.shutdown()
