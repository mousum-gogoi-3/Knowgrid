"""Knowgrid Base V1 desktop shell entry point (Step 12B2B).

Boundary rules:
- Zero imports from ``backend.*``.
- Communicates with the local FastAPI backend exclusively through ``AppBridge``
  and ``BackendProcess``.
- Never exposes authentication tokens to QML or logs.
- Derives all asset paths relative to this module (no hardcoded drive paths).
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine

from desktop.backend_process import BackendProcess
from desktop.bridge import AppBridge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QML_MAIN_FILE = Path(__file__).resolve().parent / "qml" / "Main.qml"


def create_desktop_engine(
    *,
    app: QGuiApplication | None = None,
    qml_file: Path | None = None,
    backend_process: BackendProcess | None = None,
    bridge: AppBridge | None = None,
    auto_start_backend: bool = True,
    logger: logging.Logger | None = None,
) -> tuple[QGuiApplication, QQmlApplicationEngine, AppBridge]:
    """Initialize QGuiApplication, AppBridge, and QQmlApplicationEngine cleanly.

    Raises ``RuntimeError`` if QML fails to load after ensuring ``bridge.shutdown()``
    is called so no background backend process can leak.
    """
    log = logger or logging.getLogger("knowgrid_desktop.main")
    # Native Windows style rejects custom ``background: Rectangle`` overrides on
    # TextArea/TextField/Frame; default to Basic unless explicitly configured.
    os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")
    qt_app = app or QGuiApplication.instance() or QGuiApplication(sys.argv)
    qt_app.setApplicationName("Knowgrid")

    bp = backend_process or BackendProcess(project_root=PROJECT_ROOT)
    app_bridge = bridge or AppBridge(backend_process=bp)

    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("appBridge", app_bridge)

    target_qml = (qml_file or QML_MAIN_FILE).resolve()
    engine.load(QUrl.fromLocalFile(str(target_qml)))

    if not engine.rootObjects():
        log.error("Failed to load QML shell.")
        app_bridge.shutdown()
        raise RuntimeError("Failed to load QML desktop shell.")

    # Ensure backend & bridge worker threads terminate cleanly on window close.
    qt_app.aboutToQuit.connect(app_bridge.shutdown)

    if auto_start_backend:
        app_bridge.startBackend()

    return qt_app, engine, app_bridge


def main(
    *,
    qml_file: Path | None = None,
    auto_start_backend: bool = True,
    exec_fn: Callable[[QGuiApplication], int] | None = None,
) -> int:
    """Launch the Knowgrid desktop shell and return its exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("knowgrid_desktop.main")

    try:
        qt_app, engine, app_bridge = create_desktop_engine(
            qml_file=qml_file,
            auto_start_backend=auto_start_backend,
            logger=log,
        )
    except RuntimeError:
        return 1

    # Keep engine reference alive for the full event loop lifetime.
    _ = engine
    try:
        runner = exec_fn or (lambda a: a.exec())
        return int(runner(qt_app))
    finally:
        app_bridge.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
