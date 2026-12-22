"""Step 14A regression tests for prompt Stop / cancellation latency.

Uses real loopback TCP sockets that stall after headers/tokens or during
prefill so latency is measured honestly without waiting for 120s timeouts.
"""

from __future__ import annotations

import os
import socket
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QGuiApplication

from backend.llama_client import LlamaGenerationClient
from desktop.api_client import BackendApiClient, StreamCancelHandle
from desktop.backend_process import BackendState
from desktop.bridge import AppBridge


def _ensure_qt_app() -> QGuiApplication:
    app = QGuiApplication.instance()
    if app is None:
        app = QGuiApplication([])
    return app  # type: ignore[return-value]


def _start_stalling_sse_server(send_initial_token: bool) -> tuple[int, threading.Event, threading.Thread]:
    """Start a tiny loopback TCP server that accepts one POST and stalls for 10s."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    release = threading.Event()

    def _serve() -> None:
        try:
            srv.settimeout(5.0)
            conn, _ = srv.accept()
            with conn:
                conn.recv(4096)
                if send_initial_token:
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: text/event-stream\r\n\r\n"
                        b"event: token\n"
                        b'data: {"delta": "Part"}\n\n'
                    )
                release.wait(timeout=10.0)
        except OSError:
            pass
        finally:
            srv.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    return port, release, t


def test_desktop_stream_stop_during_inter_token_pause_is_prompt() -> None:
    port, release, srv_thread = _start_stalling_sse_server(send_initial_token=True)
    handle = StreamCancelHandle()
    events: list[tuple[str, dict]] = []
    got_token = threading.Event()

    def _on_ev(name: str, payload: dict) -> None:
        events.append((name, payload))
        if name == "token":
            got_token.set()

    client = BackendApiClient(base_url=f"http://127.0.0.1:{port}", token="tok-stop-1")
    t_cancel = [0.0]

    def _worker() -> None:
        client.stream_rag_generate(
            "Explain",
            cancel_event=handle.event,
            cancel_handle=handle,
            on_event=_on_ev,
        )

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    assert got_token.wait(timeout=3.0)

    t_cancel[0] = time.monotonic()
    handle.cancel()
    worker.join(timeout=2.0)
    elapsed_ms = (time.monotonic() - t_cancel[0]) * 1000.0
    release.set()
    srv_thread.join(timeout=2.0)

    assert not worker.is_alive()
    assert elapsed_ms < 1000.0, f"Stop took {elapsed_ms:.1f} ms"
    assert events[-1] == ("done", {"status": "stopped", "verification_status": "incomplete"})
    assert any(name == "token" and payload.get("delta") == "Part" for name, payload in events)
    print(f"\n[MEASURED] desktop inter-token Stop latency: {elapsed_ms:.1f} ms")


def test_desktop_stream_stop_during_prefill_stall_is_prompt() -> None:
    port, release, srv_thread = _start_stalling_sse_server(send_initial_token=False)
    handle = StreamCancelHandle()
    events: list[tuple[str, dict]] = []
    client = BackendApiClient(base_url=f"http://127.0.0.1:{port}", token="tok-stop-2")

    def _worker() -> None:
        client.stream_rag_generate(
            "Explain",
            cancel_event=handle.event,
            cancel_handle=handle,
            on_event=lambda n, p: events.append((n, p)),
        )

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    time.sleep(0.15)  # Server is stalled before sending headers/tokens.

    t0 = time.monotonic()
    handle.cancel()
    worker.join(timeout=2.0)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    release.set()
    srv_thread.join(timeout=2.0)

    assert not worker.is_alive()
    assert elapsed_ms < 1000.0, f"Prefill stop took {elapsed_ms:.1f} ms"
    assert events[-1] == ("done", {"status": "stopped", "verification_status": "incomplete"})
    print(f"\n[MEASURED] desktop prefill Stop latency: {elapsed_ms:.1f} ms")


def test_backend_llama_generate_stream_cancel_is_prompt_and_releases_lock() -> None:
    port, release, srv_thread = _start_stalling_sse_server(send_initial_token=False)
    cancel = threading.Event()
    lock = threading.RLock()
    client = LlamaGenerationClient(base_url=f"http://127.0.0.1:{port}", api_key="k", timeout=15.0)
    tokens: list[str] = []

    def _worker() -> None:
        with lock:
            for delta in client.generate_stream(
                [{"role": "user", "content": "hi"}],
                is_cancelled=cancel.is_set,
            ):
                tokens.append(delta)

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    time.sleep(0.15)

    t0 = time.monotonic()
    cancel.set()
    worker.join(timeout=2.0)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    release.set()
    srv_thread.join(timeout=2.0)

    assert not worker.is_alive()
    assert elapsed_ms < 1000.0, f"Backend llama cancel took {elapsed_ms:.1f} ms"
    assert tokens == []
    # Lock must be completely free for the next request.
    assert lock.acquire(blocking=False)
    lock.release()
    print(f"\n[MEASURED] backend llama-server cancel latency: {elapsed_ms:.1f} ms")


def test_bridge_repeated_stop_new_question_and_shutdown() -> None:
    _ensure_qt_app()
    port, release, srv_thread = _start_stalling_sse_server(send_initial_token=True)

    class _StreamOnlyClient(BackendApiClient):
        def get_status(self):
            return {"status": "ok", "ready": True, "database_ready": True}

        def get_index_status(self):
            return {"available": False, "in_sync": None}

        def create_chat(self, title=None):
            return {"id": "c-stall", "title": title or "Stall", "message_count": 0}

        def list_chats(self):
            return {"chats": [{"id": "c-stall", "title": "Stall", "message_count": 0}]}

        def get_chat_messages(self, chat_id):
            return {"messages": []}

    api = _StreamOnlyClient(base_url=f"http://127.0.0.1:{port}", token="tok-br-1")
    bridge = AppBridge(api_client=api)

    def _pump_until(pred, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            QCoreApplication.processEvents()
            if pred():
                return
            time.sleep(0.01)

    bridge._apply_state_update(BackendState.RUNNING, "Connected", port)
    QCoreApplication.processEvents()

    bridge.askQuestion("Stall test")
    _pump_until(lambda: bridge.chatAnswer == "Part")

    t0 = time.monotonic()
    bridge.stopGeneration()
    bridge.stopGeneration()  # Repeated Stop must be idempotent & safe.
    assert bridge.chatStreaming is False
    assert bridge.chatIncomplete is True
    assert bridge.chatVerificationStatus == "incomplete"
    assert bridge.chatAnswer == "Part"

    _pump_until(lambda: not bridge._chat_in_flight, timeout=2.0)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert elapsed_ms < 1000.0
    release.set()
    srv_thread.join(timeout=2.0)
    print(f"\n[MEASURED] AppBridge Stop->worker-free latency: {elapsed_ms:.1f} ms")

    bridge.shutdown()
