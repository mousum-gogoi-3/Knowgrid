"""Focused tests for desktop/backend_process.py (Step 12B1)."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
from pathlib import Path

from desktop.backend_process import BackendProcess, BackendState

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _wait_for_port_closed(host: str, port: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex((host, port)) != 0:
                return True
        time.sleep(0.05)
    return False


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == STILL_ACTIVE
            return False
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _write_fake_backend(script_path: Path) -> None:
    """Create a tiny loopback HTTP backend that mimics Knowgrid's readiness contract."""
    script_path.write_text(
        '''
import http.server
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

TOKEN = os.environ.pop("KNOWGRID_AUTH_TOKEN", "")
LOG_DIR = Path(os.environ.get("FAKE_BACKEND_LOG_DIR", "."))
COUNT_FILE = LOG_DIR / "launches.txt"
CHILD_PID_FILE = LOG_DIR / "child_pid.txt"
CRASH_ONCE = os.environ.get("FAKE_CRASH_MODE", "")

# Record launch count without storing the token.
with COUNT_FILE.open("a", encoding="utf-8") as fh:
    fh.write("launch\\n")
launch_num = len(COUNT_FILE.read_text(encoding="utf-8").splitlines())

# Optionally spawn a grandchild process (simulates llama-server) to verify Job Object cleanup.
child = None
if os.environ.get("FAKE_SPAWN_CHILD") == "1":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    CHILD_PID_FILE.write_text(str(child.pid), encoding="utf-8")

# Emit something to stderr containing the token + Windows path to test redaction.
sys.stderr.write(f"debug D:\\\\Knowgrid\\\\internal tok={TOKEN}\\n")
sys.stderr.flush()

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "ready": True, "database_ready": True})
            return
        if self.path == "/api/v1/status":
            if self.headers.get("X-Knowgrid-Token") != TOKEN:
                self._send(401, {"detail": "Unauthorized"})
                return
            self._send(200, {"status": "ok", "ready": True, "database_ready": True})
            return
        if self.path == "/__crash__":
            self._send(200, {"crashing": True})
            sys.stdout.flush()
            os._exit(2)
        self._send(404, {"detail": "Not found"})

server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
port = server.server_address[1]

def _stop(*_args):
    raise SystemExit(0)

for sig in (signal.SIGINT, signal.SIGTERM):
    try:
        signal.signal(sig, _stop)
    except Exception:
        pass
if hasattr(signal, "SIGBREAK"):
    try:
        signal.signal(signal.SIGBREAK, _stop)
    except Exception:
        pass

sys.stdout.write(json.dumps({"event": "ready", "host": "127.0.0.1", "port": port, "api_version": "1.0.0"}) + "\\n")
sys.stdout.flush()

try:
    server.serve_forever(poll_interval=0.1)
except (KeyboardInterrupt, SystemExit):
    pass
finally:
    server.server_close()
''',
        encoding="utf-8",
    )


def _wait_until(predicate, timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_real_backend_startup_auth_no_leak_and_shutdown() -> None:
    events: list[tuple[str, str]] = []
    bp = BackendProcess(
        project_root=PROJECT_ROOT,
        startup_timeout=15.0,
        health_interval=2.0,
        shutdown_timeout=5.0,
        on_state_change=lambda s, m: events.append((s, m)),
    )
    try:
        started = bp.start()
        assert started is True
        assert bp.state == BackendState.RUNNING
        port = bp.port
        assert port is not None and 1 <= port <= 65535

        # Duplicate start while RUNNING must be a no-op returning False.
        assert bp.start() is False
        assert bp.port == port

        # Token must work for /api/v1/status and must never appear in events/repr/stderr.
        health = bp.api_client.get_health()
        assert health["ready"] is True
        status = bp.api_client.get_status()
        assert status["ready"] is True

        secret = bp._token
        assert secret is not None
        assert secret not in repr(bp)
        assert all(secret not in msg for _, msg in events)
        assert all(secret not in line for line in bp.stderr_tail)
    finally:
        bp.stop()

    assert bp.state == BackendState.STOPPED
    assert bp.port is None
    assert _wait_for_port_closed("127.0.0.1", port, timeout=5.0)


def test_duplicate_concurrent_starts_spawn_only_once(tmp_path: Path) -> None:
    script = tmp_path / "fake_backend.py"
    _write_fake_backend(script)
    os.environ["FAKE_BACKEND_LOG_DIR"] = str(tmp_path)
    try:
        bp = BackendProcess(
            project_root=tmp_path,
            spawn_command=[sys.executable, str(script)],
            startup_timeout=8.0,
            health_interval=1.0,
        )
        results: list[bool] = []
        lock = threading.Lock()

        def _call_start() -> None:
            res = bp.start()
            with lock:
                results.append(res)

        threads = [threading.Thread(target=_call_start) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        try:
            assert results.count(True) == 1
            assert results.count(False) == 3
            launches = (tmp_path / "launches.txt").read_text(encoding="utf-8").splitlines()
            assert len(launches) == 1
            # Redaction check on stderr ring buffer.
            assert bp.stderr_tail
            assert "D:\\Knowgrid" not in bp.stderr_tail[0]
            assert "[PATH]" in bp.stderr_tail[0]
            assert "[REDACTED]" in bp.stderr_tail[0]
        finally:
            bp.stop()
    finally:
        os.environ.pop("FAKE_BACKEND_LOG_DIR", None)


def test_unexpected_exit_triggers_exactly_one_auto_restart(tmp_path: Path) -> None:
    script = tmp_path / "fake_backend.py"
    _write_fake_backend(script)
    os.environ["FAKE_BACKEND_LOG_DIR"] = str(tmp_path)
    states: list[str] = []
    try:
        bp = BackendProcess(
            project_root=tmp_path,
            spawn_command=[sys.executable, str(script)],
            startup_timeout=8.0,
            health_interval=0.5,
            max_auto_restarts=1,
            on_state_change=lambda s, _m: states.append(s),
        )
        assert bp.start() is True
        first_port = bp.port
        assert first_port is not None

        # Force first crash -> expect exactly 1 automatic restart.
        try:
            bp.api_client._request_json("GET", "/__crash__", require_auth=False)
        except Exception:
            pass

        assert _wait_until(
            lambda: bp.auto_restarts_used == 1 and bp.state == BackendState.RUNNING,
            timeout=8.0,
        )
        assert BackendState.RESTARTING in states

        # Force second crash -> expect ERROR state and NO second restart.
        try:
            bp.api_client._request_json("GET", "/__crash__", require_auth=False)
        except Exception:
            pass

        assert _wait_until(lambda: bp.state == BackendState.ERROR, timeout=8.0)
        launches = (tmp_path / "launches.txt").read_text(encoding="utf-8").splitlines()
        assert len(launches) == 2
        bp.stop()
    finally:
        os.environ.pop("FAKE_BACKEND_LOG_DIR", None)


def test_stop_cleans_up_grandchild_process(tmp_path: Path) -> None:
    script = tmp_path / "fake_backend.py"
    _write_fake_backend(script)
    os.environ["FAKE_BACKEND_LOG_DIR"] = str(tmp_path)
    os.environ["FAKE_SPAWN_CHILD"] = "1"
    child_pid = 0
    try:
        bp = BackendProcess(
            project_root=tmp_path,
            spawn_command=[sys.executable, str(script)],
            startup_timeout=8.0,
            health_interval=1.0,
            shutdown_timeout=1.5,
        )
        assert bp.start() is True
        child_pid_file = tmp_path / "child_pid.txt"
        assert _wait_until(lambda: child_pid_file.exists(), timeout=5.0)
        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
        assert _pid_alive(child_pid) is True

        bp.stop()
        assert _wait_until(lambda: not _pid_alive(child_pid), timeout=5.0)
    finally:
        if child_pid and _pid_alive(child_pid):
            try:
                os.kill(child_pid, 9)
            except OSError:
                pass
        os.environ.pop("FAKE_BACKEND_LOG_DIR", None)
        os.environ.pop("FAKE_SPAWN_CHILD", None)


def test_windows_job_object_api_declarations_and_failure_handle_cleanup() -> None:
    import ctypes.wintypes as wintypes
    from desktop.backend_process import _WindowsJobObject, _load_win32_kernel32

    if sys.platform == "win32":
        k32 = _load_win32_kernel32()
        assert k32.CreateJobObjectW.restype is wintypes.HANDLE
        assert k32.SetInformationJobObject.restype is wintypes.BOOL
        assert k32.AssignProcessToJobObject.restype is wintypes.BOOL
        assert k32.CloseHandle.restype is wintypes.BOOL

    class _FakeKernelCreateFail:
        def CreateJobObjectW(self, _a, _b):
            return None

        def CloseHandle(self, _h):
            raise AssertionError("CloseHandle should not be called when create failed")

    job_create_fail = _WindowsJobObject(kernel32=_FakeKernelCreateFail())
    assert job_create_fail.active is False
    assert "CreateJobObjectW failed" in job_create_fail.last_error

    closed_handles: list[int] = []

    class _FakeKernelSetInfoFail:
        def CreateJobObjectW(self, _a, _b):
            return 0x1234

        def SetInformationJobObject(self, _h, _cls, _info, _size):
            return 0

        def CloseHandle(self, h):
            closed_handles.append(int(h.value if hasattr(h, "value") else h))
            return 1

    job_set_fail = _WindowsJobObject(kernel32=_FakeKernelSetInfoFail())
    assert job_set_fail.active is False
    assert "SetInformationJobObject failed" in job_set_fail.last_error
    assert closed_handles == [0x1234]


def test_start_fails_explicitly_when_job_object_inactive(tmp_path: Path) -> None:
    if sys.platform != "win32":
        return

    class _InactiveJob:
        active = False
        last_error = "CreateJobObjectW failed (winerror=5)."
        closed = False

        def assign_process(self, _proc) -> bool:
            return False

        def close(self) -> None:
            self.closed = True

    fake_job = _InactiveJob()
    states: list[tuple[str, str]] = []
    bp = BackendProcess(
        project_root=tmp_path,
        spawn_command=[sys.executable, "-c", "import time; time.sleep(10)"],
        job_factory=lambda: fake_job,  # type: ignore[arg-type,return-value]
        on_state_change=lambda s, m: states.append((s, m)),
    )
    assert bp.start() is False
    assert bp.state == BackendState.ERROR
    assert fake_job.closed is True
    assert any("containment" in msg.lower() for s, msg in states if s == BackendState.ERROR)


def test_start_terminates_process_and_closes_job_when_assign_fails(tmp_path: Path) -> None:
    if sys.platform != "win32":
        return

    assigned_pids: list[int] = []

    class _AssignFailJob:
        active = True
        last_error = "AssignProcessToJobObject failed (winerror=5)."
        closed = False

        def assign_process(self, proc) -> bool:
            assigned_pids.append(proc.pid)
            return False

        def close(self) -> None:
            self.closed = True

    fake_job = _AssignFailJob()
    bp = BackendProcess(
        project_root=tmp_path,
        spawn_command=[sys.executable, "-c", "import time; time.sleep(30)"],
        job_factory=lambda: fake_job,  # type: ignore[arg-type,return-value]
    )
    assert bp.start() is False
    assert bp.state == BackendState.ERROR
    assert fake_job.closed is True
    assert len(assigned_pids) == 1
    assert _wait_until(lambda: not _pid_alive(assigned_pids[0]), timeout=5.0)


def test_emit_state_redacts_token_under_lock() -> None:
    seen: list[tuple[str, str]] = []
    bp = BackendProcess(on_state_change=lambda s, m: seen.append((s, m)))
    secret = "tok-sync-secret-999"
    with bp._lock:
        bp._token = secret
    bp._emit_state(BackendState.ERROR, f"failure leaking {secret}")
    assert seen == [(BackendState.ERROR, "failure leaking [REDACTED]")]
    assert secret not in bp._last_message
