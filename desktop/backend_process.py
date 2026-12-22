"""Desktop subprocess lifecycle manager for the Knowgrid FastAPI backend (Step 12B1).

Responsibilities:
- Spawns ``python -m backend.main`` as a separate loopback-only subprocess.
- Generates a random per-launch token and delivers it via ``KNOWGRID_AUTH_TOKEN``.
- Discovers the dynamic ``127.0.0.1:<port>`` via stdout JSON readiness line.
- Verifies ``/health`` and authenticated ``/api/v1/status`` before reporting ``running``.
- Monitors unexpected exits and performs at most ONE automatic restart.
- Prevents duplicate starts/restarts with ``threading.Lock``.
- Uses a Windows Job Object (``KILL_ON_JOB_CLOSE``) so child processes
  (including ``llama-server``) cannot survive backend/desktop exit.
- Never exposes the auth token through logs, callbacks, exceptions, stdout, or QML.
"""

from __future__ import annotations

import collections
import ctypes
import ctypes.wintypes as wintypes
import json
import logging
import os
import queue
import secrets
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from desktop.api_client import (
    LOCAL_HOST,
    ApiClientError,
    BackendApiClient,
    redact_text,
)

AUTH_TOKEN_ENV = "KNOWGRID_AUTH_TOKEN"
MAX_AUTO_RESTARTS = 1
STDERR_RING_SIZE = 50
DEFAULT_STARTUP_TIMEOUT = 15.0
DEFAULT_HEALTH_INTERVAL = 3.0
DEFAULT_SHUTDOWN_TIMEOUT = 5.0


class BackendState:
    """Lifecycle states emitted to the desktop bridge."""

    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    RESTARTING = "restarting"
    ERROR = "error"


# Windows Job Object constants (used only on win32 for orphan cleanup).
_JOB_OBJECT_EXTENDED_LIMIT_INFO = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


def _load_win32_kernel32():
    """Load kernel32 with explicit 64-bit-safe argtypes/restype declarations."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE

    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL

    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    return kernel32


class _WindowsJobObject:
    """Minimal Windows Job Object wrapper that kills child trees when closed.

    All Win32 handles use ``wintypes.HANDLE`` and explicit ``argtypes``/``restype``
    for 64-bit safety. Failures are captured in ``last_error`` rather than ignored.
    """

    def __init__(self, kernel32=None) -> None:
        self._handle: int | None = None
        self._kernel32 = None
        self.last_error: str = ""
        if sys.platform != "win32" and kernel32 is None:
            return
        try:
            k32 = kernel32 if kernel32 is not None else _load_win32_kernel32()
            self._kernel32 = k32
            job = k32.CreateJobObjectW(None, None)
            if not job:
                err_code = ctypes.get_last_error() if kernel32 is None else 0
                self.last_error = f"CreateJobObjectW failed (winerror={err_code})."
                return

            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = k32.SetInformationJobObject(
                wintypes.HANDLE(job),
                _JOB_OBJECT_EXTENDED_LIMIT_INFO,
                ctypes.byref(info),
                wintypes.DWORD(ctypes.sizeof(info)),
            )
            if not ok:
                err_code = ctypes.get_last_error() if kernel32 is None else 0
                self.last_error = f"SetInformationJobObject failed (winerror={err_code})."
                k32.CloseHandle(wintypes.HANDLE(job))
                return
            self._handle = int(job)
        except Exception as exc:
            self.last_error = f"Job Object initialization failed ({type(exc).__name__})."
            self._handle = None

    @property
    def active(self) -> bool:
        return self._handle is not None

    def assign_process(self, proc: subprocess.Popen[str]) -> bool:
        if self._kernel32 is None or self._handle is None:
            if not self.last_error:
                self.last_error = "Job Object is not active."
            return False
        try:
            proc_handle = int(proc._handle)  # type: ignore[attr-defined]
            res = self._kernel32.AssignProcessToJobObject(
                wintypes.HANDLE(self._handle),
                wintypes.HANDLE(proc_handle),
            )
            if not res:
                err_code = ctypes.get_last_error()
                self.last_error = f"AssignProcessToJobObject failed (winerror={err_code})."
                return False
            return True
        except Exception as exc:
            self.last_error = f"AssignProcessToJobObject failed ({type(exc).__name__})."
            return False

    def close(self) -> None:
        if self._kernel32 is None or self._handle is None:
            return
        handle = self._handle
        self._handle = None
        try:
            self._kernel32.CloseHandle(wintypes.HANDLE(handle))
        except Exception:
            pass


def _default_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


class BackendProcess:
    """Manages the local FastAPI backend subprocess lifecycle."""

    def __init__(
        self,
        *,
        project_root: Path | None = None,
        python_executable: str | None = None,
        spawn_command: list[str] | None = None,
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
        health_interval: float = DEFAULT_HEALTH_INTERVAL,
        shutdown_timeout: float = DEFAULT_SHUTDOWN_TIMEOUT,
        max_auto_restarts: int = MAX_AUTO_RESTARTS,
        api_client: BackendApiClient | None = None,
        on_state_change: Callable[[str, str], None] | None = None,
        on_ready: Callable[[str, int], None] | None = None,
        job_factory: Callable[[], _WindowsJobObject] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.project_root = (project_root or _default_project_root()).resolve()
        self.python_executable = python_executable or sys.executable
        self._spawn_command = list(spawn_command) if spawn_command else None
        self.startup_timeout = float(startup_timeout)
        self.health_interval = float(health_interval)
        self.shutdown_timeout = float(shutdown_timeout)
        self.max_auto_restarts = max(0, int(max_auto_restarts))
        self.api_client = api_client or BackendApiClient()
        self._on_state_change = on_state_change
        self._on_ready = on_ready
        self._job_factory = job_factory or _WindowsJobObject
        self._logger = logger or logging.getLogger("knowgrid_desktop.backend_process")

        self._lock = threading.Lock()
        self._state: str = BackendState.STOPPED
        self._last_message: str = ""
        self._proc: subprocess.Popen[str] | None = None
        self._job: _WindowsJobObject | None = None
        self._port: int | None = None
        self._token: str | None = None
        self._generation: int = 0
        self._auto_restarts_used: int = 0
        self._stop_event = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        self._stderr_lines: collections.deque[str] = collections.deque(
            maxlen=STDERR_RING_SIZE
        )

    def __repr__(self) -> str:
        with self._lock:
            state = self._state
            port = self._port
            restarts = self._auto_restarts_used
        return (
            f"BackendProcess(state={state!r}, port={port!r}, "
            f"auto_restarts_used={restarts})"
        )

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def port(self) -> int | None:
        with self._lock:
            return self._port

    @property
    def auto_restarts_used(self) -> int:
        with self._lock:
            return self._auto_restarts_used

    @property
    def stderr_tail(self) -> list[str]:
        with self._lock:
            return list(self._stderr_lines)

    def _emit_state(self, state: str, message: str = "") -> None:
        with self._lock:
            token = self._token
            safe_msg = redact_text(message, secret=token)
            self._state = state
            self._last_message = safe_msg
            callback = self._on_state_change
        if callback is not None:
            try:
                callback(state, safe_msg)
            except Exception:
                pass

    def _build_command(self) -> list[str]:
        if self._spawn_command is not None:
            return list(self._spawn_command)
        return [self.python_executable, "-m", "backend.main"]

    def _build_env(self, token: str) -> dict[str, str]:
        env = os.environ.copy()
        env[AUTH_TOKEN_ENV] = token
        env.setdefault("PYTHONUNBUFFERED", "1")
        return env

    def _terminate_locked(self) -> None:
        """Stop the current subprocess and close its Job Object (caller holds ``_lock``)."""
        proc = self._proc
        job = self._job
        self._proc = None
        self._job = None

        if proc is not None and proc.poll() is None:
            sent_graceful = False
            # Issue 4: Prefer authenticated HTTP shutdown so Uvicorn runs clean
            # lifespan + model_manager.unload_all() promptly instead of waiting 5 s
            # on Windows CTRL_BREAK_EVENT.
            try:
                if self.api_client.request_shutdown(timeout=0.5):
                    sent_graceful = True
            except Exception:
                pass
            if not sent_graceful and sys.platform == "win32":
                try:
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                    sent_graceful = True
                except (OSError, ValueError):
                    pass
            if not sent_graceful:
                try:
                    proc.terminate()
                except OSError:
                    pass
            wait_budget = min(self.shutdown_timeout, 2.5) if sent_graceful else self.shutdown_timeout
            try:
                proc.wait(timeout=wait_budget)
            except subprocess.TimeoutExpired:
                if job is not None:
                    job.close()
                    job = None
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass

        # Closing the Job Object guarantees any remaining child processes
        # (e.g., llama-server) are terminated immediately.
        if job is not None:
            job.close()

        self._port = None
        self._token = None
        self.api_client.clear_credentials()

    def _spawn_and_verify(
        self,
        *,
        generation: int,
        is_restart: bool,
    ) -> tuple[bool, str]:
        """Launch subprocess, parse readiness line, verify /health and /api/v1/status."""
        token = secrets.token_urlsafe(32)
        cmd = self._build_command()
        env = self._build_env(token)

        creationflags = 0
        if sys.platform == "win32":
            creationflags = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            )

        job = self._job_factory()
        if sys.platform == "win32" and not job.active:
            err_detail = redact_text(
                job.last_error or "Windows Job Object could not be initialized.",
                secret=token,
            )
            self._logger.error("Backend containment setup failed: %s", err_detail)
            job.close()
            return False, f"Failed to initialize backend process containment ({err_detail})."

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.project_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
        except OSError as exc:
            job.close()
            safe_err = redact_text(f"Failed to launch backend ({type(exc).__name__}).", secret=token)
            return False, safe_err

        if sys.platform == "win32" and not job.assign_process(proc):
            err_detail = redact_text(
                job.last_error or "AssignProcessToJobObject failed.",
                secret=token,
            )
            self._logger.error("Backend Job Object assignment failed: %s", err_detail)
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            job.close()
            return False, f"Failed to assign backend process for safe shutdown ({err_detail})."

        with self._lock:
            if generation != self._generation or self._stop_event.is_set():
                # Superseded by stop() or restart() while spawning.
                self._proc = proc
                self._job = job
                self._token = token
                self._terminate_locked()
                return False, "Backend start cancelled."
            self._proc = proc
            self._job = job
            self._token = token
            self._port = None

        self._start_stderr_drainer(proc, token)
        ready_queue: queue.Queue[str | None] = queue.Queue()
        self._start_stdout_reader(proc, ready_queue, token)

        port, err = self._await_readiness(proc, ready_queue, token)
        if port is None:
            with self._lock:
                if generation == self._generation:
                    self._terminate_locked()
            return False, err

        base_url = f"http://{LOCAL_HOST}:{port}"
        self.api_client.configure(base_url, token)

        ok, verify_err = self._verify_endpoints(proc, token)
        if not ok:
            with self._lock:
                if generation == self._generation:
                    self._terminate_locked()
            return False, verify_err

        with self._lock:
            if generation != self._generation or self._stop_event.is_set():
                self._terminate_locked()
                return False, "Backend start cancelled."
            self._port = port

        verb = "restarted" if is_restart else "started"
        self._logger.info("Knowgrid backend %s on %s:%s", verb, LOCAL_HOST, port)
        self._emit_state(BackendState.RUNNING, f"Connected ({LOCAL_HOST}:{port})")
        if self._on_ready is not None:
            try:
                self._on_ready(LOCAL_HOST, port)
            except Exception:
                pass
        return True, ""

    def _start_stdout_reader(
        self,
        proc: subprocess.Popen[str],
        ready_queue: queue.Queue[str | None],
        token: str,
    ) -> None:
        def _reader() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    ready_queue.put(line)
            except Exception:
                pass
            finally:
                ready_queue.put(None)

        thread = threading.Thread(
            target=_reader,
            name="knowgrid-backend-stdout",
            daemon=True,
        )
        thread.start()

    def _start_stderr_drainer(
        self,
        proc: subprocess.Popen[str],
        token: str,
    ) -> None:
        def _drainer() -> None:
            assert proc.stderr is not None
            try:
                for line in proc.stderr:
                    safe = redact_text(line.rstrip(), secret=token)
                    with self._lock:
                        self._stderr_lines.append(safe)
            except Exception:
                pass

        thread = threading.Thread(
            target=_drainer,
            name="knowgrid-backend-stderr",
            daemon=True,
        )
        thread.start()

    def _await_readiness(
        self,
        proc: subprocess.Popen[str],
        ready_queue: queue.Queue[str | None],
        token: str,
    ) -> tuple[int | None, str]:
        deadline = time.monotonic() + self.startup_timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None, "Backend startup timed out waiting for readiness signal."
            if self._stop_event.is_set():
                return None, "Backend start cancelled."
            try:
                line = ready_queue.get(timeout=min(remaining, 0.2))
            except queue.Empty:
                if proc.poll() is not None:
                    return None, "Backend exited before becoming ready."
                continue

            if line is None:
                return None, "Backend closed output before becoming ready."

            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except ValueError:
                continue

            if not isinstance(payload, dict) or payload.get("event") != "ready":
                continue

            host = payload.get("host")
            port = payload.get("port")
            if host != LOCAL_HOST:
                return None, "Backend reported an invalid non-loopback host."
            if not isinstance(port, int) or isinstance(port, bool) or not (1 <= port <= 65535):
                return None, "Backend reported an invalid port number."
            return port, ""

    def _verify_endpoints(
        self,
        proc: subprocess.Popen[str],
        token: str,
    ) -> tuple[bool, str]:
        deadline = time.monotonic() + self.startup_timeout
        last_err = "Backend health check did not succeed."
        while time.monotonic() < deadline:
            if self._stop_event.is_set():
                return False, "Backend start cancelled."
            if proc.poll() is not None:
                return False, "Backend exited during health verification."
            try:
                health = self.api_client.get_health()
                if health.get("ready") is True:
                    status = self.api_client.get_status()
                    if status.get("ready") is True:
                        return True, ""
                    last_err = "Backend authenticated status check reported not ready."
                else:
                    last_err = "Backend is still initializing."
            except ApiClientError as exc:
                last_err = redact_text(exc.message, secret=token)
                if exc.is_auth_error:
                    return False, last_err
            time.sleep(0.15)
        return False, last_err

    def _run_monitor(self, generation: int) -> None:
        next_health_check = time.monotonic() + self.health_interval
        while not self._stop_event.is_set():
            if self._stop_event.wait(timeout=min(self.health_interval, 0.25)):
                return
            with self._lock:
                if generation != self._generation or self._stop_event.is_set():
                    return
                proc = self._proc
                state = self._state

            if state != BackendState.RUNNING or proc is None:
                return

            if proc.poll() is not None:
                self._handle_unexpected_exit(generation)
                return

            now = time.monotonic()
            if now < next_health_check:
                continue
            next_health_check = now + self.health_interval

            try:
                self.api_client.get_health()
            except ApiClientError:
                # Re-check process exit before treating a transient timeout as a crash.
                if proc.poll() is not None:
                    self._handle_unexpected_exit(generation)
                    return

    def _handle_unexpected_exit(self, generation: int) -> None:
        with self._lock:
            if generation != self._generation or self._stop_event.is_set():
                return
            if self._auto_restarts_used >= self.max_auto_restarts:
                self._terminate_locked()
                should_restart = False
            else:
                self._auto_restarts_used += 1
                self._terminate_locked()
                self._generation += 1
                new_gen = self._generation
                should_restart = True

        if not should_restart:
            self._logger.error("Backend stopped unexpectedly; auto-restart limit reached.")
            self._emit_state(
                BackendState.ERROR,
                "Backend stopped unexpectedly. Automatic restart failed.",
            )
            return

        self._logger.warning("Backend exited unexpectedly; attempting single auto-restart.")
        self._emit_state(
            BackendState.RESTARTING,
            "Backend exited unexpectedly. Restarting…",
        )
        ok, err = self._spawn_and_verify(generation=new_gen, is_restart=True)
        if not ok:
            with self._lock:
                if new_gen == self._generation:
                    self._terminate_locked()
            if not self._stop_event.is_set():
                self._emit_state(
                    BackendState.ERROR,
                    err or "Backend automatic restart failed.",
                )
            return

        self._start_monitor_thread(new_gen)

    def _start_monitor_thread(self, generation: int) -> None:
        thread = threading.Thread(
            target=self._run_monitor,
            args=(generation,),
            name="knowgrid-backend-monitor",
            daemon=True,
        )
        with self._lock:
            self._monitor_thread = thread
        thread.start()

    def start(self) -> bool:
        """Start the backend subprocess if not already starting/running/restarting."""
        with self._lock:
            if self._state in (
                BackendState.STARTING,
                BackendState.RESTARTING,
            ):
                return False
            if self._state == BackendState.RUNNING and self._proc is not None and self._proc.poll() is None:
                return False
            self._stop_event.clear()
            self._generation += 1
            generation = self._generation
            self._auto_restarts_used = 0
            self._state = BackendState.STARTING
            self._last_message = "Starting backend…"

        self._emit_state(BackendState.STARTING, "Starting backend…")
        ok, err = self._spawn_and_verify(generation=generation, is_restart=False)
        if not ok:
            if not self._stop_event.is_set():
                self._emit_state(BackendState.ERROR, err or "Backend failed to start.")
            return False

        self._start_monitor_thread(generation)
        return True

    def restart(self) -> bool:
        """Stop any running backend and start a fresh one with a new random token."""
        with self._lock:
            if self._state in (BackendState.STARTING, BackendState.RESTARTING):
                return False
            self._stop_event.set()
            self._generation += 1
            self._terminate_locked()
            self._stop_event.clear()
            self._generation += 1
            generation = self._generation
            self._auto_restarts_used = 0
            self._state = BackendState.RESTARTING
            self._last_message = "Restarting backend…"

        self._emit_state(BackendState.RESTARTING, "Restarting backend…")
        ok, err = self._spawn_and_verify(generation=generation, is_restart=True)
        if not ok:
            if not self._stop_event.is_set():
                self._emit_state(BackendState.ERROR, err or "Backend failed to restart.")
            return False

        self._start_monitor_thread(generation)
        return True

    def stop(self) -> None:
        """Gracefully terminate the backend and guarantee no orphaned child processes."""
        with self._lock:
            self._stop_event.set()
            self._generation += 1
            monitor = self._monitor_thread
            self._monitor_thread = None
            self._terminate_locked()

        if monitor is not None and monitor is not threading.current_thread():
            monitor.join(timeout=1.5)

        self._emit_state(BackendState.STOPPED, "Backend stopped.")
