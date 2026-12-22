"""Focused tests for Knowgrid Base V1 FastAPI backend foundation & local auth."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.auth import TOKEN_HEADER_NAME, generate_launch_token
from backend.main import AUTH_TOKEN_ENV, LOCAL_HOST, bind_dynamic_loopback_socket, create_app
from config.paths import AppPaths

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _wait_for_port_closed(host: str, port: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            if s.connect_ex((host, port)) != 0:
                return True
        time.sleep(0.1)
    return False


def test_health_endpoint_and_no_secret_or_path_leakage(tmp_path: Path) -> None:
    token = generate_launch_token()
    paths = AppPaths.from_root(tmp_path)
    app = create_app(auth_token=token, db_path=paths.sqlite_db, paths=paths)
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["app"] == "Knowgrid"
    assert body["status"] == "ok"
    assert body["api_version"] == "1.0.0"
    assert body["ready"] is True

    raw = resp.text
    assert token not in raw
    assert "D:\\" not in raw
    assert "knowgrid.db" not in raw


def test_authenticated_endpoint_valid_missing_invalid_tokens(tmp_path: Path) -> None:
    token = generate_launch_token()
    paths = AppPaths.from_root(tmp_path)
    app = create_app(auth_token=token, db_path=paths.sqlite_db, paths=paths)
    with TestClient(app) as client:
        # Missing token -> 401
        r_missing = client.get("/api/v1/status")
        assert r_missing.status_code == 401
        assert token not in r_missing.text

        # Invalid token -> 401
        r_invalid = client.get("/api/v1/status", headers={TOKEN_HEADER_NAME: "wrong-token"})
        assert r_invalid.status_code == 401
        assert token not in r_invalid.text

        # Valid token -> 200
        r_valid = client.get("/api/v1/status", headers={TOKEN_HEADER_NAME: token})
        assert r_valid.status_code == 200
        assert r_valid.json()["ready"] is True


def test_cors_blocks_unrestricted_origins(tmp_path: Path) -> None:
    token = generate_launch_token()
    paths = AppPaths.from_root(tmp_path)
    app = create_app(auth_token=token, db_path=paths.sqlite_db, paths=paths)
    with TestClient(app) as client:
        resp = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in {k.lower() for k in resp.headers}


def test_dynamic_loopback_socket_binds_localhost_only() -> None:
    sock, port = bind_dynamic_loopback_socket()
    try:
        host, bound_port = sock.getsockname()
        assert host == LOCAL_HOST == "127.0.0.1"
        assert bound_port == port
        assert port > 0
    finally:
        sock.close()


def test_token_never_written_to_backend_log(tmp_path: Path) -> None:
    import logging

    logger = logging.getLogger("knowgrid_backend")
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    token = generate_launch_token()
    paths = AppPaths.from_root(tmp_path)
    app = create_app(auth_token=token, db_path=paths.sqlite_db, paths=paths)
    with TestClient(app) as client:
        client.get("/api/v1/status", headers={TOKEN_HEADER_NAME: token})
    log_file = paths.logs_dir / "knowgrid_backend.log"
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert token not in content


def test_subprocess_startup_auth_and_clean_shutdown() -> None:
    env = os.environ.copy()
    env.pop(AUTH_TOKEN_ENV, None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "backend.main"],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    port = 0
    try:
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        assert ready_line, f"Backend failed to emit readiness line. stderr={proc.stderr.read() if proc.stderr else ''}"
        info = json.loads(ready_line)
        assert info["event"] == "ready"
        assert info["host"] == "127.0.0.1"
        port = int(info["port"])
        token = str(info["token"])
        assert port > 0
        assert len(token) >= 32

        base_url = f"http://127.0.0.1:{port}"
        with httpx.Client(timeout=5.0) as client:
            r_health = client.get(f"{base_url}/health")
            assert r_health.status_code == 200
            assert r_health.json()["ready"] is True

            r_no_auth = client.get(f"{base_url}/api/v1/status")
            assert r_no_auth.status_code == 401

            r_bad_auth = client.get(f"{base_url}/api/v1/status", headers={TOKEN_HEADER_NAME: "bad"})
            assert r_bad_auth.status_code == 401

            r_ok_auth = client.get(f"{base_url}/api/v1/status", headers={TOKEN_HEADER_NAME: token})
            assert r_ok_auth.status_code == 200
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    assert proc.returncode is not None
    if port:
        assert _wait_for_port_closed("127.0.0.1", port, timeout=5.0)
