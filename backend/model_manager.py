"""Single-active-model llama-server lifecycle manager (Step 10B).

Design constraints:
- Respects 8 GB VRAM: at most ONE model slot loaded at a time under a lock.
- Binds llama-server strictly to ``127.0.0.1`` on an OS-selected free port with
  a cryptographically random per-launch ``--api-key`` (never logged or exposed).
- Reuses existing read-only external Ollama Qwen3 8B blob & D:\\llama via settings.
- Includes ``adapter_path`` hook (``--lora``) for Base V1.1 QLoRA (unused in V1.0).
"""

from __future__ import annotations

import logging
import secrets
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx

from backend.llama_client import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    LlamaEmbeddingClient,
    LlamaGenerationClient,
    LlamaRerankerClient,
)
from config.paths import AppPaths
from config.settings import Settings

DEFAULT_CONTEXT_SIZE = 4096
VALID_SLOTS = ("embedding", "reranker", "generation")


class ModelManagerError(Exception):
    """Raised when llama-server binary, model file, or startup fails."""


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ModelManager:
    """Manages one local ``llama-server`` process at a time across 3 model slots."""

    def __init__(
        self,
        settings: Settings,
        paths: AppPaths,
        context_size: int = DEFAULT_CONTEXT_SIZE,
        n_gpu_layers: int = -1,
        startup_timeout: float = 60.0,
        logger: logging.Logger | None = None,
        popen_fn: Callable[..., Any] = subprocess.Popen,
        health_check_fn: Callable[[str, str], bool] | None = None,
    ) -> None:
        self.settings = settings
        self.paths = paths
        self.context_size = int(context_size)
        self.n_gpu_layers = int(n_gpu_layers)
        self.startup_timeout = float(startup_timeout)
        self.logger = logger or logging.getLogger("knowgrid_backend")
        self._popen = popen_fn
        self._health_check = health_check_fn or self._default_health_check

        self._lock = threading.RLock()
        self._proc: Any = None
        self._active_slot: str | None = None
        self._active_port: int | None = None
        self._api_key: str | None = None

    def _server_binary(self) -> Path:
        if not self.settings.llama_dir:
            raise ModelManagerError("llama_dir is not configured in settings.json.")
        exe = Path(self.settings.llama_dir) / "llama-server.exe"
        if not exe.exists():
            raise ModelManagerError("Configured llama-server binary was not found.")
        return exe

    def _model_path(self, slot: str) -> Path:
        if slot == "embedding":
            p = self.paths.models_dir / self.settings.embedding_model_file
        elif slot == "reranker":
            p = self.paths.models_dir / self.settings.reranker_model_file
        elif slot == "generation":
            if not self.settings.generation_model_path:
                raise ModelManagerError("generation_model_path is not configured in settings.json.")
            p = Path(self.settings.generation_model_path)
        else:
            raise ModelManagerError(f"Unknown model slot: {slot!r}")

        if not p.exists():
            raise ModelManagerError(f"Model file for slot '{slot}' was not found.")
        return p

    def _build_command(self, slot: str, port: int, api_key: str) -> list[str]:
        exe = self._server_binary()
        model_path = self._model_path(slot)
        cmd = [
            str(exe),
            "-m",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--api-key",
            api_key,
            "-c",
            str(self.context_size),
            "-ngl",
            str(self.n_gpu_layers),
        ]
        if slot == "embedding":
            cmd.extend(["--embedding", "--pooling", "last"])
        elif slot == "reranker":
            cmd.extend(["--reranking", "--pooling", "rank"])
        elif slot == "generation" and self.settings.adapter_path:
            # Base V1.1 hook (unused when adapter_path is empty in Base V1.0).
            adapter = Path(self.settings.adapter_path)
            if not adapter.exists():
                raise ModelManagerError("Configured LoRA adapter file was not found.")
            cmd.extend(["--lora", str(adapter)])
        return cmd

    @staticmethod
    def _default_health_check(base_url: str, api_key: str) -> bool:
        try:
            with httpx.Client(timeout=1.5) as client:
                r = client.get(
                    f"{base_url}/health",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                return r.status_code == 200
        except httpx.HTTPError:
            return False

    def _wait_ready(self, base_url: str, api_key: str, proc: Any) -> None:
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise ModelManagerError("llama-server exited unexpectedly during startup.")
            if self._health_check(base_url, api_key):
                return
            time.sleep(0.25)
        raise ModelManagerError("Timed out waiting for llama-server to become ready.")

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._active_slot = None
        self._active_port = None
        self._api_key = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        except Exception as exc:
            self.logger.warning("Error stopping llama-server (%s)", type(exc).__name__)

    def ensure_model(self, slot: str) -> tuple[str, str]:
        """Ensure ``slot`` is the sole loaded model; return ``(base_url, api_key)``."""
        if slot not in VALID_SLOTS:
            raise ModelManagerError(f"Unknown model slot: {slot!r}")
        with self._lock:
            if (
                self._active_slot == slot
                and self._proc is not None
                and self._proc.poll() is None
                and self._active_port is not None
                and self._api_key is not None
            ):
                return f"http://127.0.0.1:{self._active_port}", self._api_key

            # Single-active-model rule: unload previous slot before starting new one.
            self._stop_locked()

            port = _pick_free_loopback_port()
            api_key = secrets.token_urlsafe(24)
            cmd = self._build_command(slot, port, api_key)
            base_url = f"http://127.0.0.1:{port}"
            try:
                proc = self._popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError as exc:
                raise ModelManagerError(
                    f"Failed to launch llama-server ({type(exc).__name__})."
                ) from exc

            try:
                self._wait_ready(base_url, api_key, proc)
            except Exception:
                self._proc = proc
                self._stop_locked()
                raise

            self._proc = proc
            self._active_slot = slot
            self._active_port = port
            self._api_key = api_key
            self.logger.info("Loaded llama-server slot=%s on 127.0.0.1:%d", slot, port)
            return base_url, api_key

    def unload_all(self) -> None:
        """Stop any active llama-server process cleanly."""
        with self._lock:
            self._stop_locked()

    @property
    def active_slot(self) -> str | None:
        with self._lock:
            return self._active_slot

    def embed_fn(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using the managed ``embedding`` slot."""
        with self._lock:
            base_url, api_key = self.ensure_model("embedding")
            client = LlamaEmbeddingClient(
                base_url=base_url,
                model=self.settings.embedding_model_file,
                expected_dim=self.settings.embedding_dim or DEFAULT_EMBEDDING_DIM,
                api_key=api_key,
            )
            return client.embed(texts)

    def rerank_fn(self, query: str, documents: list[str]) -> list[dict[str, Any]]:
        """Rerank documents using the managed ``reranker`` slot."""
        with self._lock:
            base_url, api_key = self.ensure_model("reranker")
            client = LlamaRerankerClient(
                base_url=base_url,
                model=self.settings.reranker_model_file,
                api_key=api_key,
            )
            return client.rerank(query, documents)

    def generate_fn(
        self,
        messages: list[dict[str, str]],
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> str:
        """Run non-streaming generation using the managed ``generation`` slot."""
        with self._lock:
            base_url, api_key = self.ensure_model("generation")
            client = LlamaGenerationClient(base_url=base_url, api_key=api_key)
            return client.generate(messages, temperature=temperature, max_tokens=max_tokens)

    def generate_stream_fn(
        self,
        messages: list[dict[str, str]],
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[str]:
        """Yield streamed tokens while holding the single-active-model lock.

        Note: Must be iterated and closed on a single owning thread because
        ``self._lock`` is a thread-affine ``threading.RLock``.
        """
        if is_cancelled is not None and is_cancelled():
            return
        with self._lock:
            if is_cancelled is not None and is_cancelled():
                return
            base_url, api_key = self.ensure_model("generation")
            client = LlamaGenerationClient(base_url=base_url, api_key=api_key)
            yield from client.generate_stream(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                is_cancelled=is_cancelled,
            )
