"""Thin HTTPX embedding client for local llama-server (Step 7B embedding slice).

Boundaries:
- Targets configurable localhost ``127.0.0.1`` llama-server ``POST /v1/embeddings``.
- Generates embeddings in batches (default 16) and strictly validates 1024-dim,
  vector count, finite floats, and non-zero norms.
- Never logs API keys, never starts/stops llama-server, no global client instance.
"""

from __future__ import annotations

import math
from typing import Any
from urllib.parse import urlparse

import httpx

DEFAULT_EMBEDDING_MODEL = "Qwen3-Embedding-0.6B-Q8_0.gguf"
DEFAULT_EMBEDDING_DIM = 1024
DEFAULT_BATCH_SIZE = 16


class EmbeddingClientError(Exception):
    """Raised on embedding API errors or invalid returned vectors."""


def validate_embeddings(
    texts: list[str],
    vectors: list[list[float]],
    expected_dim: int = DEFAULT_EMBEDDING_DIM,
) -> list[list[float]]:
    """Fail-closed validation of count, exact dimension, finiteness, and non-zero norm."""
    if len(vectors) != len(texts):
        raise EmbeddingClientError(
            f"Embedding count mismatch: expected {len(texts)}, got {len(vectors)}."
        )
    validated: list[list[float]] = []
    for idx, vec in enumerate(vectors):
        if not isinstance(vec, (list, tuple)):
            raise EmbeddingClientError(f"Embedding at index {idx} is not a list of floats.")
        if len(vec) != expected_dim:
            raise EmbeddingClientError(
                f"Embedding dimension mismatch at index {idx}: expected {expected_dim}, got {len(vec)}."
            )
        norm_sq = 0.0
        converted: list[float] = []
        for val in vec:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise EmbeddingClientError(f"Non-numeric value in embedding at index {idx}.")
            fval = float(val)
            if not math.isfinite(fval):
                raise EmbeddingClientError(f"NaN or infinite value in embedding at index {idx}.")
            norm_sq += fval * fval
            converted.append(fval)
        if norm_sq <= 0.0:
            raise EmbeddingClientError(f"Zero-norm embedding returned at index {idx}.")
        validated.append(converted)
    return validated


def _validate_localhost_url(base_url: str, exc_cls: type[Exception] = EmbeddingClientError) -> str:
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or parsed.hostname not in ("127.0.0.1", "localhost"):
        raise exc_cls("llama-server URL must use localhost / 127.0.0.1.")
    return base_url.rstrip("/")


class LlamaEmbeddingClient:
    """Stateless-friendly HTTPX client for llama-server ``POST /v1/embeddings``."""

    def __init__(
        self,
        base_url: str,
        model: str = DEFAULT_EMBEDDING_MODEL,
        expected_dim: int = DEFAULT_EMBEDDING_DIM,
        batch_size: int = DEFAULT_BATCH_SIZE,
        api_key: str | None = None,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if batch_size <= 0:
            raise EmbeddingClientError("batch_size must be a positive integer.")
        self.base_url = _validate_localhost_url(base_url, exc_cls=EmbeddingClientError)
        self.model = model
        self.expected_dim = expected_dim
        self.batch_size = batch_size
        self._api_key = api_key
        self.timeout = timeout
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts in batches and validate every returned vector."""
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        url = f"{self.base_url}/v1/embeddings"

        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                payload: dict[str, Any] = {"model": self.model, "input": batch}
                try:
                    resp = client.post(url, json=payload, headers=self._headers())
                except httpx.HTTPError as exc:
                    raise EmbeddingClientError(
                        f"Failed to reach local embedding server ({type(exc).__name__})."
                    ) from exc

                if resp.status_code != 200:
                    raise EmbeddingClientError(
                        f"Embedding server returned HTTP {resp.status_code}."
                    )

                try:
                    body = resp.json()
                    data_items = body["data"]
                except (ValueError, KeyError, TypeError) as exc:
                    raise EmbeddingClientError("Malformed embedding server response.") from exc

                if not isinstance(data_items, list):
                    raise EmbeddingClientError("Embedding response 'data' must be a list.")

                try:
                    ordered = sorted(data_items, key=lambda item: int(item["index"]))
                    raw_vectors = [item["embedding"] for item in ordered]
                except (KeyError, TypeError, ValueError) as exc:
                    raise EmbeddingClientError("Malformed embedding item in response.") from exc

                all_vectors.extend(
                    validate_embeddings(batch, raw_vectors, expected_dim=self.expected_dim)
                )

        return all_vectors


DEFAULT_RERANKER_MODEL = "Qwen3-Reranker-0.6B-Q4_K_M.gguf"


class RerankerClientError(Exception):
    """Raised on reranker API errors or invalid returned scores/indices."""


def validate_rerank_results(
    doc_count: int,
    raw_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validate reranker indices and finite uncalibrated relevance scores."""
    if not isinstance(raw_results, list):
        raise RerankerClientError("Reranker response 'results' must be a list.")
    seen: set[int] = set()
    cleaned: list[dict[str, Any]] = []
    for item in raw_results:
        if not isinstance(item, dict) or "index" not in item or "relevance_score" not in item:
            raise RerankerClientError("Malformed reranker result entry.")
        raw_idx = item["index"]
        raw_score = item["relevance_score"]
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
            raise RerankerClientError("Reranker index must be an integer.")
        if raw_idx < 0 or raw_idx >= doc_count:
            raise RerankerClientError(f"Reranker index {raw_idx} out of range for {doc_count} docs.")
        if raw_idx in seen:
            raise RerankerClientError(f"Duplicate reranker index {raw_idx}.")
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise RerankerClientError("Reranker relevance_score must be numeric.")
        fscore = float(raw_score)
        if not math.isfinite(fscore):
            raise RerankerClientError("Reranker returned NaN or infinite relevance_score.")
        seen.add(raw_idx)
        cleaned.append({"index": raw_idx, "relevance_score": fscore})
    if len(cleaned) != doc_count:
        raise RerankerClientError(
            f"Reranker result count mismatch: expected {doc_count}, got {len(cleaned)}."
        )
    cleaned.sort(key=lambda r: (-r["relevance_score"], r["index"]))
    return cleaned


class LlamaRerankerClient:
    """Stateless-friendly HTTPX client for llama-server ``POST /v1/rerank``."""

    def __init__(
        self,
        base_url: str,
        model: str = DEFAULT_RERANKER_MODEL,
        api_key: str | None = None,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = _validate_localhost_url(base_url, exc_cls=RerankerClientError)
        self.model = model
        self._api_key = api_key
        self.timeout = timeout
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def rerank(self, query: str, documents: list[str]) -> list[dict[str, Any]]:
        """Score candidate documents for ``query``; returns uncalibrated relevance scores."""
        if not documents:
            return []
        url = f"{self.base_url}/v1/rerank"
        payload = {"model": self.model, "query": query, "documents": documents}
        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            try:
                resp = client.post(url, json=payload, headers=self._headers())
            except httpx.HTTPError as exc:
                raise RerankerClientError(
                    f"Failed to reach local reranker server ({type(exc).__name__})."
                ) from exc

        if resp.status_code != 200:
            raise RerankerClientError(f"Reranker server returned HTTP {resp.status_code}.")

        try:
            body = resp.json()
            raw_results = body["results"]
        except (ValueError, KeyError, TypeError) as exc:
            raise RerankerClientError("Malformed reranker server response.") from exc

        return validate_rerank_results(len(documents), raw_results)


DEFAULT_GENERATION_MODEL = "Qwen3-8B-Q4_K_M"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 1024


class GenerationClientError(Exception):
    """Raised on generation API errors, timeouts, or malformed responses."""


class LlamaGenerationClient:
    """Stateless-friendly HTTPX client for llama-server ``POST /v1/chat/completions``."""

    def __init__(
        self,
        base_url: str,
        model: str = DEFAULT_GENERATION_MODEL,
        api_key: str | None = None,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = _validate_localhost_url(base_url, exc_cls=GenerationClientError)
        self.model = model
        self._api_key = api_key
        self.timeout = timeout
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> str:
        """Run non-streaming chat completion and return assistant text."""
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            try:
                resp = client.post(url, json=payload, headers=self._headers())
            except httpx.HTTPError as exc:
                raise GenerationClientError(
                    f"Failed to reach local generation server ({type(exc).__name__})."
                ) from exc

        if resp.status_code != 200:
            raise GenerationClientError(f"Generation server returned HTTP {resp.status_code}.")

        try:
            body = resp.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise GenerationClientError("Malformed generation server response.") from exc

        if not isinstance(content, str):
            raise GenerationClientError("Generation response content must be a string.")
        return content

    def generate_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        is_cancelled: Any = None,
    ):
        """Yield text delta strings from SSE ``data: ...`` lines.

        When ``is_cancelled`` is supplied, a lightweight watcher thread polls it
        every 50 ms and closes the active HTTPX response immediately so blocked
        reads during prefill or inter-token pauses abort promptly and release
        ``ModelManager._lock`` on the owning generator thread.
        """
        import json
        import threading

        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        stop_watch = threading.Event()
        watch_lock = threading.Lock()
        active_client: list[httpx.Client | None] = [None]
        active_resp: list[httpx.Response | None] = [None]

        def _watch_cancel() -> None:
            while not stop_watch.wait(timeout=0.05):
                try:
                    cancelled = bool(is_cancelled())
                except Exception:
                    return
                if cancelled:
                    with watch_lock:
                        resp_to_close = active_resp[0]
                        client_to_close = active_client[0]
                        active_resp[0] = None
                        active_client[0] = None
                    if resp_to_close is not None:
                        try:
                            resp_to_close.close()
                        except Exception:
                            pass
                    if client_to_close is not None:
                        try:
                            client_to_close.close()
                        except Exception:
                            pass
                    return

        watcher: threading.Thread | None = None
        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            if is_cancelled is not None:
                with watch_lock:
                    active_client[0] = client
                watcher = threading.Thread(
                    target=_watch_cancel,
                    name="knowgrid-llama-cancel-watch",
                    daemon=True,
                )
                watcher.start()
            try:
                with client.stream("POST", url, json=payload, headers=self._headers()) as resp:
                    if is_cancelled is not None and is_cancelled():
                        return
                    if is_cancelled is not None:
                        with watch_lock:
                            active_resp[0] = resp
                    if resp.status_code != 200:
                        raise GenerationClientError(
                            f"Generation server returned HTTP {resp.status_code}."
                        )
                    for raw_line in resp.iter_lines():
                        if is_cancelled is not None and is_cancelled():
                            return
                        line = (raw_line or "").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            return
                        try:
                            event = json.loads(data_str)
                            delta = event["choices"][0].get("delta", {}).get("content")
                        except (ValueError, KeyError, IndexError, TypeError) as exc:
                            raise GenerationClientError(
                                "Malformed SSE chunk from generation server."
                            ) from exc
                        if delta:
                            yield str(delta)
            except (httpx.HTTPError, OSError, RuntimeError) as exc:
                if is_cancelled is not None and is_cancelled():
                    return
                raise GenerationClientError(
                    f"Generation stream error ({type(exc).__name__})."
                ) from exc
            finally:
                stop_watch.set()
                with watch_lock:
                    active_resp[0] = None
                    active_client[0] = None
                if watcher is not None:
                    watcher.join(timeout=0.5)
