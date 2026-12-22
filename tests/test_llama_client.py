"""Focused tests for LlamaEmbeddingClient using httpx.MockTransport (no server needed)."""

from __future__ import annotations

import json

import httpx
import pytest

from backend.llama_client import (
    DEFAULT_EMBEDDING_DIM,
    EmbeddingClientError,
    LlamaEmbeddingClient,
    validate_embeddings,
)


def _unit_vec(seed: float = 1.0, dim: int = DEFAULT_EMBEDDING_DIM) -> list[float]:
    v = [0.0] * dim
    v[0] = seed
    return v


def test_embedding_client_batches_and_preserves_index_order() -> None:
    calls: list[dict] = []
    auth_headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth_headers.append(request.headers.get("authorization"))
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        # Return items out of order to verify sorting by 'index'
        n = len(body["input"])
        data = [
            {"index": i, "embedding": _unit_vec(float(i + 1))}
            for i in reversed(range(n))
        ]
        return httpx.Response(200, json={"data": data})

    client = LlamaEmbeddingClient(
        base_url="http://127.0.0.1:18080",
        batch_size=2,
        api_key="secret-test-key",
        transport=httpx.MockTransport(handler),
    )
    vecs = client.embed(["a", "b", "c"])
    assert len(vecs) == 3
    assert len(calls) == 2  # batches of [a,b] and [c]
    assert vecs[0][0] == 1.0
    assert vecs[1][0] == 2.0
    assert vecs[2][0] == 1.0
    assert all(h == "Bearer secret-test-key" for h in auth_headers)


def test_rejects_non_localhost_url() -> None:
    with pytest.raises(EmbeddingClientError):
        LlamaEmbeddingClient(base_url="http://example.com:8080")


def test_http_error_and_api_key_not_leaked() -> None:
    secret = "super-secret-api-key-999"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server error")

    client = LlamaEmbeddingClient(
        base_url="http://127.0.0.1:18080",
        api_key=secret,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(EmbeddingClientError) as exc:
        client.embed(["hello"])
    assert secret not in str(exc.value)


def test_validate_embeddings_rejects_bad_vectors() -> None:
    # Wrong count
    with pytest.raises(EmbeddingClientError):
        validate_embeddings(["a", "b"], [_unit_vec()])
    # Wrong dimension
    with pytest.raises(EmbeddingClientError):
        validate_embeddings(["a"], [_unit_vec(dim=512)])
    # NaN
    nan_vec = _unit_vec()
    nan_vec[3] = float("nan")
    with pytest.raises(EmbeddingClientError):
        validate_embeddings(["a"], [nan_vec])
    # Infinity
    inf_vec = _unit_vec()
    inf_vec[5] = float("inf")
    with pytest.raises(EmbeddingClientError):
        validate_embeddings(["a"], [inf_vec])
    # Zero vector
    with pytest.raises(EmbeddingClientError):
        validate_embeddings(["a"], [[0.0] * DEFAULT_EMBEDDING_DIM])
