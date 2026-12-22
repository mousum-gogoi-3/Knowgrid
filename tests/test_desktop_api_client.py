"""Focused tests for desktop/api_client.py (Step 12B1)."""

from __future__ import annotations

import httpx
import pytest

from desktop.api_client import (
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_POOL_TIMEOUT,
    DEFAULT_READ_TIMEOUT,
    DEFAULT_WRITE_TIMEOUT,
    TOKEN_HEADER_NAME,
    ApiClientError,
    BackendApiClient,
    default_http_timeout,
    redact_text,
    validate_loopback_base_url,
)


def test_validate_loopback_base_url_accepts_127_0_0_1_only() -> None:
    assert validate_loopback_base_url("http://127.0.0.1:8123") == "http://127.0.0.1:8123"
    assert validate_loopback_base_url("http://127.0.0.1:8123/") == "http://127.0.0.1:8123"

    for bad in (
        "https://127.0.0.1:8123",
        "http://localhost:8123",
        "http://0.0.0.0:8123",
        "http://192.168.1.5:8123",
        "http://user:pass@127.0.0.1:8123",
        "http://127.0.0.1",
        "http://127.0.0.1:8123/api",
        "http://127.0.0.1:8123?x=1",
    ):
        with pytest.raises(ValueError):
            validate_loopback_base_url(bad)


def test_default_http_timeout_is_explicit() -> None:
    timeout = default_http_timeout()
    assert timeout.connect == DEFAULT_CONNECT_TIMEOUT
    assert timeout.read == DEFAULT_READ_TIMEOUT
    assert timeout.write == DEFAULT_WRITE_TIMEOUT
    assert timeout.pool == DEFAULT_POOL_TIMEOUT


def test_health_omits_token_and_status_sends_token() -> None:
    seen_headers: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append((request.url.path, request.headers.get(TOKEN_HEADER_NAME)))
        return httpx.Response(200, json={"status": "ok", "ready": True, "database_ready": True})

    secret = "super-secret-launch-token-123"
    client = BackendApiClient(
        base_url="http://127.0.0.1:9001",
        token=secret,
        transport=httpx.MockTransport(handler),
    )

    assert client.get_health()["ready"] is True
    assert client.get_status()["ready"] is True
    assert seen_headers == [
        ("/health", None),
        ("/api/v1/status", secret),
    ]
    assert secret not in repr(client)


def test_auth_error_401_and_missing_token_do_not_leak_secret() -> None:
    secret = "secret-xyz-987"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": f"bad token {secret}"})

    client = BackendApiClient(
        base_url="http://127.0.0.1:9002",
        token=secret,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ApiClientError) as exc_info:
        client.get_status()
    assert exc_info.value.is_auth_error is True
    assert exc_info.value.status_code == 401
    assert secret not in exc_info.value.message

    client.clear_credentials()
    assert client.base_url is None
    with pytest.raises(ApiClientError) as uncfg:
        client.get_health()
    assert uncfg.value.is_connection_error is True


def test_error_detail_redacts_secrets_and_windows_paths() -> None:
    secret = "tok-abc-123"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            json={
                "detail": (
                    f"Failed at D:\\Knowgrid\\database\\knowgrid.db "
                    f"and \\\\server\\share\\file.txt with {secret} "
                    f"X-Knowgrid-Token: leaked-val"
                )
            },
        )

    client = BackendApiClient(
        base_url="http://127.0.0.1:9003",
        token=secret,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ApiClientError) as exc_info:
        client.get_status()

    msg = exc_info.value.message
    assert exc_info.value.status_code == 500
    assert secret not in msg
    assert "leaked-val" not in msg
    assert "D:\\Knowgrid" not in msg
    assert "\\\\server\\share" not in msg
    assert "[PATH]" in msg
    assert "[REDACTED]" in msg


def test_timeout_and_connect_errors_are_mapped_cleanly() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out reading D:\\Knowgrid\\secret")

    client_timeout = BackendApiClient(
        base_url="http://127.0.0.1:9004",
        token="secret-t",
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(ApiClientError) as exc_t:
        client_timeout.get_health()
    assert exc_t.value.is_timeout is True
    assert exc_t.value.is_connection_error is True
    assert "D:\\Knowgrid" not in exc_t.value.message

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    client_conn = BackendApiClient(
        base_url="http://127.0.0.1:9005",
        token="secret-c",
        transport=httpx.MockTransport(connect_handler),
    )
    with pytest.raises(ApiClientError) as exc_c:
        client_conn.get_health()
    assert exc_c.value.is_connection_error is True
    assert exc_c.value.is_timeout is False


def test_redact_text_handles_none_and_env_assignment() -> None:
    assert redact_text(None) == ""
    out = redact_text("KNOWGRID_AUTH_TOKEN=mysecret C:/Users/Alice/doc.pdf", secret="other")
    assert "mysecret" not in out
    assert "C:/Users/Alice" not in out
    assert "[REDACTED]" in out
    assert "[PATH]" in out


def test_quota_list_get_document_and_auth_headers() -> None:
    seen: list[tuple[str, str, str | None]] = []
    secret = "tok-lib-123"

    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.query.decode("utf-8") if isinstance(request.url.query, bytes) else str(request.url.query)
        seen.append((request.url.path, q, request.headers.get(TOKEN_HEADER_NAME)))
        if request.url.path == "/api/v1/documents/quota":
            return httpx.Response(
                200,
                json={
                    "file_count": 2,
                    "max_files": 500,
                    "total_bytes": 4096,
                    "max_bytes": 1073741824,
                    "remaining_bytes": 1073737728,
                    "max_file_bytes": 104857600,
                },
            )
        if request.url.path == "/api/v1/documents":
            return httpx.Response(
                200,
                json={
                    "documents": [
                        {
                            "id": "doc1",
                            "original_filename": "notes.pdf",
                            "file_type": "pdf",
                            "file_size_bytes": 2048,
                            "status": "active",
                            "chunk_count": 4,
                        }
                    ]
                },
            )
        if request.url.path == "/api/v1/documents/doc 1":
            return httpx.Response(200, json={"id": "doc 1", "status": "active"})
        return httpx.Response(404, json={"detail": "Document not found."})

    client = BackendApiClient(
        base_url="http://127.0.0.1:9010",
        token=secret,
        transport=httpx.MockTransport(handler),
    )

    quota = client.get_quota()
    assert quota["file_count"] == 2
    assert quota["max_files"] == 500

    docs = client.list_documents(status="active", file_type="pdf")
    assert len(docs["documents"]) == 1
    assert docs["documents"][0]["original_filename"] == "notes.pdf"

    single = client.get_document("doc 1")
    assert single["id"] == "doc 1"

    with pytest.raises(ValueError):
        client.get_document("   ")

    with pytest.raises(ApiClientError) as exc_404:
        client.get_document("missing")
    assert exc_404.value.status_code == 404

    assert all(tok == secret for _, _, tok in seen)
    assert any("status=active" in q and "file_type=pdf" in q for _, q, _ in seen)


def test_index_status_200_503_and_malformed_responses() -> None:
    mode = {"case": "sync"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/documents/index-status":
            if mode["case"] == "sync":
                return httpx.Response(200, json={"in_sync": True, "chroma": {"count": 4}, "bm25": {"count": 4}})
            if mode["case"] == "out":
                return httpx.Response(200, json={"in_sync": False})
            if mode["case"] == "503":
                return httpx.Response(503, json={"detail": "Indexing service is not configured."})
            return httpx.Response(200, json={"in_sync": "not-a-bool"})
        if request.url.path == "/api/v1/documents/quota":
            return httpx.Response(200, json={"file_count": "bad"})
        return httpx.Response(200, json={"documents": "not-a-list"})

    client = BackendApiClient(
        base_url="http://127.0.0.1:9011",
        token="tok-idx-1",
        transport=httpx.MockTransport(handler),
    )

    assert client.get_index_status()["available"] is True
    assert client.get_index_status()["in_sync"] is True

    mode["case"] = "out"
    assert client.get_index_status()["in_sync"] is False

    mode["case"] = "503"
    assert client.get_index_status() == {"available": False, "in_sync": None}

    mode["case"] = "bad"
    with pytest.raises(ApiClientError):
        client.get_index_status()
    with pytest.raises(ApiClientError):
        client.get_quota()
    with pytest.raises(ApiClientError):
        client.list_documents()


def test_iter_sse_events_comments_multiline_unknown_and_malformed() -> None:
    from desktop.api_client import iter_sse_events

    lines = [
        ": keepalive comment",
        "",
        "event: future_unknown",
        'data: {"ignored": true}',
        "",
        "event: token",
        'data: {"delta":',
        'data: "hello"}',
        "",
        "event: done",
        'data: {"status": "complete", "verification_status": "unverified"}',
        "",
    ]
    events = list(iter_sse_events(lines))
    assert events == [
        ("token", {"delta": "hello"}),
        ("done", {"status": "complete", "verification_status": "unverified"}),
    ]

    with pytest.raises(ApiClientError):
        list(iter_sse_events(["event: token", "data: {not-json}", ""]))

    with pytest.raises(ApiClientError):
        list(iter_sse_events(["event: token", 'data: ["not-a-dict"]', ""]))


def test_stream_rag_generate_events_errors_eof_and_cancel() -> None:
    import json
    import threading
    from desktop.api_client import DEFAULT_STREAM_READ_TIMEOUT, default_stream_timeout

    st = default_stream_timeout()
    assert st.connect == 5.0
    assert st.read == DEFAULT_STREAM_READ_TIMEOUT == 120.0
    assert st.write == 15.0
    assert st.pool == 5.0

    secret = "tok-rag-secret-777"
    mode = {"case": "ok"}
    cancel = threading.Event()
    received: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get(TOKEN_HEADER_NAME) == secret
        assert request.url.path == "/api/v1/rag/generate"
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True

        if mode["case"] == "400":
            return httpx.Response(400, json={"detail": "Query must not be empty."})
        if mode["case"] == "503":
            return httpx.Response(503, json={"detail": f"Unconfigured at D:\\Knowgrid\\x {secret}"})
        if mode["case"] == "timeout":
            raise httpx.ReadTimeout("stream read timeout")
        if mode["case"] == "eof":
            raw = 'event: meta\ndata: {"citations": [], "degraded": false}\n\nevent: token\ndata: {"delta": "Part"}\n\n'
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=raw.encode("utf-8"))

        raw = (
            'event: meta\ndata: {"citations": [{"index": 1, "filename": "a.pdf", "page_number": 2, "snippet": "s"}], '
            '"degraded": false, "answer_source_hint": "document", "verification_status": "unverified"}\n\n'
            'event: token\ndata: {"delta": "Hello "}\n\n'
            'event: token\ndata: {"delta": "world"}\n\n'
            'event: verification\ndata: {"status": "supported", "warnings": []}\n\n'
            'event: done\ndata: {"status": "complete", "verification_status": "supported"}\n\n'
        )
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=raw.encode("utf-8"))

    client = BackendApiClient(
        base_url="http://127.0.0.1:9020",
        token=secret,
        transport=httpx.MockTransport(handler),
    )

    # Full happy path
    client.stream_rag_generate("What is Knowgrid?", cancel_event=cancel, on_event=lambda e, p: received.append((e, p)))
    assert [e for e, _ in received] == ["meta", "token", "token", "verification", "done"]
    assert received[-1][1]["status"] == "complete"

    # Cancellation stops stream cleanly
    received.clear()
    cancel_mid = threading.Event()

    def _on_ev_cancel(e: str, p: dict) -> None:
        received.append((e, p))
        if e == "token":
            cancel_mid.set()

    client.stream_rag_generate("Cancel test", cancel_event=cancel_mid, on_event=_on_ev_cancel)
    assert received[-1] == ("done", {"status": "stopped", "verification_status": "incomplete"})

    # Clean EOF without done -> error/incomplete
    received.clear()
    mode["case"] = "eof"
    client.stream_rag_generate("EOF test", cancel_event=cancel, on_event=lambda e, p: received.append((e, p)))
    assert received[-1][0] == "done"
    assert received[-1][1]["status"] == "error"
    assert received[-1][1]["verification_status"] == "incomplete"

    # Pre-stream 400 and redacted 503
    mode["case"] = "400"
    with pytest.raises(ApiClientError) as e400:
        client.stream_rag_generate("Valid?", cancel_event=cancel, on_event=lambda *_: None)
    assert e400.value.status_code == 400

    mode["case"] = "503"
    with pytest.raises(ApiClientError) as e503:
        client.stream_rag_generate("Valid?", cancel_event=cancel, on_event=lambda *_: None)
    assert e503.value.status_code == 503
    assert secret not in e503.value.message
    assert "D:\\Knowgrid" not in e503.value.message

    # Timeout
    mode["case"] = "timeout"
    with pytest.raises(ApiClientError) as eto:
        client.stream_rag_generate("Valid?", cancel_event=cancel, on_event=lambda *_: None)
    assert eto.value.is_timeout is True


def test_upload_document_streaming_multipart_timeouts_and_errors(tmp_path) -> None:
    from desktop.api_client import (
        DEFAULT_UPLOAD_READ_TIMEOUT,
        DEFAULT_UPLOAD_WRITE_TIMEOUT,
        default_upload_timeout,
    )

    ut = default_upload_timeout()
    assert ut.connect == 5.0
    assert ut.read == DEFAULT_UPLOAD_READ_TIMEOUT == 60.0
    assert ut.write == DEFAULT_UPLOAD_WRITE_TIMEOUT == 60.0
    assert ut.pool == 5.0

    sample = tmp_path / "notes.txt"
    sample.write_text("Hello Knowgrid!", encoding="utf-8")

    secret = "tok-upload-secret-888"
    mode = {"case": "ok"}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/v1/documents"
        assert request.headers.get(TOKEN_HEADER_NAME) == secret
        ctype = request.headers.get("content-type", "")
        assert "multipart/form-data" in ctype
        raw_body = request.read()
        assert b'name="file"' in raw_body
        assert b"notes.txt" in raw_body
        assert b"Hello Knowgrid!" in raw_body

        if mode["case"] == "409":
            return httpx.Response(409, json={"detail": "Duplicate document already exists."})
        if mode["case"] == "413":
            return httpx.Response(413, json={"detail": "File exceeds the maximum allowed size of 100 MB."})
        if mode["case"] == "422":
            return httpx.Response(422, json={"detail": f"Quota exceeded at D:\\Knowgrid\\lib {secret}"})
        if mode["case"] == "bad":
            return httpx.Response(202, json={"status": "pending"})  # missing id
        return httpx.Response(
            202,
            json={
                "id": "doc-123",
                "original_filename": "notes.txt",
                "file_type": "txt",
                "file_size_bytes": 15,
                "status": "pending",
            },
        )

    client = BackendApiClient(
        base_url="http://127.0.0.1:9030",
        token=secret,
        transport=httpx.MockTransport(handler),
    )

    resp = client.upload_document(sample)
    assert resp["id"] == "doc-123"
    assert resp["status"] == "pending"

    # Error mappings + redaction
    mode["case"] = "409"
    with pytest.raises(ApiClientError) as e409:
        client.upload_document(sample)
    assert e409.value.status_code == 409

    mode["case"] = "413"
    with pytest.raises(ApiClientError) as e413:
        client.upload_document(sample)
    assert e413.value.status_code == 413

    mode["case"] = "422"
    with pytest.raises(ApiClientError) as e422:
        client.upload_document(sample)
    assert e422.value.status_code == 422
    assert secret not in e422.value.message
    assert "D:\\Knowgrid" not in e422.value.message

    mode["case"] = "bad"
    with pytest.raises(ApiClientError):
        client.upload_document(sample)

    # Local validation (no network call)
    with pytest.raises(ApiClientError):
        client.upload_document(tmp_path / "missing.pdf")

    bad_ext = tmp_path / "script.exe"
    bad_ext.write_bytes(b"mz")
    with pytest.raises(ApiClientError) as e_ext:
        client.upload_document(bad_ext)
    assert e_ext.value.status_code == 400

    empty_file = tmp_path / "empty.txt"
    empty_file.write_bytes(b"")
    with pytest.raises(ApiClientError) as e_empty:
        client.upload_document(empty_file)
    assert e_empty.value.status_code == 400


def test_delete_replace_and_rebuild_indexes_contracts(tmp_path) -> None:
    from desktop.api_client import DEFAULT_REBUILD_READ_TIMEOUT, default_rebuild_timeout

    rt = default_rebuild_timeout()
    assert rt.connect == 5.0
    assert rt.read == DEFAULT_REBUILD_READ_TIMEOUT == 300.0
    assert rt.write == 15.0
    assert rt.pool == 5.0

    sample = tmp_path / "v2.docx"
    sample.write_bytes(b"PK\x03\x04fake-docx")
    secret = "tok-mgmt-999"
    mode = {"case": "ok"}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get(TOKEN_HEADER_NAME) == secret
        if request.method == "DELETE" and request.url.path == "/api/v1/documents/doc-a":
            if mode["case"] == "404":
                return httpx.Response(404, json={"detail": "Document not found."})
            return httpx.Response(
                200,
                json={
                    "id": "doc-a",
                    "status": "deleted",
                    "cleanup_pending": mode["case"] == "pending",
                    "index_in_sync": mode["case"] != "pending",
                },
            )
        if request.method == "PUT" and request.url.path == "/api/v1/documents/doc-a":
            assert "multipart/form-data" in request.headers.get("content-type", "")
            raw = request.read()
            assert b'name="file"' in raw
            assert b"v2.docx" in raw
            if mode["case"] == "409":
                return httpx.Response(409, json={"detail": "Another replacement is already pending."})
            return httpx.Response(
                202,
                json={
                    "id": "doc-b",
                    "original_filename": "v2.docx",
                    "status": "pending",
                    "replaces_doc_id": "doc-a",
                },
            )
        if request.method == "POST" and request.url.path == "/api/v1/documents/rebuild-indexes":
            if mode["case"] == "503":
                return httpx.Response(503, json={"detail": "Indexing service or embedding function is not configured."})
            if mode["case"] == "500":
                return httpx.Response(500, json={"detail": f"Rebuild aborted at D:\\Knowgrid\\idx {secret}"})
            return httpx.Response(
                200,
                json={
                    "indexed_docs": 3,
                    "total_chunks": 42,
                    "missing_chunk_files": ["d9"],
                    "failed_docs": [],
                },
            )
        return httpx.Response(400, json={"detail": "Unexpected request"})

    client = BackendApiClient(
        base_url="http://127.0.0.1:9040",
        token=secret,
        transport=httpx.MockTransport(handler),
    )

    # Delete clean & cleanup_pending & 404
    d_ok = client.delete_document("doc-a")
    assert d_ok["status"] == "deleted"
    assert d_ok["cleanup_pending"] is False

    mode["case"] = "pending"
    d_pend = client.delete_document("doc-a")
    assert d_pend["cleanup_pending"] is True

    mode["case"] = "404"
    with pytest.raises(ApiClientError) as e404:
        client.delete_document("doc-a")
    assert e404.value.status_code == 404

    # Replace 202 & 409
    mode["case"] = "ok"
    r_ok = client.replace_document("doc-a", sample)
    assert r_ok["id"] == "doc-b"
    assert r_ok["status"] == "pending"
    assert r_ok["replaces_doc_id"] == "doc-a"

    mode["case"] = "409"
    with pytest.raises(ApiClientError) as e409:
        client.replace_document("doc-a", sample)
    assert e409.value.status_code == 409

    # Rebuild 200, 503, and redacted 500
    mode["case"] = "ok"
    rb_ok = client.rebuild_indexes()
    assert rb_ok["available"] is True
    assert rb_ok["indexed_docs"] == 3
    assert rb_ok["total_chunks"] == 42
    assert rb_ok["missing_chunk_files"] == ["d9"]

    mode["case"] = "503"
    rb_503 = client.rebuild_indexes()
    assert rb_503["available"] is False

    mode["case"] = "500"
    with pytest.raises(ApiClientError) as e500:
        client.rebuild_indexes()
    assert e500.value.status_code == 500
    assert secret not in e500.value.message
    assert "D:\\Knowgrid" not in e500.value.message


def test_search_documents_contracts_degraded_empty_and_errors() -> None:
    import json
    from desktop.api_client import DEFAULT_SEARCH_READ_TIMEOUT, default_search_timeout

    st = default_search_timeout()
    assert st.connect == 5.0
    assert st.read == DEFAULT_SEARCH_READ_TIMEOUT == 60.0
    assert st.write == 15.0
    assert st.pool == 5.0

    secret = "tok-search-555"
    mode = {"case": "ok"}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/v1/retrieval/search"
        assert request.headers.get(TOKEN_HEADER_NAME) == secret
        body = json.loads(request.content.decode("utf-8"))
        assert body == {"query": "hybrid retrieval"}

        if mode["case"] == "empty_library":
            return httpx.Response(
                200,
                json={"query": "hybrid retrieval", "status": "empty_library", "degraded": False, "failed_sources": [], "warnings": [], "score_note": "note", "results": []},
            )
        if mode["case"] == "degraded":
            return httpx.Response(
                200,
                json={
                    "query": "hybrid retrieval",
                    "status": "degraded",
                    "degraded": True,
                    "rerank_applied": False,
                    "failed_sources": ["vector"],
                    "warnings": ["Vector failed."],
                    "score_note": "uncalibrated",
                    "results": [{"chunk_id": "c1", "document_id": "d1", "filename": "a.pdf", "text": "hit", "rrf_score": 0.016, "rerank_score": None}],
                },
            )
        if mode["case"] == "503":
            return httpx.Response(503, json={"detail": f"Both sources failed at D:\\Knowgrid\\idx {secret}"})
        if mode["case"] == "bad":
            return httpx.Response(200, json={"status": "ok", "results": "not-a-list"})
        return httpx.Response(
            200,
            json={
                "query": "hybrid retrieval",
                "status": "ok",
                "degraded": False,
                "rerank_applied": True,
                "failed_sources": [],
                "warnings": [],
                "score_note": "uncalibrated",
                "results": [{"chunk_id": "c1", "document_id": "d1", "filename": "a.pdf", "page_number": 2, "section_title": "Sec", "text": "hit", "vector_rank": 1, "bm25_rank": 2, "rrf_score": 0.032, "rerank_score": 0.85}],
            },
        )

    client = BackendApiClient(
        base_url="http://127.0.0.1:9050",
        token=secret,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(ApiClientError) as e_blank:
        client.search_documents("   ")
    assert e_blank.value.status_code == 400

    res = client.search_documents("hybrid retrieval")
    assert res["status"] == "ok"
    assert res["results"][0]["chunk_id"] == "c1"

    mode["case"] = "empty_library"
    assert client.search_documents("hybrid retrieval")["status"] == "empty_library"

    mode["case"] = "degraded"
    deg = client.search_documents("hybrid retrieval")
    assert deg["degraded"] is True
    assert deg["failed_sources"] == ["vector"]

    mode["case"] = "503"
    with pytest.raises(ApiClientError) as e503:
        client.search_documents("hybrid retrieval")
    assert e503.value.status_code == 503
    assert secret not in e503.value.message
    assert "D:\\Knowgrid" not in e503.value.message

    mode["case"] = "bad"
    with pytest.raises(ApiClientError):
        client.search_documents("hybrid retrieval")
