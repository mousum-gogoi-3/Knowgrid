"""Loopback-only HTTP client for the Knowgrid desktop shell (Step 12B1).

Boundary rules:
- Zero imports from ``backend.*``.
- Communicates exclusively with ``http://127.0.0.1:<port>``.
- Sends ``X-Knowgrid-Token`` only on authenticated ``/api/v1/*`` requests.
- Redacts active tokens and local filesystem paths from all error messages.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator
from urllib.parse import quote, urlparse

import httpx

TOKEN_HEADER_NAME = "X-Knowgrid-Token"
LOCAL_HOST = "127.0.0.1"

DEFAULT_CONNECT_TIMEOUT = 5.0
DEFAULT_READ_TIMEOUT = 15.0
DEFAULT_WRITE_TIMEOUT = 15.0
DEFAULT_POOL_TIMEOUT = 5.0

DEFAULT_STREAM_READ_TIMEOUT = 120.0
DEFAULT_UPLOAD_READ_TIMEOUT = 60.0
DEFAULT_UPLOAD_WRITE_TIMEOUT = 60.0
DEFAULT_REBUILD_READ_TIMEOUT = 300.0
DEFAULT_SEARCH_READ_TIMEOUT = 60.0
MAX_UPLOAD_FILE_BYTES = 100 * 1024 * 1024  # 100 MB backend limit
SUPPORTED_UPLOAD_EXTENSIONS = frozenset({".pdf", ".txt", ".docx"})
KNOWN_RAG_SSE_EVENTS = frozenset({"meta", "token", "verification", "done"})


class StreamCancelHandle:
    """Thread-safe cancellation handle that can promptly abort a blocked HTTPX stream."""

    def __init__(self, event: threading.Event | None = None) -> None:
        self._lock = threading.Lock()
        self.event: threading.Event = event or threading.Event()
        self._client: httpx.Client | None = None
        self._response: httpx.Response | None = None

    def attach_client(self, client: httpx.Client) -> bool:
        """Attach active HTTPX client before sending headers so prefill stalls abort."""
        with self._lock:
            if self.event.is_set():
                should_close = True
            else:
                self._client = client
                should_close = False
        if should_close:
            self._safe_close(client)
            return False
        return True

    def detach_client(self, client: httpx.Client) -> None:
        with self._lock:
            if self._client is client:
                self._client = None

    def attach(self, response: httpx.Response) -> bool:
        """Attach active streaming response; returns False if already cancelled."""
        with self._lock:
            if self.event.is_set():
                should_close = True
            else:
                self._response = response
                should_close = False
        if should_close:
            self._safe_close(response)
            return False
        return True

    def detach(self, response: httpx.Response) -> None:
        """Detach active response once the worker exits the stream context."""
        with self._lock:
            if self._response is response:
                self._response = None

    def cancel(self) -> None:
        """Signal cancellation and immediately close any active response/client."""
        with self._lock:
            self.event.set()
            resp = self._response
            client = self._client
            self._response = None
            self._client = None
        if resp is not None:
            self._safe_close(resp)
        if client is not None:
            self._safe_close(client)

    @staticmethod
    def _safe_close(obj: Any) -> None:
        try:
            obj.close()
        except Exception:
            pass

# Matches Windows drive-letter paths (e.g. D:\Knowgrid\foo.db or C:/Users/me/file)
_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s\"'<>|;*?]+")
# Matches Windows UNC paths (e.g. \\server\share\file)
_UNC_PATH_RE = re.compile(r"\\\\[^\s\"'<>|;*?\\]+\\[^\s\"'<>|;*?]+")
# Matches accidental header/env token leaks
_TOKEN_KV_RE = re.compile(
    r"(?i)(X-Knowgrid-Token|KNOWGRID_AUTH_TOKEN)\s*[:=]\s*[^\s,;\"']+"
)


def default_http_timeout() -> httpx.Timeout:
    """Return explicit connect/read/write/pool timeouts for standard API calls."""
    return httpx.Timeout(
        connect=DEFAULT_CONNECT_TIMEOUT,
        read=DEFAULT_READ_TIMEOUT,
        write=DEFAULT_WRITE_TIMEOUT,
        pool=DEFAULT_POOL_TIMEOUT,
    )


def default_stream_timeout() -> httpx.Timeout:
    """Return explicit connect/read/write/pool timeouts for RAG SSE streams."""
    return httpx.Timeout(
        connect=DEFAULT_CONNECT_TIMEOUT,
        read=DEFAULT_STREAM_READ_TIMEOUT,
        write=DEFAULT_WRITE_TIMEOUT,
        pool=DEFAULT_POOL_TIMEOUT,
    )


def default_upload_timeout() -> httpx.Timeout:
    """Return explicit connect/read/write/pool timeouts for document uploads."""
    return httpx.Timeout(
        connect=DEFAULT_CONNECT_TIMEOUT,
        read=DEFAULT_UPLOAD_READ_TIMEOUT,
        write=DEFAULT_UPLOAD_WRITE_TIMEOUT,
        pool=DEFAULT_POOL_TIMEOUT,
    )


def default_rebuild_timeout() -> httpx.Timeout:
    """Return explicit connect/read/write/pool timeouts for synchronous index rebuild."""
    return httpx.Timeout(
        connect=DEFAULT_CONNECT_TIMEOUT,
        read=DEFAULT_REBUILD_READ_TIMEOUT,
        write=DEFAULT_WRITE_TIMEOUT,
        pool=DEFAULT_POOL_TIMEOUT,
    )


def default_search_timeout() -> httpx.Timeout:
    """Return explicit connect/read/write/pool timeouts for hybrid search requests."""
    return httpx.Timeout(
        connect=DEFAULT_CONNECT_TIMEOUT,
        read=DEFAULT_SEARCH_READ_TIMEOUT,
        write=DEFAULT_WRITE_TIMEOUT,
        pool=DEFAULT_POOL_TIMEOUT,
    )


def iter_sse_events(
    lines: Iterable[str],
    *,
    allowed_events: frozenset[str] = KNOWN_RAG_SSE_EVENTS,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Parse SSE text lines into ``(event_name, json_dict)`` tuples.

    Handles comment lines (``:``), multi-line ``data:`` concatenation, unknown
    event names (ignored safely), and malformed JSON (raises ``ApiClientError``).
    """
    event_name = ""
    data_lines: list[str] = []

    def _flush() -> tuple[str, dict[str, Any]] | None:
        nonlocal event_name, data_lines
        if not data_lines:
            event_name = ""
            return None
        name = event_name or "message"
        raw_data = "\n".join(data_lines)
        event_name = ""
        data_lines = []
        if allowed_events and name not in allowed_events:
            return None
        try:
            payload = json.loads(raw_data)
        except ValueError as exc:
            raise ApiClientError("Backend sent malformed SSE event data.") from exc
        if not isinstance(payload, dict):
            raise ApiClientError("Backend sent an unexpected SSE event payload.")
        return name, payload

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            ev = _flush()
            if ev is not None:
                yield ev
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].lstrip(" ")
        elif line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            data_lines.append(value)
        # Other SSE fields (id:, retry:, etc.) are safely ignored.

    trailing = _flush()
    if trailing is not None:
        yield trailing


def redact_text(text: str | None, secret: str | None = None) -> str:
    """Remove secret tokens and local Windows filesystem paths from text."""
    if not text:
        return ""
    cleaned = str(text)
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _TOKEN_KV_RE.sub(r"\1=[REDACTED]", cleaned)
    cleaned = _UNC_PATH_RE.sub("[PATH]", cleaned)
    cleaned = _WIN_PATH_RE.sub("[PATH]", cleaned)
    return cleaned


def validate_loopback_base_url(base_url: str) -> str:
    """Validate that ``base_url`` targets ``http://127.0.0.1:<port>`` exclusively."""
    raw = (base_url or "").strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme != "http":
        raise ValueError("Backend URL must use http:// scheme.")
    if parsed.hostname != LOCAL_HOST:
        raise ValueError("Backend URL must bind exclusively to 127.0.0.1.")
    if parsed.username or parsed.password:
        raise ValueError("Backend URL must not include embedded credentials.")
    if parsed.port is None or not (1 <= parsed.port <= 65535):
        raise ValueError("Backend URL must include a valid port number.")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("Backend URL must not contain path, query, or fragment.")
    return f"http://{LOCAL_HOST}:{parsed.port}"


class ApiClientError(Exception):
    """Safe, redacted exception raised by ``BackendApiClient``."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        is_auth_error: bool = False,
        is_connection_error: bool = False,
        is_timeout: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.is_auth_error = is_auth_error
        self.is_connection_error = is_connection_error
        self.is_timeout = is_timeout


class BackendApiClient:
    """Minimal thread-safe HTTP client for backend health and status checks."""

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        timeout: httpx.Timeout | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._base_url: str | None = (
            validate_loopback_base_url(base_url) if base_url else None
        )
        self._token: str | None = token or None
        self._timeout: httpx.Timeout = timeout or default_http_timeout()
        self._transport = transport

    def __repr__(self) -> str:
        with self._lock:
            url = self._base_url or "<unconfigured>"
            has_token = self._token is not None
        return f"BackendApiClient(base_url={url!r}, has_token={has_token})"

    @property
    def base_url(self) -> str | None:
        with self._lock:
            return self._base_url

    @property
    def timeout(self) -> httpx.Timeout:
        return self._timeout

    def configure(self, base_url: str, token: str) -> None:
        """Atomically update target loopback URL and per-launch auth token."""
        validated = validate_loopback_base_url(base_url)
        if not token:
            raise ValueError("Authentication token must not be empty.")
        with self._lock:
            self._base_url = validated
            self._token = token

    def clear_credentials(self) -> None:
        """Drop stored URL and in-memory auth token."""
        with self._lock:
            self._base_url = None
            self._token = None

    def _snapshot(self) -> tuple[str, str | None]:
        with self._lock:
            if not self._base_url:
                raise ApiClientError(
                    "Backend connection is not configured.",
                    is_connection_error=True,
                )
            return self._base_url, self._token

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        require_auth: bool = True,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        base_url, token = self._snapshot()
        headers: dict[str, str] = {"Accept": "application/json"}
        if require_auth:
            if not token:
                raise ApiClientError(
                    "Session authentication token is unavailable. Please restart the backend.",
                    status_code=401,
                    is_auth_error=True,
                )
            headers[TOKEN_HEADER_NAME] = token

        try:
            with httpx.Client(
                base_url=base_url,
                timeout=self._timeout,
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = client.request(
                    method,
                    path,
                    headers=headers,
                    params=params or None,
                    json=json_body,
                )
        except httpx.TimeoutException as exc:
            raise ApiClientError(
                "Request to local backend timed out.",
                is_timeout=True,
                is_connection_error=True,
            ) from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise ApiClientError(
                "Could not connect to local backend.",
                is_connection_error=True,
            ) from exc
        except httpx.HTTPError as exc:
            safe_msg = redact_text(type(exc).__name__, secret=token)
            raise ApiClientError(
                f"Backend request failed ({safe_msg}).",
                is_connection_error=True,
            ) from exc

        if response.status_code == 401:
            raise ApiClientError(
                "Session authentication failed. Please restart the backend.",
                status_code=401,
                is_auth_error=True,
            )

        if response.status_code >= 400:
            detail = self._extract_error_detail(response, token)
            raise ApiClientError(
                detail,
                status_code=response.status_code,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ApiClientError(
                "Backend returned an invalid JSON response.",
                status_code=response.status_code,
            ) from exc

        if not isinstance(payload, dict):
            raise ApiClientError(
                "Backend returned an unexpected response format.",
                status_code=response.status_code,
            )
        return payload

    @staticmethod
    def _extract_error_detail(response: httpx.Response, secret: str | None) -> str:
        detail = f"Backend returned HTTP {response.status_code}."
        try:
            body = response.json()
            if isinstance(body, dict) and isinstance(body.get("detail"), str):
                raw_detail = body["detail"].strip()
                if raw_detail:
                    detail = raw_detail
        except ValueError:
            pass
        return redact_text(detail, secret=secret)

    def get_health(self) -> dict[str, Any]:
        """Call unauthenticated ``GET /health``."""
        return self._request_json("GET", "/health", require_auth=False)

    def get_status(self) -> dict[str, Any]:
        """Call authenticated ``GET /api/v1/status``."""
        return self._request_json("GET", "/api/v1/status", require_auth=True)

    def get_quota(self) -> dict[str, Any]:
        """Call authenticated ``GET /api/v1/documents/quota``."""
        payload = self._request_json("GET", "/api/v1/documents/quota", require_auth=True)
        required = ("file_count", "max_files", "total_bytes", "max_bytes", "remaining_bytes")
        if not all(isinstance(payload.get(k), int) and not isinstance(payload.get(k), bool) for k in required):
            raise ApiClientError("Backend returned malformed quota metadata.")
        return payload

    def list_documents(
        self,
        *,
        status: str | None = None,
        file_type: str | None = None,
    ) -> dict[str, Any]:
        """Call authenticated ``GET /api/v1/documents`` with optional filters."""
        params: dict[str, str] = {}
        if status:
            params["status"] = status
        if file_type:
            params["file_type"] = file_type
        payload = self._request_json(
            "GET",
            "/api/v1/documents",
            require_auth=True,
            params=params,
        )
        docs = payload.get("documents")
        if not isinstance(docs, list):
            raise ApiClientError("Backend returned a malformed documents list.")
        return payload

    def get_document(self, doc_id: str) -> dict[str, Any]:
        """Call authenticated ``GET /api/v1/documents/{doc_id}``."""
        cleaned = (doc_id or "").strip()
        if not cleaned:
            raise ValueError("Document ID must not be empty.")
        safe_id = quote(cleaned, safe="")
        return self._request_json(
            "GET",
            f"/api/v1/documents/{safe_id}",
            require_auth=True,
        )

    def get_index_status(self) -> dict[str, Any]:
        """Call authenticated ``GET /api/v1/documents/index-status``.

        HTTP 503 (indexing service unconfigured) is mapped cleanly to
        ``{"available": False, "in_sync": None}`` instead of raising.
        """
        try:
            payload = self._request_json(
                "GET",
                "/api/v1/documents/index-status",
                require_auth=True,
            )
        except ApiClientError as exc:
            if exc.status_code == 503:
                return {"available": False, "in_sync": None}
            raise
        if not isinstance(payload.get("in_sync"), bool):
            raise ApiClientError("Backend returned malformed index status metadata.")
        return {
            "available": True,
            "in_sync": payload["in_sync"],
            "chroma": payload.get("chroma"),
            "bm25": payload.get("bm25"),
        }

    def stream_rag_generate(
        self,
        query: str,
        *,
        cancel_event: threading.Event,
        on_event: Callable[[str, dict[str, Any]], None],
        cancel_handle: StreamCancelHandle | None = None,
        chat_id: str | None = None,
        create_chat: bool = False,
        client_request_id: str | None = None,
    ) -> None:
        """Stream grounded RAG answer events from ``POST /api/v1/rag/generate``.

        Always uses ``stream=True`` with backend defaults (``temperature=0.2``,
        ``max_tokens=1024``). When ``cancel_handle`` is provided, calling
        ``cancel_handle.cancel()`` immediately closes the active response socket
        so blocked reads abort promptly instead of waiting for the next token.
        Guarantees a terminal ``done`` event is forwarded on cancellation or
        unexpected EOF without ``done``.
        """
        cleaned = (query or "").strip()
        if not cleaned:
            raise ApiClientError("Query must not be empty.", status_code=400)

        handle = cancel_handle or StreamCancelHandle(event=cancel_event)
        base_url, token = self._snapshot()
        if not token:
            raise ApiClientError(
                "Session authentication token is unavailable. Please restart the backend.",
                status_code=401,
                is_auth_error=True,
            )

        headers = {
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
            TOKEN_HEADER_NAME: token,
        }
        request_body: dict[str, Any] = {"query": cleaned, "stream": True}
        if chat_id is not None and chat_id.strip():
            request_body["chat_id"] = chat_id.strip()
        elif create_chat:
            request_body["create_chat"] = True
        if client_request_id is not None and client_request_id.strip():
            request_body["client_request_id"] = client_request_id.strip()

        saw_done = False
        try:
            with httpx.Client(
                base_url=base_url,
                timeout=default_stream_timeout(),
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                if not handle.attach_client(client):
                    on_event(
                        "done",
                        {"status": "stopped", "verification_status": "incomplete"},
                    )
                    return
                try:
                    with client.stream(
                        "POST",
                        "/api/v1/rag/generate",
                        json=request_body,
                        headers=headers,
                    ) as response:
                        if not handle.attach(response):
                            on_event(
                                "done",
                                {"status": "stopped", "verification_status": "incomplete"},
                            )
                            return
                        try:
                            if response.status_code == 401:
                                response.read()
                                raise ApiClientError(
                                    "Session authentication failed. Please restart the backend.",
                                    status_code=401,
                                    is_auth_error=True,
                                )
                            if response.status_code >= 400:
                                response.read()
                                detail = self._extract_error_detail(response, token)
                                raise ApiClientError(detail, status_code=response.status_code)

                            for event_name, payload in iter_sse_events(response.iter_lines()):
                                if cancel_event.is_set() or handle.event.is_set():
                                    on_event(
                                        "done",
                                        {"status": "stopped", "verification_status": "incomplete"},
                                    )
                                    return
                                if event_name == "done":
                                    saw_done = True
                                on_event(event_name, payload)
                                if saw_done:
                                    return
                        finally:
                            handle.detach(response)
                finally:
                    handle.detach_client(client)
        except httpx.TimeoutException as exc:
            if cancel_event.is_set() or handle.event.is_set():
                on_event("done", {"status": "stopped", "verification_status": "incomplete"})
                return
            raise ApiClientError(
                "Request to local backend timed out.",
                is_timeout=True,
                is_connection_error=True,
            ) from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            if cancel_event.is_set() or handle.event.is_set():
                on_event("done", {"status": "stopped", "verification_status": "incomplete"})
                return
            raise ApiClientError(
                "Could not connect to local backend.",
                is_connection_error=True,
            ) from exc
        except (httpx.HTTPError, OSError, RuntimeError) as exc:
            if cancel_event.is_set() or handle.event.is_set():
                on_event("done", {"status": "stopped", "verification_status": "incomplete"})
                return
            safe_msg = redact_text(type(exc).__name__, secret=token)
            raise ApiClientError(
                f"Backend stream failed ({safe_msg}).",
                is_connection_error=True,
            ) from exc

        if cancel_event.is_set() or handle.event.is_set():
            on_event("done", {"status": "stopped", "verification_status": "incomplete"})
        elif not saw_done:
            on_event(
                "done",
                {
                    "status": "error",
                    "verification_status": "incomplete",
                    "message": "Stream interrupted before completion.",
                },
            )

    @staticmethod
    def _validate_local_upload_file(file_path: str | Path) -> Path:
        """Validate existence, regular file, extension, non-empty, and <=100 MB limit."""
        target = Path(file_path)
        if not target.exists() or not target.is_file():
            raise ApiClientError("Selected file does not exist or cannot be read.")
        if target.suffix.lower() not in SUPPORTED_UPLOAD_EXTENSIONS:
            raise ApiClientError(
                "Unsupported file type. Only PDF, TXT, and DOCX files are allowed.",
                status_code=400,
            )
        try:
            file_size = target.stat().st_size
        except OSError as exc:
            raise ApiClientError("Selected file could not be inspected.") from exc
        if file_size <= 0:
            raise ApiClientError("Empty files are not allowed.", status_code=400)
        if file_size > MAX_UPLOAD_FILE_BYTES:
            raise ApiClientError(
                "File exceeds the maximum allowed size of 100 MB.",
                status_code=413,
            )
        return target

    def _send_multipart_file(
        self,
        method: str,
        path: str,
        file_path: str | Path,
    ) -> dict[str, Any]:
        """Stream a validated local PDF, TXT, or DOCX file as multipart ``file``."""
        target = self._validate_local_upload_file(file_path)
        base_url, token = self._snapshot()
        if not token:
            raise ApiClientError(
                "Session authentication token is unavailable. Please restart the backend.",
                status_code=401,
                is_auth_error=True,
            )

        headers = {
            "Accept": "application/json",
            TOKEN_HEADER_NAME: token,
        }
        try:
            with target.open("rb") as fh:
                with httpx.Client(
                    base_url=base_url,
                    timeout=default_upload_timeout(),
                    transport=self._transport,
                    follow_redirects=False,
                ) as client:
                    response = client.request(
                        method,
                        path,
                        headers=headers,
                        files={"file": (target.name, fh)},
                    )
        except OSError as exc:
            raise ApiClientError("Selected file could not be read.") from exc
        except httpx.TimeoutException as exc:
            raise ApiClientError(
                "Document upload to local backend timed out.",
                is_timeout=True,
                is_connection_error=True,
            ) from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise ApiClientError(
                "Could not connect to local backend.",
                is_connection_error=True,
            ) from exc
        except httpx.HTTPError as exc:
            safe_msg = redact_text(type(exc).__name__, secret=token)
            raise ApiClientError(
                f"Document upload failed ({safe_msg}).",
                is_connection_error=True,
            ) from exc

        if response.status_code == 401:
            raise ApiClientError(
                "Session authentication failed. Please restart the backend.",
                status_code=401,
                is_auth_error=True,
            )

        if response.status_code >= 400:
            detail = self._extract_error_detail(response, token)
            raise ApiClientError(detail, status_code=response.status_code)

        try:
            payload = response.json()
        except ValueError as exc:
            raise ApiClientError(
                "Backend returned an invalid upload response.",
                status_code=response.status_code,
            ) from exc

        if not isinstance(payload, dict) or not payload.get("id"):
            raise ApiClientError(
                "Backend returned malformed upload metadata.",
                status_code=response.status_code,
            )
        return payload

    def upload_document(self, file_path: str | Path) -> dict[str, Any]:
        """Stream-upload one PDF, TXT, or DOCX file via ``POST /api/v1/documents``."""
        return self._send_multipart_file("POST", "/api/v1/documents", file_path)

    def replace_document(self, doc_id: str, file_path: str | Path) -> dict[str, Any]:
        """Stage a replacement document via ``PUT /api/v1/documents/{doc_id}`` (202)."""
        cleaned = (doc_id or "").strip()
        if not cleaned:
            raise ValueError("Document ID must not be empty.")
        safe_id = quote(cleaned, safe="")
        return self._send_multipart_file("PUT", f"/api/v1/documents/{safe_id}", file_path)

    def request_shutdown(self, timeout: float = 0.5) -> bool:
        """Send authenticated ``POST /api/v1/shutdown`` with a short timeout."""
        base_url, token = self._snapshot()
        if not token:
            return False
        headers = {
            "Accept": "application/json",
            TOKEN_HEADER_NAME: token,
        }
        try:
            with httpx.Client(
                base_url=base_url,
                timeout=httpx.Timeout(connect=0.3, read=timeout, write=0.3, pool=0.3),
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                resp = client.post("/api/v1/shutdown", headers=headers)
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def open_document(self, doc_id: str) -> dict[str, Any]:
        """Open a Source Library document in the OS default app via backend validation."""
        cleaned = (doc_id or "").strip()
        if not cleaned:
            raise ValueError("Document ID must not be empty.")
        safe_id = quote(cleaned, safe="")
        payload = self._request_json(
            "POST",
            f"/api/v1/documents/{safe_id}/open",
            require_auth=True,
        )
        if payload.get("status") != "opened":
            raise ApiClientError("Backend returned malformed open-document response.")
        return payload

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        """Delete a document via ``DELETE /api/v1/documents/{doc_id}``."""
        cleaned = (doc_id or "").strip()
        if not cleaned:
            raise ValueError("Document ID must not be empty.")
        safe_id = quote(cleaned, safe="")
        payload = self._request_json(
            "DELETE",
            f"/api/v1/documents/{safe_id}",
            require_auth=True,
        )
        if payload.get("status") != "deleted" or not isinstance(payload.get("cleanup_pending"), bool):
            raise ApiClientError("Backend returned malformed delete response metadata.")
        return payload

    def rebuild_indexes(self) -> dict[str, Any]:
        """Rebuild vector and keyword indexes via ``POST /api/v1/documents/rebuild-indexes``."""
        base_url, token = self._snapshot()
        if not token:
            raise ApiClientError(
                "Session authentication token is unavailable. Please restart the backend.",
                status_code=401,
                is_auth_error=True,
            )
        headers = {
            "Accept": "application/json",
            TOKEN_HEADER_NAME: token,
        }
        try:
            with httpx.Client(
                base_url=base_url,
                timeout=default_rebuild_timeout(),
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = client.post(
                    "/api/v1/documents/rebuild-indexes",
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            raise ApiClientError(
                "Index rebuild request timed out.",
                is_timeout=True,
                is_connection_error=True,
            ) from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise ApiClientError(
                "Could not connect to local backend.",
                is_connection_error=True,
            ) from exc
        except httpx.HTTPError as exc:
            safe_msg = redact_text(type(exc).__name__, secret=token)
            raise ApiClientError(
                f"Index rebuild request failed ({safe_msg}).",
                is_connection_error=True,
            ) from exc

        if response.status_code == 401:
            raise ApiClientError(
                "Session authentication failed. Please restart the backend.",
                status_code=401,
                is_auth_error=True,
            )
        if response.status_code == 503:
            detail = self._extract_error_detail(response, token)
            return {"available": False, "detail": detail}
        if response.status_code >= 400:
            detail = self._extract_error_detail(response, token)
            raise ApiClientError(detail, status_code=response.status_code)

        try:
            payload = response.json()
        except ValueError as exc:
            raise ApiClientError(
                "Backend returned an invalid rebuild response.",
                status_code=response.status_code,
            ) from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("indexed_docs"), int):
            raise ApiClientError(
                "Backend returned malformed rebuild response metadata.",
                status_code=response.status_code,
            )
        return {
            "available": True,
            "indexed_docs": payload["indexed_docs"],
            "total_chunks": int(payload.get("total_chunks") or 0),
            "missing_chunk_files": list(payload.get("missing_chunk_files") or []),
            "failed_docs": list(payload.get("failed_docs") or []),
        }

    def search_documents(self, query: str) -> dict[str, Any]:
        """Run hybrid retrieval via ``POST /api/v1/retrieval/search``."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise ApiClientError("Search query must not be empty.", status_code=400)

        base_url, token = self._snapshot()
        if not token:
            raise ApiClientError(
                "Session authentication token is unavailable. Please restart the backend.",
                status_code=401,
                is_auth_error=True,
            )

        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            TOKEN_HEADER_NAME: token,
        }
        try:
            with httpx.Client(
                base_url=base_url,
                timeout=default_search_timeout(),
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = client.post(
                    "/api/v1/retrieval/search",
                    json={"query": cleaned},
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            raise ApiClientError(
                "Search request to local backend timed out.",
                is_timeout=True,
                is_connection_error=True,
            ) from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise ApiClientError(
                "Could not connect to local backend.",
                is_connection_error=True,
            ) from exc
        except httpx.HTTPError as exc:
            safe_msg = redact_text(type(exc).__name__, secret=token)
            raise ApiClientError(
                f"Search request failed ({safe_msg}).",
                is_connection_error=True,
            ) from exc

        if response.status_code == 401:
            raise ApiClientError(
                "Session authentication failed. Please restart the backend.",
                status_code=401,
                is_auth_error=True,
            )
        if response.status_code >= 400:
            detail = self._extract_error_detail(response, token)
            raise ApiClientError(detail, status_code=response.status_code)

        try:
            payload = response.json()
        except ValueError as exc:
            raise ApiClientError(
                "Backend returned an invalid search response.",
                status_code=response.status_code,
            ) from exc

        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("results"), list)
            or not isinstance(payload.get("status"), str)
        ):
            raise ApiClientError(
                "Backend returned malformed search response metadata.",
                status_code=response.status_code,
            )
        return payload

    # ---- Step 14D-F Conversation History API methods ----

    def create_chat(self, title: str | None = None) -> dict[str, Any]:
        """Create a conversation via ``POST /api/v1/chats``."""
        body: dict[str, Any] = {}
        if title is not None and title.strip():
            body["title"] = title.strip()
        payload = self._request_json(
            "POST",
            "/api/v1/chats",
            require_auth=True,
            json_body=body if body else None,
        )
        if not isinstance(payload.get("id"), str) or not payload["id"]:
            raise ApiClientError("Backend returned malformed chat creation metadata.")
        return payload

    def list_chats(self, limit: int = 100, offset: int = 0) -> dict[str, Any]:
        """List conversations via ``GET /api/v1/chats``."""
        if not isinstance(limit, int) or isinstance(limit, bool) or not (1 <= limit <= 500):
            raise ValueError("limit must be an integer between 1 and 500.")
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError("offset must be a non-negative integer.")
        payload = self._request_json(
            "GET",
            "/api/v1/chats",
            require_auth=True,
            params={"limit": str(limit), "offset": str(offset)},
        )
        if not isinstance(payload.get("chats"), list) or not isinstance(payload.get("total"), int):
            raise ApiClientError("Backend returned malformed conversation list metadata.")
        return payload

    def get_chat_messages(self, chat_id: str) -> dict[str, Any]:
        """Load conversation metadata & ordered messages via ``GET /api/v1/chats/{id}/messages``."""
        cleaned = (chat_id or "").strip()
        if not cleaned:
            raise ValueError("Chat ID must not be empty.")
        safe_id = quote(cleaned, safe="")
        payload = self._request_json(
            "GET",
            f"/api/v1/chats/{safe_id}/messages",
            require_auth=True,
        )
        if not isinstance(payload.get("chat"), dict) or not isinstance(payload.get("messages"), list):
            raise ApiClientError("Backend returned malformed conversation messages metadata.")
        return payload

    def rename_chat(self, chat_id: str, title: str) -> dict[str, Any]:
        """Rename a conversation via ``PATCH /api/v1/chats/{id}``."""
        cleaned_id = (chat_id or "").strip()
        cleaned_title = (title or "").strip()
        if not cleaned_id:
            raise ValueError("Chat ID must not be empty.")
        if not cleaned_title:
            raise ApiClientError("Chat title must not be empty.", status_code=422)
        safe_id = quote(cleaned_id, safe="")
        payload = self._request_json(
            "PATCH",
            f"/api/v1/chats/{safe_id}",
            require_auth=True,
            json_body={"title": cleaned_title},
        )
        if not isinstance(payload.get("id"), str) or not payload["id"]:
            raise ApiClientError("Backend returned malformed rename response metadata.")
        return payload

    def delete_chat(self, chat_id: str) -> dict[str, Any]:
        """Delete a conversation via ``DELETE /api/v1/chats/{id}``."""
        cleaned = (chat_id or "").strip()
        if not cleaned:
            raise ValueError("Chat ID must not be empty.")
        safe_id = quote(cleaned, safe="")
        payload = self._request_json(
            "DELETE",
            f"/api/v1/chats/{safe_id}",
            require_auth=True,
        )
        if payload.get("status") != "deleted":
            raise ApiClientError("Backend returned malformed chat delete response metadata.")
        return payload
