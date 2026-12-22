"""Isolated API tests for Step 14D-C Conversation CRUD routes (tmp_path DBs only)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.auth import TOKEN_HEADER_NAME, generate_launch_token
from backend.chats import MAX_CHAT_TITLE_LENGTH, ChatService, ChatServiceError
from backend.main import create_app
from config.paths import AppPaths


def _make_client(tmp_path: Path) -> tuple[TestClient, str, Path]:
    token = generate_launch_token()
    paths = AppPaths.from_root(tmp_path)
    app = create_app(auth_token=token, db_path=paths.sqlite_db, paths=paths)
    return TestClient(app), token, paths.sqlite_db


def test_all_chat_routes_require_valid_auth(tmp_path: Path) -> None:
    client, token, _ = _make_client(tmp_path)
    bad_headers = {TOKEN_HEADER_NAME: "wrong-token"}
    with client:
        for method, path, body in (
            ("POST", "/api/v1/chats", {"title": "T"}),
            ("GET", "/api/v1/chats", None),
            ("GET", "/api/v1/chats/nonexistent/messages", None),
            ("PATCH", "/api/v1/chats/nonexistent", {"title": "New"}),
            ("DELETE", "/api/v1/chats/nonexistent", None),
        ):
            r_missing = client.request(method, path, json=body)
            assert r_missing.status_code == 401
            assert token not in r_missing.text

            r_bad = client.request(method, path, headers=bad_headers, json=body)
            assert r_bad.status_code == 401
            assert token not in r_bad.text


def test_create_list_empty_retrieve_rename_and_delete_chats(tmp_path: Path) -> None:
    client, token, _ = _make_client(tmp_path)
    headers = {TOKEN_HEADER_NAME: token}
    with client:
        # Empty list initially.
        r_empty = client.get("/api/v1/chats", headers=headers)
        assert r_empty.status_code == 200
        assert r_empty.json() == {"chats": [], "total": 0}

        # Create with explicit title and default title.
        r1 = client.post("/api/v1/chats", headers=headers, json={"title": "  First   Chat "})
        assert r1.status_code == 201
        c1 = r1.json()
        assert c1["title"] == "First Chat"
        assert c1["message_count"] == 0

        r2 = client.post("/api/v1/chats", headers=headers)
        assert r2.status_code == 201
        c2 = r2.json()
        assert c2["title"] == "New Chat"

        # Ordered by recent activity (c2 newer than c1).
        r_list = client.get("/api/v1/chats", headers=headers)
        assert r_list.status_code == 200
        assert r_list.json()["total"] == 2
        assert [c["id"] for c in r_list.json()["chats"]] == [c2["id"], c1["id"]]

        # Empty conversation retrieval.
        r_msgs = client.get(f"/api/v1/chats/{c1['id']}/messages", headers=headers)
        assert r_msgs.status_code == 200
        assert r_msgs.json()["chat"]["id"] == c1["id"]
        assert r_msgs.json()["messages"] == []

        # Rename conversation.
        r_ren = client.patch(
            f"/api/v1/chats/{c1['id']}",
            headers=headers,
            json={"title": "Renamed Chat"},
        )
        assert r_ren.status_code == 200
        assert r_ren.json()["title"] == "Renamed Chat"

        # Delete conversation -> cannot retrieve afterwards.
        r_del = client.delete(f"/api/v1/chats/{c1['id']}", headers=headers)
        assert r_del.status_code == 200
        assert r_del.json() == {"id": c1["id"], "status": "deleted"}

        assert client.get(f"/api/v1/chats/{c1['id']}/messages", headers=headers).status_code == 404
        assert client.delete(f"/api/v1/chats/{c1['id']}", headers=headers).status_code == 404
        assert client.patch(
            f"/api/v1/chats/{c1['id']}",
            headers=headers,
            json={"title": "Ghost"},
        ).status_code == 404


def test_messages_ordering_citations_warnings_and_duplicate_conflict(tmp_path: Path) -> None:
    client, token, _ = _make_client(tmp_path)
    headers = {TOKEN_HEADER_NAME: token}
    same_ts = "2026-12-22T12:00:00+00:00"
    with client:
        c = client.post("/api/v1/chats", headers=headers, json={"title": "History"}).json()
        svc: ChatService = client.app.state.chat_service  # type: ignore[attr-defined]
        u = svc.add_message(
            c["id"],
            "user",
            "Question?",
            client_request_id="req-xyz",
            created_at=same_ts,
        )
        a = svc.add_message(
            c["id"],
            "assistant",
            "Answer [1].",
            answer_source="document",
            verification_status="supported",
            citations=[
                {
                    "index": 1,
                    "document_id": "d1",
                    "chunk_id": "ck1",
                    "filename": "doc.pdf",
                    "page_number": 2,
                    "section_title": "Intro",
                    "snippet": "Snippet.",
                }
            ],
            warnings={"retrieval": "Degraded", "verification": ["Note 1"]},
            created_at=same_ts,
        )

        # Duplicate non-null user request ID rejected at ChatService layer with 409.
        try:
            svc.add_message(c["id"], "user", "Dup?", client_request_id="req-xyz")
            raise AssertionError("Expected 409 conflict for duplicate client_request_id")
        except ChatServiceError as exc:
            assert exc.status_code == 409

        r_msgs = client.get(f"/api/v1/chats/{c['id']}/messages", headers=headers)
        assert r_msgs.status_code == 200
        msgs = r_msgs.json()["messages"]
        assert [m["id"] for m in msgs] == [u["id"], a["id"]]
        assert msgs[1]["verification_status"] == "supported"
        assert msgs[1]["citations"][0]["filename"] == "doc.pdf"
        assert msgs[1]["warnings"] == {"retrieval": "Degraded", "verification": ["Note 1"]}

        # Deleting chat removes messages too.
        assert client.delete(f"/api/v1/chats/{c['id']}", headers=headers).status_code == 200
        assert client.get(f"/api/v1/chats/{c['id']}/messages", headers=headers).status_code == 404


def test_validation_malformed_json_and_existing_endpoints_regression(tmp_path: Path) -> None:
    client, token, _ = _make_client(tmp_path)
    headers = {TOKEN_HEADER_NAME: token}
    with client:
        # Malformed JSON body -> 422.
        r_bad_json = client.post(
            "/api/v1/chats",
            headers={**headers, "Content-Type": "application/json"},
            content=b"{not-valid-json",
        )
        assert r_bad_json.status_code == 422

        # Invalid pagination -> 422.
        assert client.get("/api/v1/chats?limit=0", headers=headers).status_code == 422
        assert client.get("/api/v1/chats?limit=501", headers=headers).status_code == 422
        assert client.get("/api/v1/chats?offset=-1", headers=headers).status_code == 422

        # Invalid rename inputs -> 422.
        c = client.post("/api/v1/chats", headers=headers, json={"title": "Valid"}).json()
        assert client.patch(f"/api/v1/chats/{c['id']}", headers=headers, json={"title": ""}).status_code == 422
        assert client.patch(f"/api/v1/chats/{c['id']}", headers=headers, json={"title": "   "}).status_code == 422
        assert (
            client.patch(
                f"/api/v1/chats/{c['id']}",
                headers=headers,
                json={"title": "x" * (MAX_CHAT_TITLE_LENGTH + 1)},
            ).status_code
            == 422
        )

        # Existing endpoints continue working normally.
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/status", headers=headers).status_code == 200
        assert client.get("/api/v1/documents", headers=headers).status_code == 200
        assert client.get("/api/v1/documents/quota", headers=headers).status_code == 200
