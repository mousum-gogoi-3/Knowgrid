"""End-to-end tests for Step 8B document lifecycle & indexing integration."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.auth import TOKEN_HEADER_NAME, generate_launch_token
from backend.bm25_index import BM25Index
from backend.db import MAX_FILE_SIZE_BYTES, SCHEMA_VERSION, Database
from backend.indexing import IndexingError, IndexingService
from backend.ingestion import IngestionService
from backend.llama_client import DEFAULT_EMBEDDING_DIM
from backend.main import create_app
from backend.vector_store import VectorStore
from config.paths import AppPaths


def _fake_embed(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for i, txt in enumerate(texts):
        v = [0.0] * DEFAULT_EMBEDDING_DIM
        v[(i + len(txt)) % DEFAULT_EMBEDDING_DIM] = 1.0
        out.append(v)
    return out


def _make_full_env(tmp_path: Path, embed_fn=_fake_embed):
    paths = AppPaths.from_root(tmp_path)
    db = Database(paths.sqlite_db)
    db.init_schema()
    vs = VectorStore(paths.chroma_dir)
    bm25 = BM25Index(paths.bm25_dir / "bm25_index.json", paths.tmp_dir)
    idx = IndexingService(db=db, chunks_dir=paths.chunks_dir, vector_store=vs, bm25_index=bm25)
    ing = IngestionService(db=db, paths=paths, indexing_service=idx, embed_fn=embed_fn)
    return paths, db, vs, bm25, idx, ing


def _wait_doc_done(client: TestClient, headers: dict, doc_id: str, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = client.get(f"/api/v1/documents/{doc_id}", headers=headers)
        assert r.status_code == 200
        body = r.json()
        if body["status"] in ("active", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for document {doc_id}")


def test_sqlite_v1_to_v2_migration_preserves_existing_rows(tmp_path: Path) -> None:
    db_file = tmp_path / "v1.db"
    conn = sqlite3.connect(str(db_file))
    conn.executescript(
        """
        CREATE TABLE schema_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL);
        INSERT INTO schema_metadata VALUES ('schema_version', '1', '2026-12-20T00:00:00+00:00');
        CREATE TABLE documents (
            id TEXT PRIMARY KEY,
            original_filename TEXT NOT NULL,
            relative_path TEXT NOT NULL,
            file_type TEXT NOT NULL,
            file_size_bytes INTEGER NOT NULL,
            content_hash TEXT,
            status TEXT NOT NULL,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            extraction_method TEXT,
            error_message TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            deleted_at TEXT
        );
        INSERT INTO documents VALUES ('old1', 'a.txt', 'data/source_library/old1.txt', 'txt', 5, 'h1', 'active', 1, 'txt_utf8', NULL, '2026-12-20T00:00:00+00:00', '2026-12-20T00:00:00+00:00', NULL);
        """
    )
    conn.commit()
    conn.close()

    db = Database(db_file)
    db.init_schema()
    assert db.get_metadata()["schema_version"] == str(SCHEMA_VERSION) == "3"
    rows = db.execute_query("SELECT id, replaces_doc_id FROM documents")
    assert rows == [{"id": "old1", "replaces_doc_id": None}]


def test_full_pipeline_replace_duplicate_and_delete_via_api(tmp_path: Path) -> None:
    paths, db, vs, bm25, idx, _ = _make_full_env(tmp_path)
    token = generate_launch_token()
    app = create_app(auth_token=token, db_path=paths.sqlite_db, paths=paths, indexing_service=idx, embed_fn=_fake_embed)
    headers = {TOKEN_HEADER_NAME: token}

    with TestClient(app) as client:
        # 1. Upload doc A
        r_a = client.post("/api/v1/documents", headers=headers, files={"file": ("a.txt", b"Version one alpha text.", "text/plain")})
        assert r_a.status_code == 202
        id_a = r_a.json()["id"]
        doc_a = _wait_doc_done(client, headers, id_a)
        assert doc_a["status"] == "active"
        assert doc_a["chunk_count"] >= 1
        assert (paths.chunks_dir / f"{id_a}.json").exists()

        st = client.get("/api/v1/documents/index-status", headers=headers)
        assert st.status_code == 200
        assert st.json()["in_sync"] is True
        assert st.json()["chroma"]["chunk_count"] == doc_a["chunk_count"]

        # 2. Same-SHA-256 replacement rejected with 409 Conflict
        r_dup = client.put(f"/api/v1/documents/{id_a}", headers=headers, files={"file": ("a_dup.txt", b"Version one alpha text.", "text/plain")})
        assert r_dup.status_code == 409

        # 3. Successful replacement with doc B
        r_b = client.put(f"/api/v1/documents/{id_a}", headers=headers, files={"file": ("b.txt", b"Version two replacement text.", "text/plain")})
        assert r_b.status_code == 202
        id_b = r_b.json()["id"]
        assert r_b.json()["replaces_doc_id"] == id_a
        doc_b = _wait_doc_done(client, headers, id_b)
        assert doc_b["status"] == "active"
        assert doc_b["replaces_doc_id"] is None

        # A is now deleted tombstone; zero stale chunks remain in ChromaDB or BM25
        assert client.get(f"/api/v1/documents/{id_a}", headers=headers).status_code == 404
        assert db.execute_query("SELECT status FROM documents WHERE id = ?", (id_a,))[0]["status"] == "deleted"
        assert vs.get_document_chunk_ids(id_a) == set()
        assert not any(e["document_id"] == id_a for e in bm25.entries)
        assert not (paths.source_library_dir / f"{id_a}.txt").exists()
        assert not (paths.chunks_dir / f"{id_a}.json").exists()
        assert idx.get_status()["in_sync"] is True

        # 4. Delete B
        r_del = client.delete(f"/api/v1/documents/{id_b}", headers=headers)
        assert r_del.status_code == 200
        assert r_del.json() == {"id": id_b, "status": "deleted", "cleanup_pending": False, "index_in_sync": True}
        assert vs.count() == 0
        assert bm25.get_stats()["chunk_count"] == 0
        assert client.get("/api/v1/documents/quota", headers=headers).json()["file_count"] == 0

        # 5. Manual rebuild route works and isn't captured by /{doc_id}
        r_reb = client.post("/api/v1/documents/rebuild-indexes", headers=headers)
        assert r_reb.status_code == 200
        assert r_reb.json()["indexed_docs"] == 0


def test_failed_replacement_preserves_old_active_version_and_releases_quota(tmp_path: Path) -> None:
    paths, db, vs, bm25, idx, ing = _make_full_env(tmp_path)

    async def _run():
        await ing.start()
        try:
            a = await ing.stage_and_enqueue_bytes("a.txt", b"Stable working version A.")
            await ing.wait_idle()
            assert ing.get_document(a["id"])["status"] == "active"

            # Force embedding failure for replacement B only
            def _fail_on_b(texts: list[str]):
                raise RuntimeError("embedding server down")

            ing.embed_fn = _fail_on_b
            b = await ing.replace_document_bytes(a["id"], "b.txt", b"New replacement version B.")
            await ing.wait_idle()
            return a["id"], b["id"], ing.get_quota_status()
        finally:
            await ing.stop()

    id_a, id_b, quota = asyncio.run(_run())
    assert db.execute_query("SELECT status FROM documents WHERE id = ?", (id_a,))[0]["status"] == "active"
    assert db.execute_query("SELECT status FROM documents WHERE id = ?", (id_b,))[0]["status"] == "failed"
    assert len(vs.get_document_chunk_ids(id_a)) >= 1
    assert vs.get_document_chunk_ids(id_b) == set()
    assert not (paths.source_library_dir / f"{id_b}.txt").exists()
    assert not (paths.chunks_dir / f"{id_b}.json").exists()
    assert quota["file_count"] == 1  # B's quota released automatically


def test_delete_cleanup_failure_reports_pending_and_reconciles_on_startup(tmp_path: Path) -> None:
    paths, db, vs, bm25, idx, ing = _make_full_env(tmp_path)

    async def _seed():
        await ing.start()
        a = await ing.stage_and_enqueue_bytes("a.txt", b"Doc to delete with failing cleanup.")
        await ing.wait_idle()
        await ing.stop()
        return a["id"]

    id_a = asyncio.run(_seed())
    with patch.object(idx, "remove_document_from_indexes", side_effect=IndexingError("boom", partial_sync=True)):
        res = ing.delete_document(id_a)
    assert res["status"] == "deleted"
    assert res["cleanup_pending"] is True
    # Stale index entries still present until startup reconciliation
    assert len(vs.get_document_chunk_ids(id_a)) >= 1

    # Restart reconciliation clears deleted doc's leftover index entries
    ing2 = IngestionService(db=db, paths=paths, indexing_service=idx, embed_fn=_fake_embed)
    ing2.reconcile_on_startup()
    assert vs.get_document_chunk_ids(id_a) == set()
    assert bm25.get_stats()["chunk_count"] == 0
    assert idx.get_status()["in_sync"] is True


def test_crash_recovery_when_replacement_b_staged_before_swap(tmp_path: Path) -> None:
    """Exact Step 8A.2 scenario: A active, B staged in ChromaDB & BM25, crash before swap."""
    paths, db, vs, bm25, idx, ing1 = _make_full_env(tmp_path)

    async def _setup_crash():
        await ing1.start()
        a = await ing1.stage_and_enqueue_bytes("a.txt", b"Active doc A stays safe.")
        await ing1.wait_idle()
        b = await ing1.replace_document_bytes(a["id"], "b.txt", b"Staged replacement doc B.")
        await ing1.stop()
        return a["id"], b["id"]

    id_a, id_b = asyncio.run(_setup_crash())

    # Manually simulate crash right after B was staged into ChromaDB & BM25, BEFORE SQLite swap
    with db.connect() as conn:
        conn.execute("UPDATE documents SET status = 'processing' WHERE id = ?", (id_b,))
    from backend.chunking import chunk_extracted_file
    from backend.ingestion import extract_document

    b_file = paths.source_library_dir / f"{id_b}.txt"
    b_ext = paths.extracted_text_dir / f"{id_b}.json"
    b_ext.write_text(
        json.dumps({"doc_id": id_b, "original_filename": "b.txt", **extract_document(b_file, "txt")}),
        encoding="utf-8",
    )
    chunk_extracted_file(b_ext, paths.chunks_dir, paths.tmp_dir)
    idx.stage_document_chunks(id_b, _fake_embed)

    assert len(vs.get_document_chunk_ids(id_a)) >= 1
    assert len(vs.get_document_chunk_ids(id_b)) >= 1

    # Simulate restart #1: verify Step 8A.2 recovery order preserves A and purges staged B before re-enqueue
    ing2 = IngestionService(db=db, paths=paths, indexing_service=idx, embed_fn=_fake_embed)
    pending_ids = ing2.reconcile_on_startup()
    assert id_b in pending_ids
    assert db.execute_query("SELECT status FROM documents WHERE id = ?", (id_a,))[0]["status"] == "active"
    assert db.execute_query("SELECT status FROM documents WHERE id = ?", (id_b,))[0]["status"] == "pending"
    assert len(vs.get_document_chunk_ids(id_a)) >= 1  # A preserved!
    assert vs.get_document_chunk_ids(id_b) == set()    # B purged while pending!
    assert not any(e["document_id"] == id_b for e in bm25.entries)
    assert b_file.exists()  # B's original file preserved for re-run!

    # Simulate restart #2 completing the queued B replacement cleanly
    async def _finish():
        await ing2.start()
        await ing2.wait_idle()
        await ing2.stop()

    asyncio.run(_finish())
    assert db.execute_query("SELECT status FROM documents WHERE id = ?", (id_a,))[0]["status"] == "deleted"
    assert db.execute_query("SELECT status FROM documents WHERE id = ?", (id_b,))[0]["status"] == "active"
    assert vs.get_document_chunk_ids(id_a) == set()
    assert len(vs.get_document_chunk_ids(id_b)) >= 1
    assert idx.get_status()["in_sync"] is True


def test_replacement_reserves_full_new_file_size_against_1gb_quota(tmp_path: Path) -> None:
    paths, db, vs, bm25, idx, ing = _make_full_env(tmp_path)
    now = "2026-12-20T00:00:00+00:00"
    with db.connect() as conn:
        rows = [
            (f"big{i}", f"b{i}.pdf", f"data/source_library/big{i}.pdf", "pdf", MAX_FILE_SIZE_BYTES, f"h{i}", "active", now, now)
            for i in range(10)
        ]
        conn.executemany(
            """
            INSERT INTO documents
            (id, original_filename, relative_path, file_type, file_size_bytes, content_hash, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    # 1000 MB already active -> replacing big0 with 25 MB must fail with 413
    from backend.ingestion import IngestionError
    with pytest.raises(IngestionError) as exc:
        asyncio.run(ing.replace_document_bytes("big0", "new.txt", b"z" * (25 * 1024 * 1024)))
    assert exc.value.status_code == 413


def test_l2_concurrent_replacement_rejected_and_released_after_failure(tmp_path: Path) -> None:
    from backend.ingestion import IngestionError

    paths, db, vs, bm25, idx, ing = _make_full_env(tmp_path)

    async def _run():
        # Seed active doc A and stop worker so replacements remain 'pending' during race
        await ing.start()
        a = await ing.stage_and_enqueue_bytes("a.txt", b"Original active A.")
        await ing.wait_idle()
        await ing.stop()

        # Fire two concurrent replacements targeting A with DIFFERENT files
        results = await asyncio.gather(
            ing.replace_document_bytes(a["id"], "b1.txt", b"First replacement B1."),
            ing.replace_document_bytes(a["id"], "b2.txt", b"Second replacement B2."),
            return_exceptions=True,
        )
        successes = [r for r in results if isinstance(r, dict)]
        conflicts = [r for r in results if isinstance(r, IngestionError) and r.status_code == 409]
        assert len(successes) == 1
        assert len(conflicts) == 1

        winner_id = successes[0]["id"]
        # Force winner to fail -> guard must release so a new replacement succeeds
        ing.embed_fn = lambda texts: (_ for _ in ()).throw(RuntimeError("embed fail"))
        await ing.start()
        await ing.wait_idle()
        await ing.stop()
        assert db.execute_query("SELECT status FROM documents WHERE id = ?", (winner_id,))[0]["status"] == "failed"
        assert db.execute_query("SELECT status FROM documents WHERE id = ?", (a["id"],))[0]["status"] == "active"

        # Now a retry replacement with working embed_fn must succeed
        ing.embed_fn = _fake_embed
        await ing.start()
        b3 = await ing.replace_document_bytes(a["id"], "b3.txt", b"Retry replacement B3.")
        await ing.wait_idle()
        await ing.stop()
        return a["id"], b3["id"]

    id_a, id_b3 = asyncio.run(_run())
    assert db.execute_query("SELECT status FROM documents WHERE id = ?", (id_a,))[0]["status"] == "deleted"
    assert db.execute_query("SELECT status FROM documents WHERE id = ?", (id_b3,))[0]["status"] == "active"
    assert idx.get_status()["in_sync"] is True
