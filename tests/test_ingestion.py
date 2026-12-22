"""Focused tests for Step 5 secure document ingestion foundation.

Uses isolated temporary directories and temporary SQLite databases exclusively.
"""

from __future__ import annotations

import asyncio
import io
import json
import time
import zipfile
from pathlib import Path

import docx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.auth import TOKEN_HEADER_NAME, generate_launch_token
from backend.db import MAX_ACTIVE_PENDING_FILES, MAX_FILE_SIZE_BYTES, MAX_TOTAL_STORAGE_BYTES, Database
from backend.ingestion import IngestionError, IngestionService, sanitize_display_filename
from backend.main import create_app
from config.paths import AppPaths


def _make_env(tmp_path: Path) -> tuple[AppPaths, Database, IngestionService]:
    paths = AppPaths.from_root(tmp_path)
    db = Database(paths.sqlite_db)
    db.init_schema()
    svc = IngestionService(db=db, paths=paths)
    return paths, db, svc


def _make_pdf_bytes(text: str = "Hello Knowgrid PDF page 1.", password: str | None = None) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    if password:
        data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw=password, user_pw=password)
    else:
        data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(paragraph: str = "Knowgrid DOCX paragraph", table_cell: str = "Cell A") -> bytes:
    d = docx.Document()
    if paragraph:
        d.add_paragraph(paragraph)
    if table_cell:
        tbl = d.add_table(rows=1, cols=1)
        tbl.cell(0, 0).text = table_cell
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_pdf_txt_docx_ingestion_via_api(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    token = generate_launch_token()
    app = create_app(auth_token=token, db_path=paths.sqlite_db, paths=paths)
    headers = {TOKEN_HEADER_NAME: token}

    with TestClient(app) as client:
        # Unauthenticated upload rejected
        r_unauth = client.post("/api/v1/documents", files={"file": ("a.txt", b"hello", "text/plain")})
        assert r_unauth.status_code == 401

        uploads = [
            ("sample.pdf", _make_pdf_bytes("Page one evidence."), "application/pdf"),
            ("notes.txt", "Knowgrid plain text notes.".encode("utf-8"), "text/plain"),
            ("report.docx", _make_docx_bytes("Docx body", "Table value"), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ]
        doc_ids = []
        for fname, content, mime in uploads:
            resp = client.post("/api/v1/documents", headers=headers, files={"file": (fname, content, mime)})
            assert resp.status_code == 202, resp.text
            assert "relative_path" not in resp.json()
            doc_ids.append(resp.json()["id"])

        # Poll via the real API until the sequential worker finishes each document
        for doc_id in doc_ids:
            deadline = time.monotonic() + 10.0
            detail = None
            while time.monotonic() < deadline:
                detail = client.get(f"/api/v1/documents/{doc_id}", headers=headers)
                assert detail.status_code == 200
                if detail.json()["status"] in ("active", "failed"):
                    break
                time.sleep(0.05)
            assert detail is not None
            assert detail.json()["status"] == "active", detail.text

            extracted_file = paths.extracted_text_dir / f"{doc_id}.json"
            assert extracted_file.exists()
            extracted = json.loads(extracted_file.read_text(encoding="utf-8"))
            assert extracted["total_chars"] > 0

        # Confirm PDF page number preserved & DOCX table extracted
        pdf_json = json.loads((paths.extracted_text_dir / f"{doc_ids[0]}.json").read_text(encoding="utf-8"))
        assert pdf_json["pages"][0]["page_number"] == 1
        assert "Page one evidence" in pdf_json["pages"][0]["text"]

        docx_json = json.loads((paths.extracted_text_dir / f"{doc_ids[2]}.json").read_text(encoding="utf-8"))
        assert "Table value" in docx_json["pages"][0]["text"]


def test_file_size_limit_100mb(tmp_path: Path) -> None:
    _, _, svc = _make_env(tmp_path)

    async def _run() -> None:
        sent = 0

        async def _huge_reader(size: int) -> bytes:
            nonlocal sent
            if sent > MAX_FILE_SIZE_BYTES:
                return b""
            chunk = b"a" * min(size, 1024 * 1024)
            sent += len(chunk)
            return chunk

        with pytest.raises(IngestionError) as exc:
            await svc.stage_and_enqueue_stream("big.txt", _huge_reader)
        assert exc.value.status_code == 413

    asyncio.run(_run())


def test_500_document_quota(tmp_path: Path) -> None:
    _, db, svc = _make_env(tmp_path)
    now = "2026-12-20T00:00:00+00:00"
    with db.connect() as conn:
        rows = [
            (f"d{i}", f"f{i}.txt", f"data/source_library/d{i}.txt", "txt", 10, f"hash-{i}", "active", now, now)
            for i in range(MAX_ACTIVE_PENDING_FILES)
        ]
        conn.executemany(
            """
            INSERT INTO documents
            (id, original_filename, relative_path, file_type, file_size_bytes, content_hash, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    with pytest.raises(IngestionError) as exc:
        asyncio.run(svc.stage_and_enqueue_bytes("overflow.txt", b"501st file"))
    assert exc.value.status_code == 409


def test_1gb_total_storage_quota(tmp_path: Path) -> None:
    _, db, svc = _make_env(tmp_path)
    now = "2026-12-20T00:00:00+00:00"
    with db.connect() as conn:
        # Insert 10 active rows of 100 MB each (1000 MB used)
        rows = [
            (f"b{i}", f"big{i}.pdf", f"data/source_library/b{i}.pdf", "pdf", MAX_FILE_SIZE_BYTES, f"bh-{i}", "active", now, now)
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

    # Remaining is 24 MB; uploading 25 MB should fail with 413
    oversized = b"x" * (25 * 1024 * 1024)
    with pytest.raises(IngestionError) as exc:
        asyncio.run(svc.stage_and_enqueue_bytes("over_quota.txt", oversized))
    assert exc.value.status_code == 413


def test_duplicate_sha256_rejected_without_overwrite(tmp_path: Path) -> None:
    _, _, svc = _make_env(tmp_path)
    doc1 = asyncio.run(svc.stage_and_enqueue_bytes("dup1.txt", b"same content"))
    assert doc1["status"] == "pending"

    with pytest.raises(IngestionError) as exc:
        asyncio.run(svc.stage_and_enqueue_bytes("dup2.txt", b"same content"))
    assert exc.value.status_code == 409


def test_path_traversal_sanitized_and_stored_by_doc_id(tmp_path: Path) -> None:
    paths, _, svc = _make_env(tmp_path)
    assert sanitize_display_filename(r"..\..\evil.txt") == "evil.txt"

    doc = asyncio.run(svc.stage_and_enqueue_bytes("../../etc/passwd.txt", b"safe content"))
    stored = paths.root / doc["relative_path"]
    assert stored.parent.resolve() == paths.source_library_dir.resolve()
    assert stored.name == f"{doc['id']}.txt"


def test_empty_file_and_unsupported_type_rejected(tmp_path: Path) -> None:
    _, _, svc = _make_env(tmp_path)
    with pytest.raises(IngestionError):
        asyncio.run(svc.stage_and_enqueue_bytes("empty.txt", b""))
    with pytest.raises(IngestionError):
        asyncio.run(svc.stage_and_enqueue_bytes("script.exe", b"MZ123"))


def test_corrupt_and_password_protected_pdfs(tmp_path: Path) -> None:
    _, _, svc = _make_env(tmp_path)

    # Wrong signature rejected immediately
    with pytest.raises(IngestionError):
        asyncio.run(svc.stage_and_enqueue_bytes("fake.pdf", b"not a pdf"))

    # Corrupt body with %PDF- header fails cleanly during extraction
    async def _run_corrupt_and_encrypted() -> tuple[dict, dict]:
        await svc.start()
        try:
            d_corrupt = await svc.stage_and_enqueue_bytes("corrupt.pdf", b"%PDF-1.4\n%%broken")
            d_enc = await svc.stage_and_enqueue_bytes("secret.pdf", _make_pdf_bytes("hidden", password="pw123"))
            await svc.wait_idle()
            return svc.get_document(d_corrupt["id"]), svc.get_document(d_enc["id"])  # type: ignore[return-value]
        finally:
            await svc.stop()

    corrupt_res, enc_res = asyncio.run(_run_corrupt_and_encrypted())
    assert corrupt_res["status"] == "failed"
    assert enc_res["status"] == "failed"
    assert "Password-protected" in enc_res["error_message"]


def test_invalid_docx_archive_rejected(tmp_path: Path) -> None:
    _, _, svc = _make_env(tmp_path)
    # Zip without word/document.xml
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", "not a docx")
    with pytest.raises(IngestionError):
        asyncio.run(svc.stage_and_enqueue_bytes("fake.docx", buf.getvalue()))


def test_empty_extracted_text_fails_cleanly(tmp_path: Path) -> None:
    paths, _, svc = _make_env(tmp_path)

    async def _run() -> dict:
        await svc.start()
        try:
            d = await svc.stage_and_enqueue_bytes("blank.pdf", _make_pdf_bytes(""))
            await svc.wait_idle()
            return svc.get_document(d["id"])  # type: ignore[return-value]
        finally:
            await svc.stop()

    res = asyncio.run(_run())
    assert res["status"] == "failed"
    assert not (paths.extracted_text_dir / f"{res['id']}.json").exists()


def test_file_truncation_detected_before_processing(tmp_path: Path) -> None:
    paths, _, svc = _make_env(tmp_path)

    async def _run() -> dict:
        d = await svc.stage_and_enqueue_bytes("tampered.txt", b"original payload")
        # Truncate file on disk before worker processes it
        (paths.root / d["relative_path"]).write_bytes(b"short")
        await svc.start()
        try:
            await svc.wait_idle()
            return svc.get_document(d["id"])  # type: ignore[return-value]
        finally:
            await svc.stop()

    res = asyncio.run(_run())
    assert res["status"] == "failed"
    assert "truncated" in res["error_message"].lower() or "changed" in res["error_message"].lower()


def test_concurrent_duplicate_and_quota_enforcement(tmp_path: Path) -> None:
    _, _, svc = _make_env(tmp_path)

    async def _run() -> list[object]:
        results = await asyncio.gather(
            svc.stage_and_enqueue_bytes("c1.txt", b"identical concurrent"),
            svc.stage_and_enqueue_bytes("c2.txt", b"identical concurrent"),
            return_exceptions=True,
        )
        return results

    results = asyncio.run(_run())
    successes = [r for r in results if isinstance(r, dict)]
    errors = [r for r in results if isinstance(r, IngestionError) and r.status_code == 409]
    assert len(successes) == 1
    assert len(errors) == 1


def test_restart_recovery_pending_and_processing_and_skips_active(tmp_path: Path) -> None:
    paths, db, svc1 = _make_env(tmp_path)

    # Seed one valid active doc, one pending doc, and one interrupted 'processing' doc
    d_active = asyncio.run(svc1.stage_and_enqueue_bytes("active.txt", b"already done"))
    d_pending = asyncio.run(svc1.stage_and_enqueue_bytes("pending.txt", b"waiting after crash"))
    d_proc = asyncio.run(svc1.stage_and_enqueue_bytes("stuck.txt", b"interrupted mid flight"))

    # Finish d_active normally using svc1 before simulating crash
    async def _finish_active() -> None:
        svc1._process_one(d_active["id"])

    asyncio.run(_finish_active())
    active_mtime_before = (paths.extracted_text_dir / f"{d_active['id']}.json").stat().st_mtime_ns

    # Simulate crash leaving d_proc stuck in 'processing' and d_pending unqueued in 'pending'
    with db.connect() as conn:
        conn.execute("UPDATE documents SET status = 'processing' WHERE id = ?", (d_proc["id"],))

    # Restart with a fresh IngestionService instance (empty in-memory queue)
    svc2 = IngestionService(db=db, paths=paths)

    async def _restart_and_wait() -> None:
        await svc2.start()
        try:
            await svc2.wait_idle()
        finally:
            await svc2.stop()

    asyncio.run(_restart_and_wait())

    assert svc2.get_document(d_active["id"])["status"] == "active"  # type: ignore[index]
    assert svc2.get_document(d_pending["id"])["status"] == "active"  # type: ignore[index]
    assert svc2.get_document(d_proc["id"])["status"] == "active"  # type: ignore[index]
    # Active doc was NOT reprocessed
    active_mtime_after = (paths.extracted_text_dir / f"{d_active['id']}.json").stat().st_mtime_ns
    assert active_mtime_after == active_mtime_before


def test_no_concurrent_duplicate_processing(tmp_path: Path) -> None:
    paths, db, svc = _make_env(tmp_path)
    doc = asyncio.run(svc.stage_and_enqueue_bytes("once.txt", b"process exactly once"))

    # Attempting to enqueue the same ID twice is ignored
    assert svc._enqueue_if_absent(doc["id"]) is False
    # Calling _process_one twice sequentially leaves doc active and ignores second call
    svc._process_one(doc["id"])
    assert svc.get_document(doc["id"])["status"] == "active"  # type: ignore[index]
    extracted_before = (paths.extracted_text_dir / f"{doc['id']}.json").read_text(encoding="utf-8")
    svc._process_one(doc["id"])
    assert (paths.extracted_text_dir / f"{doc['id']}.json").read_text(encoding="utf-8") == extracted_before


def test_failed_extraction_cleans_original_and_incomplete_and_releases_quota(tmp_path: Path) -> None:
    paths, db, svc = _make_env(tmp_path)

    async def _run() -> tuple[dict, dict, dict]:
        await svc.start()
        try:
            good = await svc.stage_and_enqueue_bytes("good.txt", b"valid document content")
            bad = await svc.stage_and_enqueue_bytes("blank.pdf", _make_pdf_bytes(""))
            # Plant an incomplete extracted temp file for the bad doc
            (paths.tmp_dir / f"{bad['id']}.extracted.tmp").write_text("partial", encoding="utf-8")
            await svc.wait_idle()
            return (
                svc.get_document(good["id"]),  # type: ignore[return-value]
                svc.get_document(bad["id"]),  # type: ignore[return-value]
                svc.get_quota_status(),
            )
        finally:
            await svc.stop()

    good_doc, bad_doc, quota = asyncio.run(_run())
    assert good_doc["status"] == "active"
    assert bad_doc["status"] == "failed"
    assert bad_doc["error_message"]  # diagnostic metadata preserved

    # Failed original file & incomplete temp/extracted files are gone
    assert not (paths.root / bad_doc["relative_path"]).exists()
    assert not (paths.tmp_dir / f"{bad_doc['id']}.extracted.tmp").exists()
    assert not (paths.extracted_text_dir / f"{bad_doc['id']}.json").exists()

    # Valid existing doc remains completely untouched
    assert (paths.root / good_doc["relative_path"]).exists()
    assert (paths.extracted_text_dir / f"{good_doc['id']}.json").exists()

    # Failed doc no longer counts toward quota
    assert quota["file_count"] == 1
    assert quota["total_bytes"] == good_doc["file_size_bytes"]


def test_recovery_safe_when_startup_repeated_or_interrupted(tmp_path: Path) -> None:
    paths, db, svc = _make_env(tmp_path)
    doc = asyncio.run(svc.stage_and_enqueue_bytes("retry.txt", b"recover safely"))

    # Simulate two consecutive restarts (first stopped immediately before processing completes)
    svc2 = IngestionService(db=db, paths=paths)

    async def _run() -> dict:
        await svc2.start()
        # Repeated start() while running must be a safe no-op
        await svc2.start()
        await svc2.stop()

        svc3 = IngestionService(db=db, paths=paths)
        await svc3.start()
        await svc3.wait_idle()
        await svc3.stop()
        return svc3.get_document(doc["id"])  # type: ignore[return-value]

    result = asyncio.run(_run())
    assert result["status"] == "active"


def test_quota_endpoint_routing(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    token = generate_launch_token()
    app = create_app(auth_token=token, db_path=paths.sqlite_db, paths=paths)
    with TestClient(app) as client:
        resp = client.get("/api/v1/documents/quota", headers={TOKEN_HEADER_NAME: token})
        assert resp.status_code == 200
        body = resp.json()
        assert body["max_files"] == MAX_ACTIVE_PENDING_FILES
        assert body["max_bytes"] == MAX_TOTAL_STORAGE_BYTES
        assert body["max_file_bytes"] == MAX_FILE_SIZE_BYTES

