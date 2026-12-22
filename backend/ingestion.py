"""Secure document upload, validation, storage, extraction, and sequential queue.

Step 5 foundation only:
- Supports PDF (pymupdf), TXT (safe encoding decode), DOCX (python-docx).
- No embeddings, chunking, ChromaDB, BM25, RAG, OCR, or model loading.
- Uses a single in-process asyncio.Queue worker (audit decision I-5).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import sqlite3
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import docx
import pymupdf

from backend.chunking import ChunkingConfig, ChunkingError, chunk_extracted_file
from backend.db import (
    MAX_ACTIVE_PENDING_FILES,
    MAX_FILE_SIZE_BYTES,
    MAX_TOTAL_STORAGE_BYTES,
    Database,
)
from backend.indexing import EmbedFn, IndexingError, IndexingService
from config.paths import AppPaths

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    ".txt": "txt",
    ".docx": "docx",
}
STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MB
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


class IngestionError(Exception):
    """Safe, user-facing ingestion error with HTTP status code."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_display_filename(raw_name: str | None) -> str:
    """Keep a clean display filename for metadata only (never for disk paths)."""
    if not raw_name:
        return "unnamed"
    normalized = raw_name.replace("\\", "/")
    base = normalized.split("/")[-1]
    cleaned = _CONTROL_CHARS.sub("", base).strip()
    return cleaned[:255] if cleaned else "unnamed"


def detect_file_type(display_filename: str) -> str:
    """Validate file extension and return canonical file type ('pdf'|'txt'|'docx')."""
    ext = Path(display_filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestionError(
            "Unsupported file type. Only PDF, TXT, and DOCX files are allowed.",
            status_code=400,
        )
    return SUPPORTED_EXTENSIONS[ext]


def validate_file_signature(file_path: Path, file_type: str) -> None:
    """Validate actual file content signature/structure rather than trusting MIME or extension."""
    if not file_path.exists():
        raise IngestionError("Uploaded file is missing.", status_code=400)

    size = file_path.stat().st_size
    if size <= 0:
        raise IngestionError("Empty files are not allowed.", status_code=400)

    if file_type == "pdf":
        with file_path.open("rb") as fh:
            header = fh.read(5)
        if header != b"%PDF-":
            raise IngestionError("Invalid PDF file signature.", status_code=400)
        return

    if file_type == "docx":
        if not zipfile.is_zipfile(file_path):
            raise IngestionError("Invalid DOCX archive.", status_code=400)
        try:
            with zipfile.ZipFile(file_path, "r") as zf:
                names = set(zf.namelist())
                if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                    raise IngestionError("Invalid DOCX document structure.", status_code=400)
        except zipfile.BadZipFile as exc:
            raise IngestionError("Corrupt DOCX archive.", status_code=400) from exc
        return

    if file_type == "txt":
        with file_path.open("rb") as fh:
            sample = fh.read(4096)
        # Allow UTF-16 BOM files which naturally contain null bytes.
        has_utf16_bom = sample.startswith((b"\xff\xfe", b"\xfe\xff"))
        if not has_utf16_bom and b"\x00" in sample:
            raise IngestionError("TXT file appears to contain binary data.", status_code=400)
        return

    raise IngestionError("Unsupported file type.", status_code=400)


def _decode_txt_bytes(raw: bytes) -> tuple[str, str]:
    """Safely decode TXT bytes using common encodings."""
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16"), "txt_utf16"
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig"), "txt_utf8_sig"
    for encoding, label in (("utf-8", "txt_utf8"), ("cp1252", "txt_cp1252")):
        try:
            return raw.decode(encoding), label
        except UnicodeDecodeError:
            continue
    raise IngestionError("Unable to decode TXT file with supported encodings.", status_code=422)


def extract_document(file_path: Path, file_type: str) -> dict[str, Any]:
    """Extract normalized page-structured text from PDF, TXT, or DOCX."""
    pages: list[dict[str, Any]] = []
    method = ""

    if file_type == "pdf":
        method = "pymupdf"
        try:
            pdf = pymupdf.open(str(file_path))
        except Exception as exc:
            raise IngestionError("Corrupt or unreadable PDF document.", status_code=422) from exc
        try:
            if getattr(pdf, "needs_pass", False):
                raise IngestionError(
                    "Password-protected PDFs are not supported and will not be bypassed.",
                    status_code=422,
                )
            for idx, page in enumerate(pdf, start=1):
                text = (page.get_text("text") or "").strip()
                pages.append({"page_number": idx, "text": text})
        finally:
            pdf.close()

    elif file_type == "txt":
        raw = file_path.read_bytes()
        text, method = _decode_txt_bytes(raw)
        pages.append({"page_number": 1, "text": text.strip()})

    elif file_type == "docx":
        method = "python-docx"
        try:
            document = docx.Document(str(file_path))
        except Exception as exc:
            raise IngestionError("Corrupt or invalid DOCX document.", status_code=422) from exc
        parts: list[str] = []
        for para in document.paragraphs:
            text = para.text.strip()
            if text:
                parts.append(text)
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        pages.append({"page_number": 1, "text": "\n".join(parts).strip()})

    else:
        raise IngestionError("Unsupported file type.", status_code=400)

    total_chars = sum(len(p["text"]) for p in pages)
    if total_chars == 0:
        raise IngestionError(
            "No extractable text found in document (empty or possibly scanned PDF; OCR is deferred).",
            status_code=422,
        )

    return {
        "file_type": file_type,
        "extraction_method": method,
        "page_count": len(pages),
        "total_chars": total_chars,
        "pages": pages,
    }


def _compute_file_hash_and_size(file_path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(STREAM_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


@dataclass
class _QueuedDoc:
    doc_id: str


class IngestionService:
    """Coordinates safe upload staging, quota enforcement, and sequential extraction."""

    def __init__(
        self,
        db: Database,
        paths: AppPaths,
        logger: logging.Logger | None = None,
        indexing_service: IndexingService | None = None,
        embed_fn: EmbedFn | None = None,
        chunking_config: ChunkingConfig | None = None,
    ) -> None:
        self.db = db
        self.paths = paths
        self.logger = logger or logging.getLogger("knowgrid_backend")
        self.indexing_service = indexing_service
        self.embed_fn = embed_fn
        self.chunking_config = chunking_config or ChunkingConfig(strategy="recursive")
        self._queue: asyncio.Queue[_QueuedDoc] = asyncio.Queue()
        self._queued_ids: set[str] = set()
        self._worker_task: asyncio.Task[None] | None = None
        self._reserve_lock = asyncio.Lock()

        # Ensure required directories exist.
        self.paths.source_library_dir.mkdir(parents=True, exist_ok=True)
        self.paths.extracted_text_dir.mkdir(parents=True, exist_ok=True)
        self.paths.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.paths.tmp_dir.mkdir(parents=True, exist_ok=True)

    def _enqueue_if_absent(self, doc_id: str) -> bool:
        """Enqueue a document ID once; prevents duplicate concurrent processing."""
        if doc_id in self._queued_ids:
            return False
        self._queued_ids.add(doc_id)
        self._queue.put_nowait(_QueuedDoc(doc_id=doc_id))
        return True

    def _recover_incomplete_jobs(self) -> tuple[list[str], set[str]]:
        """Step 1 of startup recovery: reset 'processing' -> 'pending' atomically."""
        now = _utc_now_iso()
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                UPDATE documents
                SET status = 'pending', updated_at = ?
                WHERE status = 'processing'
                """,
                (now,),
            )
            pending_rows = conn.execute(
                """
                SELECT id FROM documents
                WHERE status = 'pending'
                ORDER BY created_at ASC, id ASC
                """
            ).fetchall()
            active_rows = conn.execute(
                "SELECT id FROM documents WHERE status = 'active'"
            ).fetchall()
            return [str(r["id"]) for r in pending_rows], {str(r["id"]) for r in active_rows}

    def _cleanup_terminal_doc_files(self) -> None:
        """Step 3 of startup recovery: unlink leftover files ONLY for deleted/failed docs."""
        rows = self.db.execute_query(
            "SELECT id, relative_path FROM documents WHERE status IN ('deleted', 'failed')"
        )
        for row in rows:
            doc_id = str(row["id"])
            if row.get("relative_path"):
                self._safe_unlink(self.paths.root / str(row["relative_path"]), self.paths.source_library_dir)
            self._safe_unlink(self.paths.extracted_text_dir / f"{doc_id}.json", self.paths.extracted_text_dir)
            self._safe_unlink(self.paths.chunks_dir / f"{doc_id}.json", self.paths.chunks_dir)
            self._safe_unlink(self.paths.tmp_dir / f"{doc_id}.extracted.tmp", self.paths.tmp_dir)
            self._safe_unlink(self.paths.tmp_dir / f"{doc_id}.chunks.tmp", self.paths.tmp_dir)

    def reconcile_on_startup(self) -> list[str]:
        """Execute verified Step 8A.2 recovery order before starting worker."""
        pending_ids, active_ids = self._recover_incomplete_jobs()
        if self.indexing_service is not None:
            try:
                self.indexing_service.reconcile_non_active_documents(active_ids)
            except Exception as exc:
                self.logger.error("Startup index reconciliation failed (%s)", type(exc).__name__)
        self._cleanup_terminal_doc_files()
        return pending_ids

    async def start(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        try:
            pending_ids = self.reconcile_on_startup()
            for doc_id in pending_ids:
                self._enqueue_if_absent(doc_id)
        except sqlite3.Error as exc:
            self.logger.error("Ingestion startup recovery failed (%s)", type(exc).__name__)
        self._worker_task = asyncio.create_task(self._worker_loop(), name="knowgrid-ingestion")

    async def stop(self) -> None:
        if self._worker_task is None:
            return
        self._worker_task.cancel()
        try:
            await self._worker_task
        except asyncio.CancelledError:
            pass
        self._worker_task = None

    async def wait_idle(self) -> None:
        """Wait until all currently queued ingestion jobs have finished."""
        await self._queue.join()

    def _safe_relative_path(self, target_path: Path) -> str:
        return target_path.resolve().relative_to(self.paths.root.resolve()).as_posix()

    def _ensure_within_dir(self, base_dir: Path, candidate: Path) -> Path:
        resolved_base = base_dir.resolve()
        resolved_candidate = candidate.resolve()
        if resolved_base not in resolved_candidate.parents:
            raise IngestionError("Unsafe file path rejected.", status_code=400)
        return resolved_candidate

    async def stage_and_enqueue_bytes(
        self,
        original_filename: str | None,
        data: bytes,
        replaces_doc_id: str | None = None,
    ) -> dict[str, Any]:
        """Convenience helper accepting raw bytes (uses the exact same streaming path)."""

        async def _reader(size: int) -> bytes:
            nonlocal offset
            if offset >= len(data):
                return b""
            chunk = data[offset : offset + size]
            offset += len(chunk)
            return chunk

        offset = 0
        return await self.stage_and_enqueue_stream(
            original_filename, _reader, replaces_doc_id=replaces_doc_id
        )

    async def replace_document_bytes(
        self,
        old_doc_id: str,
        original_filename: str | None,
        data: bytes,
    ) -> dict[str, Any]:
        """Stage a safe replacement for an active document using raw bytes."""
        return await self.stage_and_enqueue_bytes(
            original_filename, data, replaces_doc_id=old_doc_id
        )

    async def replace_document_stream(
        self,
        old_doc_id: str,
        original_filename: str | None,
        read_chunk: Any,
    ) -> dict[str, Any]:
        """Stage a safe replacement for an active document from an async stream."""
        return await self.stage_and_enqueue_stream(
            original_filename, read_chunk, replaces_doc_id=old_doc_id
        )

    async def stage_and_enqueue_stream(
        self,
        original_filename: str | None,
        read_chunk: Any,
        replaces_doc_id: str | None = None,
    ) -> dict[str, Any]:
        """Validate, stage to .tmp, atomically reserve quota in SQLite, and enqueue."""
        display_name = sanitize_display_filename(original_filename)
        file_type = detect_file_type(display_name)
        doc_id = uuid.uuid4().hex
        staging_path = self._ensure_within_dir(self.paths.tmp_dir, self.paths.tmp_dir / f"{doc_id}.part")

        digest = hashlib.sha256()
        bytes_written = 0
        try:
            with staging_path.open("wb") as out:
                while True:
                    chunk = await read_chunk(STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    bytes_written += len(chunk)
                    if bytes_written > MAX_FILE_SIZE_BYTES:
                        raise IngestionError(
                            "File exceeds the maximum allowed size of 100 MB.",
                            status_code=413,
                        )
                    digest.update(chunk)
                    out.write(chunk)

            if bytes_written <= 0:
                raise IngestionError("Empty files are not allowed.", status_code=400)

            actual_size = staging_path.stat().st_size
            if actual_size != bytes_written:
                raise IngestionError("File size changed during upload.", status_code=422)

            validate_file_signature(staging_path, file_type)
            content_hash = digest.hexdigest()

            dest_name = f"{doc_id}.{file_type}"
            dest_path = self._ensure_within_dir(
                self.paths.source_library_dir,
                self.paths.source_library_dir / dest_name,
            )
            rel_path = self._safe_relative_path(dest_path)
            now = _utc_now_iso()

            async with self._reserve_lock:
                # Reserve quota, validate replacement target & check duplicate atomically inside SQLite.
                with self.db.connect() as conn:
                    conn.execute("BEGIN IMMEDIATE;")
                    if replaces_doc_id is not None:
                        target_row = conn.execute(
                            "SELECT status FROM documents WHERE id = ?",
                            (replaces_doc_id,),
                        ).fetchone()
                        if target_row is None or target_row["status"] == "deleted":
                            raise IngestionError(
                                "Document to replace was not found.",
                                status_code=404,
                            )
                        if target_row["status"] != "active":
                            raise IngestionError(
                                "Only active documents can be replaced.",
                                status_code=409,
                            )

                        in_flight = conn.execute(
                            """
                            SELECT id FROM documents
                            WHERE replaces_doc_id = ? AND status IN ('pending', 'processing')
                            LIMIT 1
                            """,
                            (replaces_doc_id,),
                        ).fetchone()
                        if in_flight is not None:
                            raise IngestionError(
                                "A replacement is already pending or processing for this document.",
                                status_code=409,
                            )

                    dup = conn.execute(
                        """
                        SELECT id FROM documents
                        WHERE content_hash = ? AND status IN ('pending', 'processing', 'active')
                        LIMIT 1
                        """,
                        (content_hash,),
                    ).fetchone()
                    if dup is not None:
                        raise IngestionError(
                            "A document with identical content already exists in the Source Library.",
                            status_code=409,
                        )

                    usage = conn.execute(
                        """
                        SELECT COUNT(*) AS file_count, COALESCE(SUM(file_size_bytes), 0) AS total_bytes
                        FROM documents
                        WHERE status IN ('pending', 'processing', 'active')
                        """
                    ).fetchone()
                    file_count = int(usage["file_count"])
                    total_bytes = int(usage["total_bytes"])

                    if file_count >= MAX_ACTIVE_PENDING_FILES:
                        raise IngestionError(
                            "Source Library has reached the maximum limit of 500 active/pending files.",
                            status_code=409,
                        )
                    if total_bytes + actual_size > MAX_TOTAL_STORAGE_BYTES:
                        raise IngestionError(
                            "Upload would exceed the 1 GB Source Library original-file storage quota.",
                            status_code=413,
                        )

                    conn.execute(
                        """
                        INSERT INTO documents
                        (id, original_filename, relative_path, file_type, file_size_bytes,
                         content_hash, status, chunk_count, replaces_doc_id, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?, ?)
                        """,
                        (
                            doc_id,
                            display_name,
                            rel_path,
                            file_type,
                            actual_size,
                            content_hash,
                            replaces_doc_id,
                            now,
                            now,
                        ),
                    )

                try:
                    if dest_path.exists():
                        raise IngestionError("Destination file already exists.", status_code=409)
                    os.replace(staging_path, dest_path)
                except Exception:
                    with self.db.connect() as conn:
                        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
                    raise

            self._enqueue_if_absent(doc_id)
            return self.get_document(doc_id)  # type: ignore[return-value]
        finally:
            if staging_path.exists():
                try:
                    staging_path.unlink()
                except OSError:
                    pass

    async def _worker_loop(self) -> None:
        while True:
            item = await self._queue.get()
            try:
                await asyncio.to_thread(self._process_one, item.doc_id)
            except Exception as exc:
                self.logger.error("Unexpected ingestion failure for doc=%s (%s)", item.doc_id, type(exc).__name__)
            finally:
                self._queued_ids.discard(item.doc_id)
                self._queue.task_done()

    def _process_one(self, doc_id: str) -> None:
        now = _utc_now_iso()
        with self.db.connect() as conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET status = 'processing', updated_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (now, doc_id),
            )
            if cursor.rowcount != 1:
                return

        doc = self.get_document(doc_id)
        if not doc:
            return

        file_path = self.paths.root / doc["relative_path"]
        extracted_path = self._ensure_within_dir(
            self.paths.extracted_text_dir,
            self.paths.extracted_text_dir / f"{doc_id}.json",
        )
        extracted_tmp = self._ensure_within_dir(
            self.paths.tmp_dir,
            self.paths.tmp_dir / f"{doc_id}.extracted.tmp",
        )
        chunks_path = self._ensure_within_dir(
            self.paths.chunks_dir,
            self.paths.chunks_dir / f"{doc_id}.json",
        )
        chunks_tmp = self._ensure_within_dir(
            self.paths.tmp_dir,
            self.paths.tmp_dir / f"{doc_id}.chunks.tmp",
        )
        replaces_doc_id: str | None = doc.get("replaces_doc_id")

        try:
            if not file_path.exists():
                raise IngestionError("Stored document file is missing.", status_code=422)

            actual_hash, actual_size = _compute_file_hash_and_size(file_path)
            if actual_size != doc["file_size_bytes"] or actual_hash != doc["content_hash"]:
                raise IngestionError(
                    "File changed or was truncated before processing.",
                    status_code=422,
                )

            result = extract_document(file_path, doc["file_type"])
            payload = {"doc_id": doc_id, "original_filename": doc["original_filename"], **result}
            extracted_tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(extracted_tmp, extracted_path)

            chunk_count = 0
            if self.indexing_service is not None and self.embed_fn is not None:
                try:
                    chunk_extracted_file(
                        extracted_path=extracted_path,
                        chunks_dir=self.paths.chunks_dir,
                        tmp_dir=self.paths.tmp_dir,
                        config=self.chunking_config,
                        embed_fn=self.embed_fn,
                    )
                except ChunkingError as exc:
                    raise IngestionError(f"Chunking failed: {exc}", status_code=422) from exc

                try:
                    staged = self.indexing_service.stage_document_chunks(doc_id, self.embed_fn)
                    chunk_count = int(staged["indexed_chunks"])
                except IndexingError as exc:
                    raise IngestionError(f"Indexing failed: {exc.message}", status_code=500) from exc

            done_at = _utc_now_iso()
            old_relative_path: str | None = None
            with self.db.connect() as conn:
                conn.execute("BEGIN IMMEDIATE;")
                if replaces_doc_id:
                    old_row = conn.execute(
                        "SELECT status, relative_path FROM documents WHERE id = ?",
                        (replaces_doc_id,),
                    ).fetchone()
                    if old_row and old_row["status"] == "active":
                        old_relative_path = str(old_row["relative_path"])
                        conn.execute(
                            """
                            UPDATE documents
                            SET status = 'deleted', deleted_at = ?, updated_at = ?
                            WHERE id = ? AND status = 'active'
                            """,
                            (done_at, done_at, replaces_doc_id),
                        )

                conn.execute(
                    """
                    UPDATE documents
                    SET status = 'active', extraction_method = ?, chunk_count = ?,
                        replaces_doc_id = NULL, error_message = NULL, updated_at = ?
                    WHERE id = ? AND status = 'processing'
                    """,
                    (result["extraction_method"], chunk_count, done_at, doc_id),
                )

            # Best-effort post-swap cleanup of replaced document (startup reconciler covers crashes).
            if replaces_doc_id:
                self._purge_doc_artifacts(replaces_doc_id, old_relative_path)

        except IngestionError as exc:
            self._mark_failed(doc_id, exc.message, file_path, extracted_tmp, extracted_path, chunks_tmp, chunks_path)
        except (OSError, sqlite3.Error):
            self._mark_failed(
                doc_id,
                "Document processing failed unexpectedly.",
                file_path,
                extracted_tmp,
                extracted_path,
                chunks_tmp,
                chunks_path,
            )
        finally:
            for tmp_p in (extracted_tmp, chunks_tmp):
                if tmp_p.exists():
                    try:
                        tmp_p.unlink()
                    except OSError:
                        pass

    def _purge_doc_artifacts(self, doc_id: str, relative_path: str | None) -> bool:
        """Remove indexes & on-disk files for a non-active doc. Returns True if cleanup succeeded."""
        cleanup_ok = True
        if self.indexing_service is not None:
            try:
                self.indexing_service.remove_document_from_indexes(doc_id)
            except (IndexingError, Exception) as exc:
                cleanup_ok = False
                self.logger.error("Index cleanup pending for doc=%s (%s)", doc_id, type(exc).__name__)
        if relative_path:
            self._safe_unlink(self.paths.root / relative_path, self.paths.source_library_dir)
        self._safe_unlink(self.paths.extracted_text_dir / f"{doc_id}.json", self.paths.extracted_text_dir)
        self._safe_unlink(self.paths.chunks_dir / f"{doc_id}.json", self.paths.chunks_dir)
        return cleanup_ok

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        """Mark doc deleted in SQLite first, then clean indexes & files (tombstone retained)."""
        doc = self.get_document(doc_id)
        if doc is None or doc["status"] == "deleted":
            raise IngestionError("Document not found.", status_code=404)

        now = _utc_now_iso()
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                UPDATE documents
                SET status = 'deleted', deleted_at = ?, updated_at = ?
                WHERE id = ? AND status != 'deleted'
                """,
                (now, now, doc_id),
            )

        cleanup_ok = self._purge_doc_artifacts(doc_id, doc.get("relative_path"))
        index_in_sync = True
        if self.indexing_service is not None:
            try:
                index_in_sync = bool(self.indexing_service.get_status()["in_sync"])
            except Exception:
                index_in_sync = False

        return {
            "id": doc_id,
            "status": "deleted",
            "cleanup_pending": not cleanup_ok,
            "index_in_sync": index_in_sync,
        }

    def _safe_unlink(self, path: Path, allowed_dir: Path) -> None:
        """Delete a file only if it resides safely inside ``allowed_dir``."""
        try:
            resolved = self._ensure_within_dir(allowed_dir, path)
            if resolved.exists():
                resolved.unlink()
        except (IngestionError, OSError) as exc:
            self.logger.warning("Safe cleanup skipped (%s)", type(exc).__name__)

    def _mark_failed(
        self,
        doc_id: str,
        message: str,
        original_path: Path,
        extracted_tmp: Path,
        extracted_path: Path,
        chunks_tmp: Path | None = None,
        chunks_path: Path | None = None,
    ) -> None:
        # Never touch files or indexes belonging to an already-active document.
        current = self.get_document(doc_id)
        if current is None or current["status"] == "active":
            return

        if self.indexing_service is not None:
            try:
                self.indexing_service.remove_document_from_indexes(doc_id)
            except Exception as exc:
                self.logger.warning("Failed-doc index cleanup skipped (%s)", type(exc).__name__)

        # Clean up temp files, incomplete extracted/chunk JSON, and failed original file.
        self._safe_unlink(extracted_tmp, self.paths.tmp_dir)
        self._safe_unlink(extracted_path, self.paths.extracted_text_dir)
        if chunks_tmp is not None:
            self._safe_unlink(chunks_tmp, self.paths.tmp_dir)
        if chunks_path is not None:
            self._safe_unlink(chunks_path, self.paths.chunks_dir)
        self._safe_unlink(original_path, self.paths.source_library_dir)

        now = _utc_now_iso()
        try:
            with self.db.connect() as conn:
                conn.execute(
                    """
                    UPDATE documents
                    SET status = 'failed', error_message = ?, updated_at = ?
                    WHERE id = ? AND status != 'active'
                    """,
                    (message, now, doc_id),
                )
        except sqlite3.Error as exc:
            self.logger.error("Failed to persist failure status for doc=%s (%s)", doc_id, type(exc).__name__)

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        rows = self.db.execute_query(
            """
            SELECT id, original_filename, relative_path, file_type, file_size_bytes,
                   content_hash, status, chunk_count, extraction_method, error_message,
                   replaces_doc_id, created_at, updated_at, deleted_at
            FROM documents
            WHERE id = ?
            """,
            (doc_id,),
        )
        return rows[0] if rows else None

    def list_documents(
        self,
        status_filter: str | None = None,
        file_type_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["status != 'deleted'"]
        params: list[Any] = []
        if status_filter:
            clauses.append("status = ?")
            params.append(status_filter)
        if file_type_filter:
            clauses.append("file_type = ?")
            params.append(file_type_filter)
        sql = f"""
            SELECT id, original_filename, relative_path, file_type, file_size_bytes,
                   content_hash, status, chunk_count, extraction_method, error_message,
                   replaces_doc_id, created_at, updated_at, deleted_at
            FROM documents
            WHERE {' AND '.join(clauses)}
            ORDER BY created_at DESC
        """
        return self.db.execute_query(sql, tuple(params))

    def get_quota_status(self) -> dict[str, int]:
        usage = self.db.get_active_storage_usage()
        return {
            "file_count": usage["file_count"],
            "max_files": MAX_ACTIVE_PENDING_FILES,
            "total_bytes": usage["total_bytes"],
            "max_bytes": MAX_TOTAL_STORAGE_BYTES,
            "remaining_bytes": max(0, MAX_TOTAL_STORAGE_BYTES - usage["total_bytes"]),
            "max_file_bytes": MAX_FILE_SIZE_BYTES,
        }
