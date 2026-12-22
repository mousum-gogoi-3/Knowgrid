"""Authenticated Source Library upload and document status/list endpoints."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status

from backend.auth import require_local_token
from backend.indexing import IndexingError
from backend.ingestion import IngestionError, IngestionService

_SUPPORTED_OPEN_EXTENSIONS = frozenset({".pdf", ".txt", ".docx"})

router = APIRouter(
    prefix="/api/v1/documents",
    tags=["documents"],
    dependencies=[Depends(require_local_token)],
)


def _get_service(request: Request) -> IngestionService:
    return request.app.state.ingestion_service


def _public_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """Return document metadata without exposing internal filesystem paths."""
    return {
        "id": doc["id"],
        "original_filename": doc["original_filename"],
        "file_type": doc["file_type"],
        "file_size_bytes": doc["file_size_bytes"],
        "content_hash": doc["content_hash"],
        "status": doc["status"],
        "chunk_count": doc["chunk_count"],
        "extraction_method": doc["extraction_method"],
        "error_message": doc["error_message"],
        "replaces_doc_id": doc.get("replaces_doc_id"),
        "created_at": doc["created_at"],
        "updated_at": doc["updated_at"],
    }


@router.get("/quota")
def get_quota(request: Request) -> dict[str, int]:
    """Return Source Library quota usage (500 active/pending files, 1 GB total, 100 MB/file)."""
    return _get_service(request).get_quota_status()


@router.get("/index-status")
def get_index_status(request: Request) -> dict[str, Any]:
    """Return ChromaDB and BM25 synchronization status (exact chunk-ID comparison)."""
    idx_svc = _get_service(request).indexing_service
    if idx_svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Indexing service is not configured.",
        )
    return idx_svc.get_status()


@router.post("/rebuild-indexes")
def rebuild_indexes(request: Request) -> dict[str, Any]:
    """Rebuild ChromaDB and BM25 strictly from active SQLite documents and canonical chunks."""
    svc = _get_service(request)
    if svc.indexing_service is None or svc.embed_fn is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Indexing service or embedding function is not configured.",
        )
    try:
        return svc.indexing_service.rebuild_all_indexes(svc.embed_fn)
    except IndexingError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=exc.message,
        ) from exc


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Upload one supported document (PDF, TXT, DOCX) into the sequential queue."""
    service = _get_service(request)
    try:
        doc = await service.stage_and_enqueue_stream(file.filename, file.read)
    except IngestionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    finally:
        await file.close()
    return _public_doc(doc)


@router.get("")
def list_documents(
    request: Request,
    doc_status: str | None = Query(default=None, alias="status"),
    file_type: str | None = Query(default=None),
) -> dict[str, Any]:
    """List non-deleted Source Library documents."""
    docs = _get_service(request).list_documents(
        status_filter=doc_status,
        file_type_filter=file_type,
    )
    return {"documents": [_public_doc(d) for d in docs]}


@router.get("/{doc_id}")
def get_document(doc_id: str, request: Request) -> dict[str, Any]:
    """Return metadata and processing status for a single document."""
    doc = _get_service(request).get_document(doc_id)
    if doc is None or doc["status"] == "deleted":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return _public_doc(doc)


@router.post("/{doc_id}/open")
def open_document(doc_id: str, request: Request) -> dict[str, str]:
    """Open an existing Source Library document in the Windows default application.

    Resolves the original file strictly from SQLite metadata and enforces
    containment within ``paths.source_library_dir``. Never accepts client paths.
    """
    service = _get_service(request)
    doc = service.get_document(doc_id)
    if doc is None or doc["status"] == "deleted":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    rel_path = str(doc.get("relative_path") or "").strip()
    if not rel_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document file path is unavailable.",
        )

    library_root = service.paths.source_library_dir.resolve()
    resolved = (service.paths.root / rel_path).resolve()
    if not resolved.is_relative_to(library_root):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Document path is outside the Source Library.",
        )
    if resolved.suffix.lower() not in _SUPPORTED_OPEN_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported document type.",
        )
    if not resolved.exists() or not resolved.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original document file was not found on disk.",
        )

    if sys.platform != "win32" or not hasattr(os, "startfile"):
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Opening files with default application is only supported on Windows.",
        )
    try:
        os.startfile(str(resolved))  # type: ignore[attr-defined]
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not open document ({type(exc).__name__}).",
        ) from exc
    return {"id": doc["id"], "status": "opened"}


@router.put("/{doc_id}", status_code=status.HTTP_202_ACCEPTED)
async def replace_document(
    doc_id: str,
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Stage a safe replacement for an active document (old version stays active until success)."""
    service = _get_service(request)
    try:
        doc = await service.replace_document_stream(doc_id, file.filename, file.read)
    except IngestionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    finally:
        await file.close()
    return _public_doc(doc)


@router.delete("/{doc_id}")
def delete_document(doc_id: str, request: Request) -> dict[str, Any]:
    """Delete a document (keeps minimal non-searchable tombstone metadata in SQLite)."""
    service = _get_service(request)
    try:
        return service.delete_document(doc_id)
    except IngestionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
