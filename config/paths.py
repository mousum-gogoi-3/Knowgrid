"""Portable, root-relative path management for Knowgrid Base V1.

No drive letters or absolute paths are hardcoded here. All application-managed
paths are resolved relative to the detected Knowgrid installation root.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


def get_project_root() -> Path:
    """Detect the Knowgrid installation root automatically."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AppPaths:
    """Resolved internal paths rooted at ``root``."""

    root: Path
    config_dir: Path
    settings_file: Path
    data_dir: Path
    source_library_dir: Path
    processed_dir: Path
    extracted_text_dir: Path
    chunks_dir: Path
    database_dir: Path
    sqlite_db: Path
    indexes_dir: Path
    chroma_dir: Path
    bm25_dir: Path
    models_dir: Path
    evaluation_dir: Path
    eval_datasets_dir: Path
    eval_reports_dir: Path
    logs_dir: Path
    cache_dir: Path
    tmp_dir: Path

    @classmethod
    def from_root(cls, root: Path | None = None) -> AppPaths:
        base = (root or get_project_root()).resolve()
        data_dir = base / "data"
        processed_dir = data_dir / "processed"
        database_dir = base / "database"
        indexes_dir = base / "indexes"
        evaluation_dir = base / "evaluation"
        config_dir = base / "config"
        return cls(
            root=base,
            config_dir=config_dir,
            settings_file=config_dir / "settings.json",
            data_dir=data_dir,
            source_library_dir=data_dir / "source_library",
            processed_dir=processed_dir,
            extracted_text_dir=processed_dir / "extracted_text",
            chunks_dir=processed_dir / "chunks",
            database_dir=database_dir,
            sqlite_db=database_dir / "knowgrid.db",
            indexes_dir=indexes_dir,
            chroma_dir=indexes_dir / "chroma",
            bm25_dir=indexes_dir / "bm25",
            models_dir=base / "models",
            evaluation_dir=evaluation_dir,
            eval_datasets_dir=evaluation_dir / "datasets",
            eval_reports_dir=evaluation_dir / "reports",
            logs_dir=base / "logs",
            cache_dir=base / ".cache",
            tmp_dir=base / ".tmp",
        )


def configure_local_temp_and_cache(paths: AppPaths) -> None:
    """Redirect common temp/cache environment variables inside the Knowgrid root."""
    os.environ.setdefault("TMP", str(paths.tmp_dir))
    os.environ.setdefault("TEMP", str(paths.tmp_dir))
    os.environ.setdefault("PIP_CACHE_DIR", str(paths.cache_dir / "pip"))
    os.environ.setdefault("HF_HOME", str(paths.cache_dir / "huggingface"))


def validate_external_paths(
    llama_dir: str | None = None,
    generation_model_path: str | None = None,
    tesseract_path: str | None = None,
) -> dict[str, bool]:
    """Check whether configured optional/external paths currently exist."""
    results: dict[str, bool] = {}
    if llama_dir:
        results["llama_dir"] = Path(llama_dir).exists()
    if generation_model_path:
        results["generation_model_path"] = Path(generation_model_path).exists()
    if tesseract_path:
        results["tesseract_path"] = Path(tesseract_path).exists()
    return results
