"""Minimal JSON settings container for Knowgrid Base V1.

Stores configurable external dependency paths and initial RAG defaults without
hardcoding drive letters in application logic.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from config.paths import AppPaths


@dataclass
class Settings:
    """Application settings persisted in ``config/settings.json``."""

    # External dependencies (user-configurable; left blank until configured)
    llama_dir: str = ""
    generation_model_path: str = ""
    tesseract_path: str = ""

    # Local model filenames relative to models/
    embedding_model_file: str = "Qwen3-Embedding-0.6B-Q8_0.gguf"
    embedding_dim: int = 1024
    reranker_model_file: str = "Qwen3-Reranker-0.6B-Q4_K_M.gguf"

    # Base V1.1 extension hook (unused in Base V1.0)
    adapter_path: str = ""

    # Source Library approved limits
    max_file_size_mb: int = 100
    max_total_storage_gb: float = 1.0
    max_active_files: int = 500

    # Initial experimental chunking defaults
    chunking_strategy: str = "hybrid_adaptive"
    chunk_target_tokens: int = 500
    chunk_min_tokens: int = 100
    chunk_max_tokens: int = 700
    chunk_overlap_tokens: int = 75

    # Evaluation default
    eval_top_k: int = 5


def load_settings(paths: AppPaths | None = None) -> Settings:
    """Load settings from JSON if present; otherwise return defaults."""
    app_paths = paths or AppPaths.from_root()
    settings_path: Path = app_paths.settings_file
    if not settings_path.exists():
        return Settings()
    raw = json.loads(settings_path.read_text(encoding="utf-8"))
    valid_keys = Settings.__dataclass_fields__.keys()
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    return Settings(**filtered)


def save_settings(settings: Settings, paths: AppPaths | None = None) -> Path:
    """Persist settings to ``config/settings.json``."""
    app_paths = paths or AppPaths.from_root()
    app_paths.config_dir.mkdir(parents=True, exist_ok=True)
    app_paths.settings_file.write_text(
        json.dumps(asdict(settings), indent=2),
        encoding="utf-8",
    )
    return app_paths.settings_file
