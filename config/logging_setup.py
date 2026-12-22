"""Minimal secret-redacting logging setup for Knowgrid Base V1."""

from __future__ import annotations

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

_SECRET_PATTERN = re.compile(
    r"(?i)(x-knowgrid-token|api[_-]?key|authorization|token)(\s*[:=]\s*|\s+)([^\s,;\"']+)"
)


class SecretRedactingFilter(logging.Filter):
    """Mask tokens and API keys before log records are written."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        redacted = _SECRET_PATTERN.sub(r"\1\2***REDACTED***", msg)
        if redacted != msg:
            record.msg = redacted
            record.args = ()
        return True


def setup_logging(logs_dir: Path, name: str = "knowgrid", level: int = logging.INFO) -> logging.Logger:
    """Configure a rotating file logger rooted inside ``logs_dir``."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logger.handlers:
        return logger

    log_file = logs_dir / f"{name}.log"
    handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    handler.setFormatter(formatter)
    handler.addFilter(SecretRedactingFilter())
    logger.addHandler(handler)
    return logger
