"""Structured logging configuration with automatic secret redaction."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from tools.crypto import redact_secrets


class RedactingJsonFormatter(logging.Formatter):
    """JSON log formatter that strips secrets and includes request/workspace context."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        for attr in ("request_id", "workspace_id", "method", "path", "status_code", "latency_ms"):
            val = getattr(record, attr, None)
            if val is not None:
                payload[attr] = val
        return json.dumps(payload, default=str)


def get_logger(name: str = "feedpilot") -> logging.Logger:
    """Return a configured logger with secret-redacting JSON formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(RedactingJsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
