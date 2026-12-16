"""Request/session-scoped runtime configuration for multi-user isolation and BYOK."""

from __future__ import annotations

import contextvars
import re
from dataclasses import dataclass
from typing import Optional

_SAFE_WORKSPACE_RE = re.compile(r"[^a-zA-Z0-9_-]")


def sanitize_workspace_id(raw: Optional[str]) -> str:
    """Normalize a workspace/session identifier to a safe alphanumeric/dash/underscore string."""
    if not raw or not raw.strip():
        return "default"
    cleaned = _SAFE_WORKSPACE_RE.sub("", raw.strip())[:64]
    return cleaned or "default"


@dataclass(frozen=True)
class RuntimeConfig:
    """Per-request overrides supplied by UI session headers (never persisted to disk)."""

    workspace_id: str = "default"
    groq_api_key: Optional[str] = None
    groq_model: Optional[str] = None
    dry_run: Optional[bool] = None
    instagram_access_token: Optional[str] = None
    instagram_user_id: Optional[str] = None
    language: str = "English"


_runtime_var: contextvars.ContextVar[RuntimeConfig] = contextvars.ContextVar(
    "feedpilot_runtime_config", default=RuntimeConfig()
)


def set_runtime_config(cfg: RuntimeConfig) -> contextvars.Token[RuntimeConfig]:
    """Bind request/session RuntimeConfig to the current execution context."""
    return _runtime_var.set(cfg)


def reset_runtime_config(token: contextvars.Token[RuntimeConfig]) -> None:
    """Restore previous RuntimeConfig."""
    _runtime_var.reset(token)


def get_runtime_config() -> RuntimeConfig:
    """Return active RuntimeConfig for the current thread/task."""
    return _runtime_var.get()
