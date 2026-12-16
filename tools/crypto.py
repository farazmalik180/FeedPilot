"""Security utilities: at-rest token encryption (Fernet) and secret redaction."""

from __future__ import annotations

import base64
import hashlib
import os
import re
from functools import lru_cache
from cryptography.fernet import Fernet, InvalidToken

_SECRET_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"gsk_[A-Za-z0-9_-]{10,}"),
    re.compile(r"IGAA[A-Za-z0-9_-]{10,}"),
    re.compile(r"(access_token=)[^&\s]+", re.IGNORECASE),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._-]+", re.IGNORECASE),
]


def redact_secrets(text: str) -> str:
    """Mask known API keys and tokens before writing logs or traces."""
    if not text:
        return text
    masked = text
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 1:
            masked = pat.sub(r"\1[REDACTED]", masked)
        else:
            masked = pat.sub("[REDACTED]", masked)
    return masked


@lru_cache(maxsize=1)
def _get_fernet() -> Fernet:
    """Derive a stable Fernet key from FEEDPILOT_ENCRYPTION_KEY or runtime secret fallback."""
    raw = os.getenv("FEEDPILOT_ENCRYPTION_KEY", "").strip()
    if not raw:
        # Derive deterministic key from app secret / host fallback so local dev works seamlessly;
        # production deployments should set FEEDPILOT_ENCRYPTION_KEY in secrets/env.
        seed = os.getenv("INSTAGRAM_APP_SECRET") or os.getenv("GROQ_API_KEY") or "feedpilot-local-dev-key"
        digest = hashlib.sha256(seed.encode("utf-8")).digest()
        key = base64.urlsafe_b64encode(digest)
        return Fernet(key)
    try:
        # Support either a raw Fernet key or an arbitrary passphrase
        Fernet(raw.encode("utf-8"))
        return Fernet(raw.encode("utf-8"))
    except Exception:
        digest = hashlib.sha256(raw.encode("utf-8")).digest()
        return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_token(plaintext: str) -> str:
    """Encrypt an OAuth/API token before persisting to SQLite."""
    if not plaintext:
        return ""
    if plaintext.startswith("enc:"):
        return plaintext
    token = _get_fernet().encrypt(plaintext.encode("utf-8")).decode("utf-8")
    return f"enc:{token}"


def decrypt_token(stored: str) -> str:
    """Decrypt a stored token (supports legacy plaintext values gracefully)."""
    if not stored:
        return ""
    if not stored.startswith("enc:"):
        return stored
    payload = stored[4:].encode("utf-8")
    try:
        return _get_fernet().decrypt(payload).decode("utf-8")
    except InvalidToken:
        return ""
