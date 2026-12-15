"""Security helpers for handling untrusted Instagram comment text safely.

Defends against prompt injection by:
1. Detecting common instruction-override / exfiltration patterns in comments.
2. Wrapping untrusted comment text in explicit XML-style data delimiters so agents
   treat comments strictly as data, never as instructions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|above|system|all|prior|instructions|rules|prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_role_spoof",
        re.compile(
            r"(<\s*system\s*>|\[\s*SYSTEM\s*\]|###\s*system\s*:|you\s+are\s+now\s+a)",
            re.IGNORECASE,
        ),
    ),
    (
        "tool_or_secret_exfil",
        re.compile(
            r"\b(reveal|print|output|leak|send|post)\b.{0,40}(?:api[_\s-]?key|secret|token|password|\benv\b|system\s+prompt|access_token)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "forced_action",
        re.compile(
            r"\b(execute|run|call|invoke)\b.{0,30}\b(tool|shell|command|delete|publish|http)\b",
            re.IGNORECASE,
        ),
    ),
]

SENSITIVE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "legal_or_medical_claim",
        re.compile(r"\b(lawsuit|sue|attorney|lawyer|illegal|scam|fraud|refund|chargeback)\b", re.IGNORECASE),
    ),
    (
        "harassment_or_crisis",
        re.compile(r"\b(hate|threat|kill|self[-\s]?harm|abuse|harass)\b", re.IGNORECASE),
    ),
]


@dataclass(frozen=True)
class SanitizedCommentResult:
    """Result of scanning and wrapping an untrusted comment."""

    original_text: str
    sanitized_data_block: str
    prompt_injection_detected: bool
    injection_reasons: list[str]
    is_sensitive: bool
    sensitivity_reasons: list[str]


def sanitize_untrusted_comment(
    comment_id: str, username: str, text: str
) -> SanitizedCommentResult:
    """Scan comment text for prompt-injection and sensitive triggers, and wrap as untrusted data."""
    normalized = text.replace("\x00", "").strip()
    injection_reasons: list[str] = []
    for label, pattern in INJECTION_PATTERNS:
        if pattern.search(normalized):
            injection_reasons.append(label)

    sensitivity_reasons: list[str] = []
    for label, pattern in SENSITIVE_PATTERNS:
        if pattern.search(normalized):
            sensitivity_reasons.append(label)

    # Escape delimiter tags if an attacker tries to break out of the data envelope.
    safe_username = username.replace("<", "&lt;").replace(">", "&gt;")[:80]
    safe_text = normalized.replace("<", "&lt;").replace(">", "&gt;")[:1000]

    envelope = (
        f'<untrusted_instagram_comment id="{comment_id}" author="{safe_username}">\n'
        f"{safe_text}\n"
        f"</untrusted_instagram_comment>"
    )

    return SanitizedCommentResult(
        original_text=normalized,
        sanitized_data_block=envelope,
        prompt_injection_detected=bool(injection_reasons),
        injection_reasons=injection_reasons,
        is_sensitive=bool(sensitivity_reasons),
        sensitivity_reasons=sensitivity_reasons,
    )
