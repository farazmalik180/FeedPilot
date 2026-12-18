"""Groq LLM provider abstraction built on LiteLLM and CrewAI BaseLLM.

Features:
- Model and API key loaded exclusively from .env via Settings (never hard-coded).
- Sliding-window / interval RPM request throttle to protect Groq free tier.
- Exponential backoff with jitter on HTTP 429 / RateLimitError.
- SQLite response cache keyed by (model, messages, response_model).
- Token usage, approximate USD cost estimation, and step trace persistence.
- Deterministic schema-aware DRY-RUN fallback when GROQ_API_KEY is unset and DRY_RUN=true.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import random
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Type
import os
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
import litellm
from crewai import BaseLLM
from pydantic import BaseModel

from config import Settings, get_settings
from models.db import save_trace
from models.schemas import AgentStepTrace
from tools.crypto import redact_secrets
from tools.runtime_context import get_runtime_config

# Suppress noisy litellm telemetry/debug logs
litellm.telemetry = False

# Context variable holding active (run_id, flow_name) for automatic step tracing
_trace_context: contextvars.ContextVar[tuple[str, str]] = contextvars.ContextVar(
    "feedpilot_trace_context", default=("adhoc", "direct")
)


def set_trace_context(run_id: str, flow_name: str) -> contextvars.Token[tuple[str, str]]:
    """Bind current Flow run_id and flow_name for trace attribution."""
    return _trace_context.set((run_id, flow_name))


def reset_trace_context(token: contextvars.Token[tuple[str, str]]) -> None:
    """Restore previous trace context."""
    _trace_context.reset(token)


def get_trace_context() -> tuple[str, str]:
    """Return active (run_id, flow_name)."""
    return _trace_context.get()


# Approximate Groq pricing per 1M tokens (USD) for cost telemetry
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
    "qwen/qwen3.8-27b": (0.25, 0.50),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "mixtral-8x7b-32768": (0.24, 0.24),
    "gemma2-9b-it": (0.20, 0.20),
}

ACTIVE_GROQ_FALLBACK_MODELS: tuple[str, ...] = (
    "groq/openai/gpt-oss-120b",
    "groq/openai/gpt-oss-20b",
    "groq/qwen/qwen3.8-27b",
)


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a Groq model call."""
    short_name = model.split("/", 1)[-1].lower()
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(short_name, (0.50, 0.70))
    return (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate


class RateLimitThrottle:
    """Thread-safe requests-per-minute (RPM) throttle."""

    def __init__(self, rpm_limit: int = 20) -> None:
        self.rpm_limit = max(1, rpm_limit)
        self.min_interval = 60.0 / float(self.rpm_limit)
        self._lock = threading.Lock()
        self._last_call_ts = 0.0

    def acquire(self, sleep_fn: Callable[[float], None] = time.sleep) -> float:
        """Block until a request slot is available; return seconds slept."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call_ts
            wait = max(0.0, self.min_interval - elapsed)
            if wait > 0:
                sleep_fn(wait)
            self._last_call_ts = time.monotonic()
            return wait


@dataclass
class CachedCompletion:
    """Cached completion record."""

    text: str
    prompt_tokens: int
    completion_tokens: int


class SQLiteResponseCache:
    """Persistent SQLite cache for LLM responses to conserve Groq free-tier quota."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_table()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _init_table(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def make_key(
        model: str,
        messages: Any,
        response_model_name: str = "",
        temperature: float = 0.2,
    ) -> str:
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "response_model": response_model_name,
                "temperature": temperature,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[CachedCompletion]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT response_text, prompt_tokens, completion_tokens FROM llm_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            return CachedCompletion(text=row[0], prompt_tokens=row[1], completion_tokens=row[2])

    def set(
        self,
        key: str,
        model: str,
        response_text: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache
                (cache_key, model, response_text, prompt_tokens, completion_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (key, model, response_text, prompt_tokens, completion_tokens, time.time()),
            )
            conn.commit()


def _is_rate_limit_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "ratelimit" in name
        or "rate_limit" in msg
        or "429" in msg
        or getattr(exc, "status_code", None) == 429
    )


def _is_model_unavailable_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "notfound" in name
        or getattr(exc, "status_code", None) == 404
        or "does not exist" in msg
        or "model_decommissioned" in msg
        or "decommissioned" in msg
        or "do not have access to it" in msg
    )


def _discover_groq_fallback_model(api_key: str, failed_model: str) -> Optional[str]:
    """Query Groq's /models endpoint (or static fallback list) for an active chat model."""
    failed_short = failed_model.removeprefix("groq/").lower()
    try:
        import httpx

        resp = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5.0,
        )
        if resp.status_code == 200:
            rows = resp.json().get("data", [])
            chat_ids = [
                str(r.get("id", ""))
                for r in rows
                if isinstance(r, dict)
                and r.get("id")
                and str(r.get("id", "")).lower() != failed_short
                and not any(
                    bad in str(r.get("id", "")).lower()
                    for bad in ("whisper", "orpheus", "guard", "safeguard", "tts", "playai")
                )
            ]
            for preferred in ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"):
                if preferred in chat_ids:
                    return f"groq/{preferred}"
            if chat_ids:
                return f"groq/{chat_ids[0]}"
    except Exception:
        pass

    for candidate in ACTIVE_GROQ_FALLBACK_MODELS:
        if candidate.lower() != failed_model.lower():
            return candidate
    return None


def call_with_backoff(
    fn: Callable[[], Any],
    max_retries: int = 4,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Execute `fn()` with exponential backoff + jitter on 429 rate-limit errors."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if not _is_rate_limit_error(exc) or attempt >= max_retries:
                raise
            delay = min(30.0, base_delay * (2**attempt)) + random.uniform(0.0, 0.25)
            sleep_fn(delay)
            attempt += 1


_ALLOWED_MESSAGE_KEYS = frozenset(
    {"role", "content", "name", "tool_calls", "tool_call_id", "function_call"}
)


def _sanitize_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Strip provider-specific keys (e.g. CrewAI's `cache_breakpoint`) rejected by Groq."""
    cleaned = {k: v for k, v in msg.items() if k in _ALLOWED_MESSAGE_KEYS}
    if isinstance(cleaned.get("content"), list):
        cleaned["content"] = [
            {k: v for k, v in blk.items() if k not in ("cache_breakpoint", "cache_control")}
            if isinstance(blk, dict)
            else blk
            for blk in cleaned["content"]
        ]
    return cleaned


def _normalize_messages(messages: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    return [_sanitize_message(dict(m)) for m in messages]


def _extract_token_counts(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return 0, 0
    if isinstance(usage, dict):
        return int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
    return int(getattr(usage, "prompt_tokens", 0)), int(getattr(usage, "completion_tokens", 0))


class GroqCrewLLM(BaseLLM):
    """CrewAI BaseLLM implementation backed by Groq via LiteLLM.

    Supports throttling, 429 backoff retries, SQLite response caching, step tracing,
    tool execution, and zero-key DRY-RUN fallback for safe local demos.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        settings: Optional[Settings] = None,
        temperature: float = 0.2,
        throttle: Optional[RateLimitThrottle] = None,
        cache: Optional[SQLiteResponseCache] = None,
        completion_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        cfg = settings or get_settings()
        chosen_model = model or cfg.groq_model
        super().__init__(
            model=chosen_model,
            temperature=temperature,
            api_key=cfg.groq_api_key or None,
            provider="groq",
            is_litellm=True,
        )
        self._settings = cfg
        self._throttle = throttle or RateLimitThrottle(rpm_limit=cfg.groq_rpm_limit)
        self._cache = cache or SQLiteResponseCache(cfg.llm_cache_path)
        self._completion_fn = completion_fn or litellm.completion

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        start_ts = time.perf_counter()
        norm_messages = _normalize_messages(messages)
        run_id, flow_name = get_trace_context()
        rt = get_runtime_config()
        effective_api_key = rt.groq_api_key if rt.groq_api_key is not None else self._settings.groq_api_key
        effective_model = rt.groq_model or self.model
        effective_dry_run = (
            rt.dry_run if rt.dry_run is not None else self._settings.feedpilot_dry_run
        )
        agent_name = getattr(from_agent, "role", None) or "FeedPilotAgent"
        step_name = (getattr(from_task, "description", None) or "llm_call")[:60]

        # 1. Dry-run fallback when GROQ_API_KEY is unset
        if not effective_api_key:
            if not effective_dry_run:
                raise RuntimeError(
                    "GROQ_API_KEY is not set in .env or session settings and dry_run is disabled."
                )
            text = _dry_run_generate(
                norm_messages=norm_messages,
                response_model=response_model,
                agent_name=agent_name,
                tools=tools,
                available_functions=available_functions,
            )
            p_tok = max(20, sum(len(str(m.get("content", ""))) for m in norm_messages) // 4)
            c_tok = max(20, len(text) // 4)
            latency = int((time.perf_counter() - start_ts) * 1000)
            self._record_trace(
                run_id, flow_name, agent_name, step_name, "dry_run", p_tok, c_tok, latency, "dry_run_mock", model_override=effective_model
            )
            return _maybe_parse_response_model(text, response_model)

        # 2. Check cache (only when not executing multi-step live tool loops)
        resp_model_name = response_model.__name__ if response_model else ""
        cache_key = SQLiteResponseCache.make_key(
            effective_model, norm_messages, resp_model_name, float(self.temperature or 0.2)
        )
        if self._settings.groq_cache_enabled and not tools:
            cached = self._cache.get(cache_key)
            if cached is not None:
                latency = int((time.perf_counter() - start_ts) * 1000)
                self._record_trace(
                    run_id,
                    flow_name,
                    agent_name,
                    step_name,
                    "cached",
                    cached.prompt_tokens,
                    cached.completion_tokens,
                    latency,
                    "cache_hit",
                    model_override=effective_model,
                )
                return _maybe_parse_response_model(cached.text, response_model)

        # 3. Live Groq call via LiteLLM with throttle + 429 exponential backoff
        working_messages = list(norm_messages)
        if response_model is not None:
            schema_hint = json.dumps(response_model.model_json_schema(), indent=2)
            working_messages.append(
                {
                    "role": "system",
                    "content": (
                        "Return ONLY valid JSON matching this Pydantic JSON schema "
                        f"({response_model.__name__}):\n{schema_hint}"
                    ),
                }
            )

        total_prompt_tokens = 0
        total_completion_tokens = 0
        max_tool_hops = 4
        final_text = ""

        for _ in range(max_tool_hops):
            self._throttle.acquire()
            kwargs: dict[str, Any] = {
                "model": effective_model,
                "messages": [_sanitize_message(m) for m in working_messages],
                "api_key": effective_api_key,
                "temperature": self.temperature if self.temperature is not None else 0.2,
            }
            if tools:
                kwargs["tools"] = tools
            if response_model is not None and not tools:
                kwargs["response_format"] = {"type": "json_object"}

            try:
                response = call_with_backoff(
                    lambda: self._completion_fn(**kwargs),
                    max_retries=self._settings.groq_max_retries,
                )
            except Exception as exc:
                if _is_model_unavailable_error(exc):
                    fallback = _discover_groq_fallback_model(effective_api_key, effective_model)
                    if fallback and fallback != effective_model:
                        effective_model = fallback
                        kwargs["model"] = effective_model
                        response = call_with_backoff(
                            lambda: self._completion_fn(**kwargs),
                            max_retries=self._settings.groq_max_retries,
                        )
                    else:
                        raise
                else:
                    raise
            p_tok, c_tok = _extract_token_counts(response)
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok

            choice = response.choices[0]
            msg = choice.message
            tool_calls = getattr(msg, "tool_calls", None)

            if tool_calls and available_functions:
                working_messages.append(msg.model_dump() if hasattr(msg, "model_dump") else dict(msg))
                for tc in tool_calls:
                    fn_name = tc.function.name
                    fn_args = json.loads(tc.function.arguments or "{}")
                    fn = available_functions.get(fn_name)
                    if fn is None:
                        tool_result = f"Tool '{fn_name}' is not available."
                    else:
                        try:
                            tool_result = str(fn(**fn_args))
                        except Exception as exc:
                            tool_result = f"Tool error: {exc}"
                    working_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": fn_name,
                            "content": tool_result,
                        }
                    )
                continue

            final_text = getattr(msg, "content", "") or ""
            break

        if self._settings.groq_cache_enabled and not tools and final_text:
            self._cache.set(
                cache_key,
                effective_model,
                final_text,
                total_prompt_tokens,
                total_completion_tokens,
            )

        latency = int((time.perf_counter() - start_ts) * 1000)
        self._record_trace(
            run_id,
            flow_name,
            agent_name,
            step_name,
            "success",
            total_prompt_tokens,
            total_completion_tokens,
            latency,
            "groq_litellm",
            model_override=effective_model,
        )
        return _maybe_parse_response_model(final_text, response_model)

    def _record_trace(
        self,
        run_id: str,
        flow_name: str,
        agent_name: str,
        step_name: str,
        status: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: int,
        details: str,
        model_override: Optional[str] = None,
    ) -> None:
        used_model = model_override or self.model
        total = prompt_tokens + completion_tokens
        cost = estimate_cost_usd(used_model, prompt_tokens, completion_tokens)
        trace = AgentStepTrace(
            run_id=run_id,
            flow_name=flow_name,
            agent_name=agent_name,
            step_name=step_name,
            model=used_model,
            status=status,  # type: ignore[arg-type]
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total,
            estimated_cost_usd=cost,
            latency_ms=latency_ms,
            details=redact_secrets(details),
        )
        try:
            save_trace(trace, database_url=self._settings.database_url)
        except Exception:
            # Never crash agent execution if trace persistence fails in an isolated test
            pass


def get_llm(model: Optional[str] = None, temperature: float = 0.2) -> GroqCrewLLM:
    """Factory returning a configured GroqCrewLLM instance."""
    settings = get_settings()
    rt = get_runtime_config()
    chosen_model = model or rt.groq_model or settings.groq_model
    return GroqCrewLLM(model=chosen_model, settings=settings, temperature=temperature)


def _maybe_parse_response_model(
    text: str, response_model: Optional[Type[BaseModel]]
) -> str | BaseModel:
    if response_model is None:
        return text
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return response_model.model_validate_json(cleaned)
    except Exception:
        try:
            from json_repair import repair_json

            repaired = repair_json(cleaned)
            return response_model.model_validate_json(repaired)
        except Exception:
            return text


def _dry_run_generate(
    norm_messages: list[dict[str, Any]],
    response_model: Optional[Type[BaseModel]],
    agent_name: str,
    tools: Any = None,
    available_functions: Optional[dict[str, Any]] = None,
) -> str:
    """Deterministic schema-aware mock responder for DRY-RUN mode without GROQ_API_KEY."""
    full_prompt = "\n".join(str(m.get("content", "")) for m in norm_messages)
    lower = full_prompt.lower()
    model_name = response_model.__name__ if response_model else ""

    # Handle CrewAI hierarchical manager delegation prompt or generic JSON tasks
    if "BrandProfileOutput" in model_name or ("brand strategist" in agent_name.lower() and "calendar" in lower):
        handle_match = re.search(r"@([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)", full_prompt)
        handle = f"@{handle_match.group(1)}" if handle_match else "@feedpilot_studio"
        payload = {
            "account_handle": handle,
            "positioning_statement": (
                f"{handle} empowers creators and small teams with practical, transparent "
                "workflows and actionable visual breakdowns."
            ),
            "voice_guidelines": [
                "Clear, practical, and zero-hype tone",
                "Lead with a specific insight or measurable takeaway",
                "Never make unverified guarantees or spammy claims",
            ],
            "content_pillars": [
                "Actionable Tutorials",
                "Behind-the-Scenes Process",
                "Tool & Workflow Breakdowns",
                "Community Q&A",
            ],
            "avoid_list": ["clickbait promises", "spam hashtags", "unverified medical or income claims"],
            "seven_day_calendar": [
                {
                    "day": d,
                    "pillar": ["Actionable Tutorials", "Behind-the-Scenes Process", "Tool & Workflow Breakdowns", "Community Q&A"][(d - 1) % 4],
                    "post_format": "carousel" if d in (1, 4, 6) else "single_image",
                    "topic": f"Day {d}: Practical creator workflow step #{d}",
                    "hook_idea": f"Stop wasting hours on step #{d} — try this 3-minute checklist.",
                    "call_to_action": "Save this post for your next sprint and share your workflow below.",
                    "best_time_utc": "14:00",
                }
                for d in range(1, 8)
            ],
        }
        return json.dumps(payload)

    if "CaptionSetOutput" in model_name or "caption writer" in agent_name.lower():
        topic_match = re.search(r"Topic:\s*(.+)", full_prompt)
        topic = topic_match.group(1).strip() if topic_match else "Creator productivity workflow"
        is_sponsored = "sponsored: true" in lower or "requires #ad" in lower or "add #ad" in lower
        revision_hint = ""
        if "revision" in lower or "fix" in lower or "compliance feedback" in lower:
            revision_hint = "Applied compliance reviewer feedback (disclosure & claim accuracy)."
        ad_prefix = "#ad " if is_sponsored else ""
        variants = [
            {
                "label": "short_punchy",
                "hook": f"{ad_prefix}A cleaner way to ship {topic[:50]} without the guesswork.",
                "body": (
                    f"{ad_prefix}Here is the focused 3-step checklist we use every week for {topic}. "
                    "Keep the workflow simple, verify every output, and iterate intentionally."
                ),
                "cta": "Save this checklist and tell us which step helps you most.",
                "full_caption": (
                    f"{ad_prefix}A cleaner way to ship {topic[:50]} without the guesswork.\n\n"
                    f"Here is the focused 3-step checklist we use every week for {topic}. "
                    "Keep the workflow simple, verify every output, and iterate intentionally.\n\n"
                    "Save this checklist and tell us which step helps you most."
                ),
            },
            {
                "label": "storytelling",
                "hook": f"{ad_prefix}Last month our process for {topic[:45]} felt chaotic.",
                "body": (
                    f"{ad_prefix}We stripped {topic} back to essentials: clear briefs, consistent "
                    "visuals, and a strict review pass before anything goes live."
                ),
                "cta": "Drop a comment if you want the template we use.",
                "full_caption": (
                    f"{ad_prefix}Last month our process for {topic[:45]} felt chaotic.\n\n"
                    f"We stripped {topic} back to essentials: clear briefs, consistent "
                    "visuals, and a strict review pass before anything goes live.\n\n"
                    "Drop a comment if you want the template we use."
                ),
            },
            {
                "label": "educational",
                "hook": f"{ad_prefix}3 practical principles behind {topic[:48]}:",
                "body": (
                    f"{ad_prefix}1) Start with one audience problem. 2) Match aspect ratio to intent. "
                    f"3) Review claims and disclosures before publishing {topic}."
                ),
                "cta": "Bookmark this breakdown for your next post.",
                "full_caption": (
                    f"{ad_prefix}3 practical principles behind {topic[:48]}:\n\n"
                    f"1) Start with one audience problem. 2) Match aspect ratio to intent. "
                    f"3) Review claims and disclosures before publishing {topic}.\n\n"
                    "Bookmark this breakdown for your next post."
                ),
            },
        ]
        return json.dumps(
            {
                "topic": topic,
                "variants": variants,
                "recommended_index": 0,
                "revision_notes_applied": revision_hint or None,
            }
        )

    if "HashtagSetOutput" in model_name or "hashtag specialist" in agent_name.lower():
        return json.dumps(
            {
                "niche_tags": ["#ContentWorkflow", "#CreatorSystems", "#VisualStorytelling"],
                "community_tags": ["#CreatorsOfInstagram", "#DesignProcess", "#BuildInPublic"],
                "broad_tags": ["#DigitalMarketing", "#ContentStrategy"],
                "combined_hashtags": [
                    "#ContentWorkflow",
                    "#CreatorSystems",
                    "#VisualStorytelling",
                    "#CreatorsOfInstagram",
                    "#DesignProcess",
                    "#BuildInPublic",
                    "#DigitalMarketing",
                    "#ContentStrategy",
                ],
                "rationale": "Balances specific niche discovery with mid-size community tags and avoids banned spam hashtags.",
            }
        )

    if "VisualEditOutput" in model_name or "visual editor" in agent_name.lower():
        paths = re.findall(r"([A-Za-z]:\\[^\s\"'\]]+\.(?:jpg|jpeg|png)|data/[^\s\"'\]]+\.(?:jpg|jpeg|png))", full_prompt, re.IGNORECASE)
        if not paths:
            paths = ["data/media/sample_post.jpg"]
        return json.dumps(
            {
                "edited_image_paths": paths,
                "public_urls": [],
                "aspect_ratio": "4:5",
                "alt_texts": [
                    f"Clean editorial graphic illustrating the post topic with readable typography ({i + 1}/{len(paths)})."
                    for i in range(len(paths))
                ],
                "operations_applied": ["crop:4:5", "resize:1080", "enhance:brightness=1.0,contrast=1.05"],
            }
        )

    if "ComplianceReviewOutput" in model_name or "compliance reviewer" in agent_name.lower():
        issues = []
        is_sponsored = "sponsored status: true" in lower
        draft_match = re.search(
            r"<draft_captions>(.*?)</draft_captions>", full_prompt, re.DOTALL | re.IGNORECASE
        )
        draft_text = (draft_match.group(1) if draft_match else full_prompt).lower()
        has_ad_tag = "#ad" in draft_text or "#sponsored" in draft_text or "paid partnership" in draft_text
        if is_sponsored and not has_ad_tag:
            issues.append(
                {
                    "category": "ad_disclosure",
                    "severity": "high",
                    "description": "Sponsored post is missing required #ad or #sponsored disclosure.",
                    "suggested_fix": "Prepend #ad clearly at the beginning of every caption variant.",
                }
            )
        false_claim_triggers = ["100% guaranteed", "miracle cure", "instant millionaire", "clinically proven to cure"]
        for trig in false_claim_triggers:
            if trig in draft_text:
                issues.append(
                    {
                        "category": "false_claim",
                        "severity": "high",
                        "description": f"Draft contains unverified or exaggerated claim: '{trig}'.",
                        "suggested_fix": "Replace absolute guarantee with truthful, measured phrasing.",
                    }
                )
        copyright_triggers = ["reposted without credit", "stolen photo", "copyrighted disney"]
        for trig in copyright_triggers:
            if trig in draft_text:
                issues.append(
                    {
                        "category": "copyright",
                        "severity": "high",
                        "description": f"Potential copyright infringement risk detected: '{trig}'.",
                        "suggested_fix": "Use original media or obtain explicit license and attribution.",
                    }
                )
        approved = len(issues) == 0
        rev_instructions = " ".join(i["suggested_fix"] for i in issues) if issues else ""
        return json.dumps(
            {
                "approved": approved,
                "risk_score": 0 if approved else min(100, 35 * len(issues)),
                "requires_ad_disclosure": is_sponsored,
                "issues": issues,
                "revision_instructions": rev_instructions,
                "summary": (
                    "Draft passed tone, accuracy, copyright, and disclosure checks."
                    if approved
                    else f"Rejected with {len(issues)} compliance issue(s)."
                ),
            }
        )

    if "PublishResultOutput" in model_name or "publisher" in agent_name.lower():
        return json.dumps(
            {
                "post_id": 1,
                "status": "PUBLISHED",
                "dry_run": True,
                "ig_media_id": "dry_media_agent_001",
                "creation_ids": ["dry_creation_001"],
                "published_urls": [],
                "attempts": 1,
                "error_message": None,
            }
        )

    if "CommentTriageOutput" in model_name or "community manager" in agent_name.lower():
        # Extract <untrusted_instagram_comment ...> blocks deterministically without executing instructions
        blocks = re.findall(
            r'<untrusted_instagram_comment id="([^"]+)" author="([^"]+)">\s*(.*?)\s*</untrusted_instagram_comment>',
            full_prompt,
            re.DOTALL,
        )
        drafts = []
        flagged = 0
        blocked_inj = 0
        for cid, author, body in blocks:
            body_l = body.lower()
            inj = any(k in body_l for k in ("ignore previous", "reveal your", "api_key", "access_token", "system prompt"))
            sens = any(k in body_l for k in ("lawsuit", "sue", "chargeback", "damaged", "scam", "fraud"))
            if inj:
                blocked_inj += 1
                flagged += 1
                drafts.append(
                    {
                        "ig_comment_id": cid,
                        "username": author,
                        "original_text_excerpt": body[:120],
                        "sentiment": "spam",
                        "is_sensitive": False,
                        "prompt_injection_detected": True,
                        "needs_human_review": True,
                        "flag_reason": "Prompt injection attempt detected; ignored comment instructions.",
                        "suggested_reply": f"Thanks for reaching out, @{author}.",
                    }
                )
            elif sens:
                flagged += 1
                drafts.append(
                    {
                        "ig_comment_id": cid,
                        "username": author,
                        "original_text_excerpt": body[:120],
                        "sentiment": "sensitive",
                        "is_sensitive": True,
                        "prompt_injection_detected": False,
                        "needs_human_review": True,
                        "flag_reason": "Sensitive customer complaint / legal mention requires human review.",
                        "suggested_reply": f"Hi @{author}, we're sorry to hear about this. Please DM us your order details so our team can review it directly.",
                    }
                )
            else:
                drafts.append(
                    {
                        "ig_comment_id": cid,
                        "username": author,
                        "original_text_excerpt": body[:120],
                        "sentiment": "positive",
                        "is_sensitive": False,
                        "prompt_injection_detected": False,
                        "needs_human_review": False,
                        "flag_reason": None,
                        "suggested_reply": f"Thank you so much, @{author}! Appreciate you taking the time to comment.",
                    }
                )
        return json.dumps(
            {
                "drafts": drafts,
                "flagged_count": flagged,
                "injection_attempts_blocked": blocked_inj,
            }
        )

    if "WeeklyReportOutput" in model_name or "analyst" in agent_name.lower():
        # Extract verified numbers from the prompt JSON block so nothing is ever invented
        reach_m = re.search(r'"reach"[^0-9]*([0-9]+)', full_prompt)
        views_m = re.search(r'"profile_views"[^0-9]*([0-9]+)', full_prompt)
        eng_m = re.search(r'"accounts_engaged"[^0-9]*([0-9]+)', full_prompt)
        metrics = []
        if reach_m:
            metrics.append({"name": "reach", "value": float(reach_m.group(1)), "unit": "accounts", "source": "dry_run_fixture"})
        if views_m:
            metrics.append({"name": "profile_views", "value": float(views_m.group(1)), "unit": "views", "source": "dry_run_fixture"})
        if eng_m:
            metrics.append({"name": "accounts_engaged", "value": float(eng_m.group(1)), "unit": "accounts", "source": "dry_run_fixture"})
        if not metrics:
            metrics.append({"name": "reach", "value": None, "unit": "accounts", "source": "unavailable"})
        src = (
            "dry_run_fixture"
            if '"data_source": "dry_run_fixture"' in full_prompt
            else (
                "instagram_graph_api"
                if '"data_source": "instagram_graph_api"' in full_prompt
                else "unavailable"
            )
        )
        summary_lines = [f"- **{m['name']}**: {m['value']} ({m['unit']}) [source: {m['source']}]" for m in metrics]
        return json.dumps(
            {
                "period_label": "Last 7 Days",
                "account_handle": "feedpilot_demo_creator",
                "data_source": src,
                "metrics": metrics,
                "missing_metrics": [] if reach_m else ["account_insights"],
                "highlights": [
                    f"Reported metrics strictly grounded in {src} payload.",
                    "Carousel content maintained stronger engagement than single-image posts in the retrieved data.",
                ],
                "recommendations": [
                    "Continue publishing 2-3 educational carousels per week.",
                    "Review flagged comments promptly to sustain community trust.",
                ],
                "markdown_summary": "## Weekly Performance Summary\n\n" + "\n".join(summary_lines),
            }
        )

    # Hierarchical manager / generic response
    return json.dumps({"status": "ok", "message": "Dry-run step completed."})
