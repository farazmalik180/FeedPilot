"""Phase 1 unit tests: Pydantic schemas, SQLAlchemy persistence, Groq throttle/cache/429 retry."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import pytest
from pydantic import ValidationError

from config import Settings
from models.db import get_latest_brand_profile, init_db, list_traces, save_brand_profile, save_trace
from models.schemas import (
    AgentStepTrace,
    BrandProfileOutput,
    ContentCalendarItem,
    HashtagSetOutput,
)
from tools.llm_provider import (
    GroqCrewLLM,
    RateLimitThrottle,
    SQLiteResponseCache,
    call_with_backoff,
    estimate_cost_usd,
)


def _sample_brand_profile() -> BrandProfileOutput:
    return BrandProfileOutput(
        account_handle="@feedpilot_test",
        positioning_statement="Practical design workflows for solo founders.",
        voice_guidelines=["Direct and helpful", "Zero hype"],
        content_pillars=["Tutorials", "Workflows"],
        avoid_list=["spam"],
        seven_day_calendar=[
            ContentCalendarItem(
                day=d,
                pillar="Tutorials",
                post_format="single_image",
                topic=f"Topic {d}",
                hook_idea=f"Hook {d}",
                call_to_action="Save this",
            )
            for d in range(1, 8)
        ],
    )


def test_hashtag_schema_rejects_spam_and_spaces() -> None:
    with pytest.raises(ValidationError):
        HashtagSetOutput(
            niche_tags=["#design", "#workflow"],
            community_tags=["#creators", "#builders"],
            broad_tags=["#marketing"],
            combined_hashtags=["#design", "#workflow", "#creators", "#builders", "#follow4follow"],
            rationale="Testing spam rejection",
        )


def test_db_persistence_brand_profile_and_traces(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'test.db'}"
    init_db(db_url)
    profile = _sample_brand_profile()
    save_brand_profile(profile, niche="Design", database_url=db_url)
    loaded = get_latest_brand_profile(database_url=db_url)
    assert loaded is not None
    assert loaded.account_handle == "@feedpilot_test"
    assert len(loaded.seven_day_calendar) == 7

    save_trace(
        AgentStepTrace(
            run_id="run-1",
            flow_name="OnboardingFlow",
            agent_name="Brand Strategist",
            step_name="create_profile",
            model="groq/llama-3.3-70b-versatile",
            status="dry_run",
            prompt_tokens=100,
            completion_tokens=200,
            total_tokens=300,
            estimated_cost_usd=0.0002,
            latency_ms=12,
        ),
        database_url=db_url,
    )
    traces = list_traces(run_id="run-1", database_url=db_url)
    assert len(traces) == 1
    assert traces[0]["total_tokens"] == 300


def test_rate_limit_throttle_sleeps_when_called_too_fast() -> None:
    slept: list[float] = []
    throttle = RateLimitThrottle(rpm_limit=60)  # 1.0s min interval
    throttle.acquire(sleep_fn=slept.append)
    throttle.acquire(sleep_fn=slept.append)
    assert len(slept) == 1
    assert slept[0] > 0.0


def test_429_backoff_retries_and_succeeds() -> None:
    attempts = {"count": 0}
    sleeps: list[float] = []

    class FakeRateLimitError(Exception):
        status_code = 429

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise FakeRateLimitError("429 Too Many Requests")
        return "ok"

    result = call_with_backoff(flaky, max_retries=3, base_delay=0.1, sleep_fn=sleeps.append)
    assert result == "ok"
    assert attempts["count"] == 3
    assert len(sleeps) == 2


def test_llm_cache_and_mock_groq_call(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'feedpilot.db'}"
    cache_path = str(tmp_path / "cache.db")
    cfg = Settings(
        FEEDPILOT_DRY_RUN=True,
        GROQ_API_KEY="gsk_fake_test_key",
        GROQ_MODEL="groq/llama-3.3-70b-versatile",
        GROQ_CACHE_ENABLED=True,
        DATABASE_URL=db_url,
        LLM_CACHE_PATH=cache_path,
    )
    init_db(db_url)

    call_count = {"n": 0}

    def fake_completion(**kwargs):
        call_count["n"] += 1
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=50, completion_tokens=30),
            choices=[SimpleNamespace(message=SimpleNamespace(content="Hello from Groq mock"))],
        )

    llm = GroqCrewLLM(
        settings=cfg,
        throttle=RateLimitThrottle(rpm_limit=6000),
        cache=SQLiteResponseCache(cache_path),
        completion_fn=fake_completion,
    )
    out1 = llm.call("Draft a welcome note")
    out2 = llm.call("Draft a welcome note")
    assert out1 == "Hello from Groq mock"
    assert out2 == "Hello from Groq mock"
    assert call_count["n"] == 1  # second call served from SQLite cache
    assert estimate_cost_usd("groq/llama-3.3-70b-versatile", 1000, 1000) > 0


def test_llm_dry_run_without_api_key(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'feedpilot.db'}"
    cfg = Settings(
        FEEDPILOT_DRY_RUN=True,
        GROQ_API_KEY="",
        DATABASE_URL=db_url,
        LLM_CACHE_PATH=str(tmp_path / "cache.db"),
    )
    init_db(db_url)
    llm = GroqCrewLLM(settings=cfg)
    result = llm.call(
        "Build a brand profile for @demo_maker",
        response_model=BrandProfileOutput,
    )
    assert isinstance(result, BrandProfileOutput)
    assert result.account_handle == "@demo_maker"


def test_llm_auto_heals_deprecated_model(tmp_path: Path, monkeypatch) -> None:
    db_url = f"sqlite:///{tmp_path / 'heal.db'}"
    cache_path = str(tmp_path / "heal_cache.db")
    cfg = Settings(
        FEEDPILOT_DRY_RUN=False,
        GROQ_API_KEY="gsk_fake_test_key",
        GROQ_MODEL="groq/llama-3.3-70b-versatile",
        GROQ_CACHE_ENABLED=True,
        DATABASE_URL=db_url,
        LLM_CACHE_PATH=cache_path,
    )
    init_db(db_url)

    class FakeNotFound(Exception):
        status_code = 404

    seen_models: list[str] = []

    def fake_completion(**kwargs):
        seen_models.append(kwargs["model"])
        if kwargs["model"] == "groq/llama-3.3-70b-versatile":
            raise FakeNotFound("The model llama-3.3-70b-versatile does not exist or you do not have access to it.")
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10),
            choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered via active model"))],
        )

    monkeypatch.setattr(
        "httpx.get",
        lambda *a, **kw: SimpleNamespace(
            status_code=200,
            json=lambda: {"data": [{"id": "whisper-large-v3"}, {"id": "openai/gpt-oss-120b"}]},
        ),
    )

    llm = GroqCrewLLM(
        settings=cfg,
        throttle=RateLimitThrottle(rpm_limit=6000),
        cache=SQLiteResponseCache(cache_path),
        completion_fn=fake_completion,
    )
    out = llm.call("Say hello")
    assert out == "Recovered via active model"
    assert seen_models == ["groq/llama-3.3-70b-versatile", "groq/openai/gpt-oss-120b"]


def test_llm_strips_crewai_cache_breakpoint_for_groq(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'cb.db'}"
    cache_path = str(tmp_path / "cb_cache.db")
    cfg = Settings(
        FEEDPILOT_DRY_RUN=False,
        GROQ_API_KEY="gsk_fake_test_key",
        GROQ_MODEL="groq/openai/gpt-oss-120b",
        GROQ_CACHE_ENABLED=False,
        DATABASE_URL=db_url,
        LLM_CACHE_PATH=cache_path,
    )
    init_db(db_url)

    captured: list[dict] = []

    def fake_completion(**kwargs):
        captured.extend(kwargs["messages"])
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10),
            choices=[SimpleNamespace(message=SimpleNamespace(content="Clean messages"))],
        )

    llm = GroqCrewLLM(
        settings=cfg,
        throttle=RateLimitThrottle(rpm_limit=6000),
        cache=SQLiteResponseCache(cache_path),
        completion_fn=fake_completion,
    )
    out = llm.call(
        [
            {"role": "system", "content": "You are an agent", "cache_breakpoint": True},
            {
                "role": "user",
                "content": [{"type": "text", "text": "Go", "cache_control": {"type": "ephemeral"}}],
                "cache_breakpoint": True,
            },
        ]
    )
    assert out == "Clean messages"
    assert all("cache_breakpoint" not in m for m in captured)
    assert "cache_control" not in captured[1]["content"][0]
