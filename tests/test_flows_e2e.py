"""Phase 4 end-to-end dry-run tests for all five CrewAI Flows."""

from __future__ import annotations

from pathlib import Path
import pytest

from config import get_settings
from flows.approve_publish_flow import run_approve_publish_flow
from flows.create_post_flow import MAX_COMPLIANCE_REVISIONS, run_create_post_flow
from flows.engage_flow import run_engage_flow
from flows.onboarding_flow import run_onboarding_flow
from flows.weekly_report_flow import run_weekly_report_flow
from models.db import PostRecord, get_session, init_db, list_traces
from models.schemas import (
    AspectRatio,
    BrandProfileInput,
    PostBriefInput,
    PostStatus,
)
from tools.visual_engine import create_sample_image


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch):
    """Point FeedPilot Settings at a fresh temporary SQLite DB and media folder."""
    db_file = tmp_path / "e2e.db"
    cache_file = tmp_path / "llm_cache.db"
    media_dir = tmp_path / "media"
    monkeypatch.setenv("FEEDPILOT_DRY_RUN", "true")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("LLM_CACHE_PATH", str(cache_file))
    monkeypatch.setenv("LOCAL_MEDIA_DIR", str(media_dir))
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://demo.ngrok.io")
    get_settings.cache_clear()
    init_db(f"sqlite:///{db_file}")
    yield tmp_path
    get_settings.cache_clear()


def test_all_five_flows_end_to_end_dry_run(isolated_env: Path) -> None:
    # 1. OnboardingFlow
    onboard_state = run_onboarding_flow(
        BrandProfileInput(
            account_handle="@feedpilot_dev",
            niche="AI engineering & visual workflows",
            target_audience="Solo builders and creators",
            tone_keywords=["clear", "practical", "honest"],
        )
    )
    assert onboard_state.brand_profile is not None
    assert onboard_state.brand_profile.account_handle == "@feedpilot_dev"
    assert len(onboard_state.brand_profile.seven_day_calendar) == 7

    # 2. CreatePostFlow (carousel + overlay + watermark)
    img1 = create_sample_image(str(isolated_env / "s1.jpg"), title="Slide 1")
    img2 = create_sample_image(str(isolated_env / "s2.jpg"), title="Slide 2")
    create_state = run_create_post_flow(
        PostBriefInput(
            topic="How we structure multi-agent CrewAI Flows",
            goal="educate and earn saves",
            post_format="carousel",
            is_sponsored=False,
            image_paths=[img1, img2],
            aspect_ratio=AspectRatio.PORTRAIT,
            overlay_text="CrewAI Flows Guide",
            watermark_text="@feedpilot_dev",
        )
    )
    assert create_state.post_id is not None
    assert create_state.caption_set is not None
    assert len(create_state.caption_set.variants) == 3
    assert create_state.compliance_review is not None
    assert create_state.compliance_review.approved is True
    assert create_state.hashtag_set is not None
    assert len(create_state.processed_image_paths) == 2

    # 3. ApprovePublishFlow — MUST BLOCK before explicit human approval
    blocked_state = run_approve_publish_flow(create_state.post_id)
    assert blocked_state.result is not None
    assert blocked_state.result.status == PostStatus.FAILED
    assert "Human approval required" in (blocked_state.result.error_message or "")

    # Grant explicit human approval in DB, then publish
    cfg = get_settings()
    with get_session(cfg.database_url) as session:
        rec = session.get(PostRecord, create_state.post_id)
        assert rec is not None
        assert rec.human_approved is False
        rec.human_approved = True
        rec.status = PostStatus.APPROVED.value
        session.commit()

    pub_state = run_approve_publish_flow(create_state.post_id)
    assert pub_state.result is not None
    assert pub_state.result.status == PostStatus.PUBLISHED
    assert pub_state.result.dry_run is True
    assert pub_state.result.ig_media_id is not None
    assert len(pub_state.result.published_urls) == 2

    # 4. EngageFlow — untrusted comments, prompt injection blocked & sensitive flagged
    engage_state = run_engage_flow()
    assert engage_state.triage is not None
    assert len(engage_state.triage.drafts) == 4
    assert engage_state.triage.injection_attempts_blocked >= 1
    assert engage_state.triage.flagged_count >= 2

    # 5. WeeklyReportFlow — strictly grounded in dry_run_fixture metrics
    report_state = run_weekly_report_flow("Demo Week")
    assert report_state.report is not None
    assert report_state.report.data_source == "dry_run_fixture"
    metric_map = {m.name: m.value for m in report_state.report.metrics}
    assert metric_map["reach"] == 4820.0
    assert metric_map["profile_views"] == 312.0

    # Verify telemetry traces were saved across flows
    traces = list_traces(limit=50, database_url=cfg.database_url)
    assert len(traces) >= 5


def test_compliance_revise_loop_caps_at_two_iterations(isolated_env: Path) -> None:
    # Topic containing an unverified absolute guarantee triggers Compliance Reviewer rejection
    # and exercises the bounded Caption Writer <-> Compliance Reviewer revise loop (max 2).
    state = run_create_post_flow(
        PostBriefInput(
            topic="100% guaranteed instant millionaire blueprint",
            goal="engagement",
            post_format="single_image",
        )
    )
    assert state.revision_count == MAX_COMPLIANCE_REVISIONS
    assert state.compliance_review is not None
    assert state.compliance_review.approved is False
    assert state.post_id is not None
    cfg = get_settings()
    with get_session(cfg.database_url) as session:
        rec = session.get(PostRecord, state.post_id)
        assert rec is not None
        assert rec.status == PostStatus.REVISION_REQUESTED.value
        assert rec.human_approved is False
