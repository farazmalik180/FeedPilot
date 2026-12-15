"""One-command DRY-RUN demo exercising all 5 FeedPilot CrewAI Flows end-to-end."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("FEEDPILOT_DRY_RUN", "true")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from config import get_settings
from flows.approve_publish_flow import run_approve_publish_flow
from flows.create_post_flow import run_create_post_flow
from flows.engage_flow import run_engage_flow
from flows.onboarding_flow import run_onboarding_flow
from flows.weekly_report_flow import run_weekly_report_flow
from models.db import PostRecord, get_session, init_db, list_traces
from models.schemas import AspectRatio, BrandProfileInput, PostBriefInput, PostStatus
from tools.visual_engine import create_sample_image


def main() -> None:
    cfg = get_settings()
    init_db(cfg.database_url)
    print(f"=== FeedPilot One-Command Dry-Run Demo (dry_run={cfg.feedpilot_dry_run}) ===")

    # 1. OnboardingFlow
    print("\n[1/5] Running OnboardingFlow (Brand Strategist)...")
    onboard = run_onboarding_flow(
        BrandProfileInput(
            account_handle="@feedpilot_demo",
            niche="AI Engineering & Productivity Systems",
            target_audience="Indie builders and software engineers",
            tone_keywords=["clear", "practical", "honest"],
            goals=["grow saves", "build community trust"],
        )
    )
    assert onboard.brand_profile is not None
    print(f"  -> Positioning: {onboard.brand_profile.positioning_statement}")
    print(f"  -> Generated {len(onboard.brand_profile.seven_day_calendar)}-day content calendar.")

    # 2. CreatePostFlow
    print("\n[2/5] Running CreatePostFlow (Caption Writer <-> Compliance Reviewer + Hashtags + Pillow Visual Editor)...")
    sample_img = create_sample_image(
        str(Path(cfg.local_media_dir) / "demo_source.jpg"),
        title="CrewAI Multi-Agent Flows",
        subtitle="Dry-Run End-to-End Demo",
    )
    created = run_create_post_flow(
        PostBriefInput(
            topic="5 engineering lessons from building CrewAI Flows",
            goal="educate and earn saves",
            post_format="single_image",
            is_sponsored=True,
            sponsored_partner="DevToolsCo",
            image_paths=[sample_img],
            aspect_ratio=AspectRatio.PORTRAIT,
            overlay_text="5 CrewAI Flow Lessons",
            watermark_text="@feedpilot_demo",
        )
    )
    assert created.post_id is not None
    print(
        f"  -> Staged Post #{created.post_id} | Compliance Approved={created.compliance_review.approved if created.compliance_review else None} "
        f"| Revisions={created.revision_count}"
    )

    # 3. ApprovePublishFlow (HITL Gate Check + Explicit Approval + Publish)
    print("\n[3/5] Running ApprovePublishFlow (verifying HITL block -> approve -> publish)...")
    blocked = run_approve_publish_flow(created.post_id)
    print(f"  -> Pre-approval publish attempt blocked: {blocked.result.error_message if blocked.result else ''}")

    with get_session(cfg.database_url) as session:
        rec = session.get(PostRecord, created.post_id)
        assert rec is not None
        rec.human_approved = True
        rec.status = PostStatus.APPROVED.value
        session.commit()

    published = run_approve_publish_flow(created.post_id)
    assert published.result is not None
    print(f"  -> Published! Status={published.result.status.value} | IG Media ID={published.result.ig_media_id}")

    # 4. EngageFlow
    print("\n[4/5] Running EngageFlow (untrusted comment sanitization + Community Manager triage)...")
    engage = run_engage_flow()
    assert engage.triage is not None
    print(
        f"  -> Drafted {len(engage.triage.drafts)} replies | Flagged for review={engage.triage.flagged_count} "
        f"| Prompt injections blocked={engage.triage.injection_attempts_blocked}"
    )

    # 5. WeeklyReportFlow
    print("\n[5/5] Running WeeklyReportFlow (Analyst grounded insights)...")
    report = run_weekly_report_flow("Demo Week")
    assert report.report is not None
    print(f"  -> Report source={report.report.data_source} | Metrics={len(report.report.metrics)}")

    traces = list_traces(limit=200, database_url=cfg.database_url)
    total_tokens = sum(t["total_tokens"] for t in traces)
    total_cost = sum(t["estimated_cost_usd"] for t in traces)
    print(f"\n=== Demo Complete | Logged {len(traces)} trace steps | Tokens={total_tokens} | Est. Cost=${total_cost:.6f} ===")


if __name__ == "__main__":
    main()
