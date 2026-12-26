"""Autonomous daily post creation & publishing workflow (zero advance review mode).

Generates a fresh AI image + captions + compliance check + hashtags for a curated
AI-agent topic (types, real-world deployments, and future trends) and publishes
immediately when Compliance Reviewer approves.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from config import get_settings
from flows.approve_publish_flow import run_approve_publish_flow
from flows.create_post_flow import run_create_post_flow
from models.db import PostRecord, get_session, init_db
from models.schemas import AspectRatio, PostBriefInput, PostStatus
from tools.runtime_context import get_runtime_config

DEFAULT_AUTOPILOT_TOPICS: tuple[str, ...] = (
    "5 Core Types of AI Agents (Simple Reflex, Model-Based, Goal-Based, Utility-Based, and Learning Agents), how they work today, and where they are heading",
    "How Autonomous AI Agents are transforming real-world software engineering, customer operations, and research in 2026 — plus what comes next",
    "Single-Agent vs Multi-Agent Systems: how specialized AI agent crews collaborate on planning, tool use, and verification in production",
    "The Future of AI Agents: persistent memory, guardrails, human-on-the-loop oversight, and everyday digital coworkers",
    "Goal-Based vs Utility-Based AI Agents explained simply with real-world examples in healthcare, logistics, and personal productivity",
    "Why Tool-Using AI Agents (APIs, browsers, databases) are replacing static chatbots across modern businesses",
    "Learning AI Agents in the real world: how feedback loops improve accuracy, safety, and reliability over time",
)


def pick_daily_topic(day_of_year: Optional[int] = None) -> str:
    """Deterministically pick a distinct daily AI-agent topic based on UTC day of year."""
    idx = (
        day_of_year
        if day_of_year is not None
        else datetime.now(timezone.utc).timetuple().tm_yday
    )
    return DEFAULT_AUTOPILOT_TOPICS[idx % len(DEFAULT_AUTOPILOT_TOPICS)]


def run_autonomous_post(
    topic: Optional[str] = None,
    aspect_ratio: AspectRatio = AspectRatio.STORY_REEL,
    watermark_text: Optional[str] = None,
    language: str = "English",
    post_format: str = "reel",
    also_share_to_story: bool = True,
) -> dict[str, Any]:
    """Create a post with AI visual/Reel + compliance check and auto-publish (and share Reel to Story)."""
    cfg = get_settings()
    init_db(cfg.database_url)
    rt = get_runtime_config()

    chosen_topic = (topic or "").strip() or pick_daily_topic()
    handle_mark = watermark_text or cfg.feedpilot_default_handle or None

    brief = PostBriefInput(
        topic=chosen_topic[:200],
        goal="educate audience with clear insights and earn saves",
        post_format=post_format,  # type: ignore[arg-type]
        aspect_ratio=aspect_ratio,
        watermark_text=handle_mark,
        language=language or rt.language or "English",
        also_share_to_story=also_share_to_story,
    )
    create_state = run_create_post_flow(brief)
    comp_ok = bool(create_state.compliance_review and create_state.compliance_review.approved)
    if create_state.post_id and not comp_ok:
        # Retry once with strictly neutral factual framing while reusing already-rendered Reel/media
        retry_brief = PostBriefInput(
            topic=chosen_topic[:200],
            goal="present calm, strictly factual, non-clickbait educational takeaways",
            post_format=post_format,  # type: ignore[arg-type]
            aspect_ratio=aspect_ratio,
            image_paths=list(create_state.processed_image_paths),
            watermark_text=handle_mark,
            language=language or rt.language or "English",
            also_share_to_story=also_share_to_story,
        )
        retry_state = run_create_post_flow(retry_brief)
        if retry_state.post_id and retry_state.compliance_review and retry_state.compliance_review.approved:
            create_state = retry_state
            comp_ok = True

    if not create_state.post_id:
        return {
            "status": "FAILED_CREATE",
            "topic": chosen_topic,
            "run_id": create_state.run_id,
        }

    if not comp_ok:
        return {
            "status": "BLOCKED_COMPLIANCE",
            "post_id": create_state.post_id,
            "topic": chosen_topic,
            "run_id": create_state.run_id,
            "compliance_summary": (
                create_state.compliance_review.summary
                if create_state.compliance_review
                else "Compliance did not approve."
            ),
        }

    with get_session(cfg.database_url) as session:
        rec = session.get(PostRecord, create_state.post_id)
        if rec is None:
            return {"status": "NOT_FOUND", "post_id": create_state.post_id}
        rec.human_approved = True
        rec.status = PostStatus.APPROVED.value
        rec.human_notes = "Auto-approved by Autopilot (compliance passed)"
        session.commit()

    pub_state = run_approve_publish_flow(create_state.post_id)
    res = pub_state.result.model_dump() if pub_state.result else {}
    return {
        "status": res.get("status", "UNKNOWN"),
        "post_id": create_state.post_id,
        "topic": chosen_topic,
        "run_id": pub_state.run_id,
        "ig_media_id": res.get("ig_media_id"),
        "story_media_id": res.get("story_media_id"),
        "story_error": res.get("story_error"),
        "published_urls": res.get("published_urls", []),
        "error_message": res.get("error_message"),
    }
