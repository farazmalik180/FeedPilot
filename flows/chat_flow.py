"""Flow 6: ChatCopilotFlow — natural-language CrewAI router dispatching to FeedPilot pipelines."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Optional
from crewai.flow.flow import Flow, listen, router, start
from pydantic import BaseModel, Field
from sqlalchemy import select

from config import get_settings
from flows.approve_publish_flow import run_approve_publish_flow
from flows.create_post_flow import run_create_post_flow
from flows.engage_flow import run_engage_flow
from flows.onboarding_flow import run_onboarding_flow
from flows.weekly_report_flow import run_weekly_report_flow
from models.db import (
    PostRecord,
    append_chat_message,
    get_latest_brand_profile,
    get_session,
    get_workspace_settings,
    list_weekly_reports,
    upsert_workspace_settings,
)
from models.schemas import (
    AspectRatio,
    BrandProfileInput,
    ChatIntentClassification,
    ChatRequest,
    ChatTurnResponse,
    PostBriefInput,
    PostStatus,
    normalize_instagram_handle,
)
from tools.llm_provider import get_llm, reset_trace_context, set_trace_context
from tools.runtime_context import get_runtime_config


class ChatCopilotState(BaseModel):
    """Typed Pydantic state for ChatCopilotFlow."""

    run_id: str = Field(default_factory=lambda: f"chat_{uuid.uuid4().hex[:10]}")
    request: ChatRequest
    classification: Optional[ChatIntentClassification] = None
    response: Optional[ChatTurnResponse] = None


def _has_creation_intent(msg: str) -> bool:
    """Return True when the user's message asks to create/draft new content or generate an image."""
    return bool(
        re.search(
            r"\b(draft|write|create|generate|make|prepare|draw|render|design|carousel|feed\s*post|image|picture|photo|illustration|visual)\b",
            msg,
            re.IGNORECASE,
        )
    )


def _heuristic_classify(
    msg: str,
    ws_settings: dict[str, Any],
    brand_profile: Any,
    post_count: int,
    default_aspect: AspectRatio,
    sponsored_override: Optional[bool],
) -> ChatIntentClassification:
    """Deterministic intent & entity extractor used in zero-key dry-run mode."""
    lower = msg.lower()
    handle_m = re.search(r"@([A-Za-z0-9._]{1,30})", msg)
    handle = f"@{handle_m.group(1)}" if handle_m else (ws_settings.get("account_handle") or "@creator_demo")

    # Never auto-publish via chat prompt unless the message is asking to draft/create first
    if re.search(r"\b(publish|post\s+it|send\s+reply|send\s+all\s+replies|go\s+live\s+now)\b", lower) and not _has_creation_intent(msg):
        return ChatIntentClassification(
            intent="publish_blocked_hitl",
            account_handle=handle,
            assistant_reply=(
                "For account safety, FeedPilot never publishes posts or sends comment replies from a chat message alone. "
                "Please review the staged card below (or in Approval & publish) and click **Approve** and **Publish** explicitly."
            ),
        )

    if re.search(r"\b(comment|comments|reply|replies|triage|inbox|dm|mention)\b", lower):
        return ChatIntentClassification(
            intent="engage_comments",
            account_handle=handle,
            assistant_reply="Fetching and sanitizing recent comments with prompt-injection screening.",
        )

    if re.search(r"\b(report|analytics|insights|metrics|performance|weekly|reach|impressions)\b", lower):
        return ChatIntentClassification(
            intent="weekly_report",
            account_handle=handle,
            assistant_reply="Pulling verified Instagram Insights for your weekly performance summary.",
        )

    if re.search(r"\b(onboard|brand\s+profile|calendar|content\s+plan|strategy|pillar|7-day|7\s+day)\b", lower):
        niche = ws_settings.get("niche") or "Creator & digital workflows"
        in_m = re.search(r"\b(?:for|in|about)\s+([A-Za-z0-9 &,-]{4,60})", msg, re.IGNORECASE)
        if in_m and not in_m.group(1).strip().startswith("@"):
            niche = in_m.group(1).strip(" .,")
        return ChatIntentClassification(
            intent="onboarding",
            account_handle=handle,
            niche=niche,
            assistant_reply=f"Building a tailored brand profile and 7-day calendar for {handle} in {niche}.",
        )

    if re.search(r"\b(draft|write|create|make|generate|post|carousel|caption|reel|animation|animated|video|motion|image|photo)\b", lower):
        if re.search(r"\b(reel|animation|animated|video|motion)\b", lower):
            fmt = "reel"
        elif "carousel" in lower:
            fmt = "carousel"
        else:
            fmt = "single_image"
        sponsored = (
            sponsored_override
            if sponsored_override is not None
            else bool(re.search(r"\b(sponsor|sponsored|#ad|paid\s+partnership)\b", lower))
        )
        cleaned_topic = re.sub(
            r"^(please\s+)?(can you\s+)?(draft|write|create|make|generate)\s+(a|an)?\s*(sponsored\s+)?(instagram\s+)?(carousel|post|caption)?\s*(about|on|for)?\s*",
            "",
            msg.strip(),
            flags=re.IGNORECASE,
        ).strip()
        topic = cleaned_topic if len(cleaned_topic) >= 3 else msg.strip()
        return ChatIntentClassification(
            intent="create_post",
            account_handle=handle,
            topic=topic[:200],
            post_format=fmt,
            is_sponsored=sponsored,
            assistant_reply=f"Drafting a {fmt.replace('_', ' ')} for {handle} and running Compliance Review.",
        )

    # Otherwise strategy Q&A grounded in workspace state
    profile_note = (
        f"Your active brand profile for {brand_profile.account_handle} focuses on: "
        f"{', '.join(brand_profile.content_pillars)}."
        if brand_profile
        else f"No brand calendar is set yet for {handle}. Ask me to 'plan a 7-day calendar' to generate one!"
    )
    return ChatIntentClassification(
        intent="strategy_qa",
        account_handle=handle,
        assistant_reply=(
            f"{profile_note} You currently have {post_count} staged/published post(s) in this workspace. "
            "You can ask me to plan your 7-day calendar, draft a single post or carousel, triage comments, "
            "or generate a weekly insights report."
        ),
    )


class ChatCopilotFlow(Flow[ChatCopilotState]):
    """CrewAI Flow routing natural user chat into specialized FeedPilot workflows."""

    @start()
    def classify_and_log_user_turn(self) -> ChatIntentClassification:
        """Persist user turn and classify intent using Groq LLM (or dry-run classifier)."""
        cfg = get_settings()
        rt = get_runtime_config()
        ws_settings = get_workspace_settings(cfg.database_url, rt.workspace_id)
        brand_profile = get_latest_brand_profile(cfg.database_url, rt.workspace_id)
        with get_session(cfg.database_url) as session:
            post_count = len(
                session.scalars(
                    select(PostRecord.id).where(PostRecord.workspace_id == rt.workspace_id)
                ).all()
            )

        append_chat_message(
            role="user",
            content=self.state.request.message,
            database_url=cfg.database_url,
            workspace_id=rt.workspace_id,
        )

        active_key = rt.groq_api_key or cfg.groq_api_key
        if not active_key:
            cls = _heuristic_classify(
                self.state.request.message,
                ws_settings,
                brand_profile,
                post_count,
                self.state.request.aspect_ratio,
                self.state.request.is_sponsored,
            )
            self.state.classification = cls
            return cls

        token = set_trace_context(self.state.run_id, "ChatCopilotFlow")
        try:
            llm = get_llm(temperature=0.1)
            handle = ws_settings.get("account_handle") or "@creator_demo"
            niche = ws_settings.get("niche") or "Creator & digital workflows"
            lang = rt.language or ws_settings.get("language") or "English"
            prompt = (
                "You are FeedPilot Copilot's intent router. Classify the user's message into one intent:\n"
                "- 'onboarding': user wants a brand profile, niche strategy, or 7-day calendar.\n"
                "- 'create_post': user wants to create, draft, make, write, or generate a new post, feed post, caption, carousel, "
                "animated reel/video, or uploaded image post — EVEN IF they also mention 'publish' or 'post it on my feed'. "
                "Set post_format='reel' if they ask for a reel, video, or animation; 'carousel' for multi-slide; else 'single_image'. "
                "FeedPilot creates the draft and stages it on the HITL approval card.\n"
                "- 'engage_comments': user wants to fetch, check, or draft replies to Instagram comments.\n"
                "- 'weekly_report': user wants Instagram analytics, insights, or a weekly summary.\n"
                "- 'publish_blocked_hitl': ONLY when the user wants to publish an ALREADY-STAGED post or send queued replies "
                "immediately without creating new content.\n"
                "- 'strategy_qa': general question about FeedPilot, brand voice, or status.\n\n"
                f"Workspace Context: handle={handle}, niche={niche}, language={lang}, "
                f"has_brand_profile={brand_profile is not None}, existing_posts={post_count}, "
                f"uploaded_images={len(self.state.request.image_paths)}.\n"
                f"User Message: {self.state.request.message}\n\n"
                f"Write assistant_reply concisely in {lang}."
            )
            parsed = llm.call(prompt, response_model=ChatIntentClassification)
            if isinstance(parsed, ChatIntentClassification):
                if self.state.request.is_sponsored is not None:
                    parsed.is_sponsored = self.state.request.is_sponsored
                # Deterministic guard: never drop a create-and-publish request into publish_blocked_hitl
                if (
                    _has_creation_intent(self.state.request.message)
                    or len(self.state.request.image_paths) > 0
                ) and parsed.intent in ("publish_blocked_hitl", "strategy_qa"):
                    fallback_cls = _heuristic_classify(
                        self.state.request.message,
                        ws_settings,
                        brand_profile,
                        post_count,
                        self.state.request.aspect_ratio,
                        self.state.request.is_sponsored,
                    )
                    parsed.intent = "create_post"
                    if not parsed.topic:
                        parsed.topic = fallback_cls.topic
                    if not parsed.post_format:
                        parsed.post_format = fallback_cls.post_format
                cls = parsed
            else:
                cls = _heuristic_classify(
                    self.state.request.message,
                    ws_settings,
                    brand_profile,
                    post_count,
                    self.state.request.aspect_ratio,
                    self.state.request.is_sponsored,
                )
            self.state.classification = cls
            return cls
        finally:
            reset_trace_context(token)

    @router(classify_and_log_user_turn)
    def route_intent(self) -> str:
        """Route to the matching CrewAI Flow."""
        assert self.state.classification is not None
        return self.state.classification.intent

    @listen("onboarding")
    def handle_onboarding(self) -> ChatTurnResponse:
        """Execute OnboardingFlow and persist the extracted @handle."""
        cfg = get_settings()
        rt = get_runtime_config()
        cls = self.state.classification
        assert cls is not None
        ws_settings = get_workspace_settings(cfg.database_url, rt.workspace_id)
        lang = rt.language or ws_settings.get("language") or "English"
        raw_handle = cls.account_handle or ws_settings.get("account_handle") or "@creator_demo"
        try:
            handle = normalize_instagram_handle(raw_handle)
        except ValueError:
            handle = "@creator_demo"
        niche = cls.niche or ws_settings.get("niche") or "Creator & digital workflows"

        upsert_workspace_settings(
            account_handle=handle,
            niche=niche,
            language=lang,
            database_url=cfg.database_url,
            workspace_id=rt.workspace_id,
        )
        state = run_onboarding_flow(
            BrandProfileInput(
                account_handle=handle,
                niche=niche,
                target_audience="Engaged followers and builders",
                language=lang,
            )
        )
        profile_dict = state.brand_profile.model_dump() if state.brand_profile else None
        reply = (
            f"Created a brand profile and 7-day content calendar for **{handle}** (`{niche}`)."
            if not state.brand_profile
            else f"Created brand positioning and a 7-day calendar for **{handle}** across pillars: "
            f"{', '.join(state.brand_profile.content_pillars)}."
        )
        out = ChatTurnResponse(
            run_id=state.run_id,
            intent="onboarding",
            assistant_reply=reply,
            brand_profile=profile_dict,
        )
        self.state.response = out
        append_chat_message(
            role="assistant",
            content=reply,
            intent="onboarding",
            metadata={"run_id": state.run_id, "account_handle": handle},
            database_url=cfg.database_url,
            workspace_id=rt.workspace_id,
        )
        return out

    @listen("create_post")
    def handle_create_post(self) -> ChatTurnResponse:
        """Execute CreatePostFlow and return a HITL approval card."""
        cfg = get_settings()
        rt = get_runtime_config()
        cls = self.state.classification
        assert cls is not None
        ws_settings = get_workspace_settings(cfg.database_url, rt.workspace_id)
        lang = rt.language or ws_settings.get("language") or "English"
        handle = ws_settings.get("account_handle") or cls.account_handle or ""

        eff_aspect = (
            AspectRatio.STORY_REEL
            if cls.post_format == "reel"
            else self.state.request.aspect_ratio
        )
        combined_text = f"{self.state.request.message} {cls.topic or ''}".lower()
        infographic_trigger = bool(
            re.search(
                r"\b(infographic|diagram|saas|what\s+is|what\s+are|what\s+exactly\s+is|explain|"
                r"connected\s+nodes|workflow\s+automation|architecture|comparison|cheat\s*sheet|"
                r"swipe\s+to\s+learn|light\s+saas)\b",
                combined_text,
            )
        )
        eff_visual_style = (
            "infographic"
            if (cls.post_format in ("single_image", "carousel") and infographic_trigger and not self.state.request.image_paths)
            else "auto"
        )
        brief = PostBriefInput(
            topic=cls.topic or self.state.request.message[:180],
            goal=cls.goal,
            post_format=cls.post_format,
            is_sponsored=cls.is_sponsored,
            sponsored_partner=cls.sponsored_partner,
            image_paths=self.state.request.image_paths,
            aspect_ratio=eff_aspect,
            overlay_text=cls.overlay_text,
            watermark_text=handle or None,
            language=lang,
            visual_style=eff_visual_style,
        )
        state = run_create_post_flow(brief)
        post_dict: Optional[dict[str, Any]] = None
        if state.post_id:
            with get_session(cfg.database_url) as session:
                rec = session.get(PostRecord, state.post_id)
                if rec:
                    post_dict = {
                        "id": rec.id,
                        "topic": rec.topic,
                        "post_format": rec.post_format,
                        "status": rec.status,
                        "captions": json.loads(rec.captions_json or "{}"),
                        "selected_variant_index": rec.selected_variant_index,
                        "selected_caption": rec.selected_caption,
                        "hashtags": json.loads(rec.hashtags_json or "[]"),
                        "image_paths": json.loads(rec.image_paths_json or "[]"),
                        "alt_texts": json.loads(rec.alt_texts_json or "[]"),
                        "compliance": json.loads(rec.compliance_json or "{}"),
                        "revision_count": rec.revision_count,
                        "human_approved": rec.human_approved,
                        "also_share_to_story": getattr(rec, "also_share_to_story", True),
                        "ig_media_id": rec.ig_media_id,
                        "story_media_id": getattr(rec, "story_media_id", None),
                        "story_error": getattr(rec, "story_error", None),
                    }

        comp_ok = bool(state.compliance_review and state.compliance_review.approved)
        gen_tag = next((op for op in state.operations_applied if op.startswith("image_gen:")), "")
        if "reel_animation:9x16_mp4" in state.operations_applied:
            visual_note = "an animated 9:16 AI Reel (.mp4)"
        elif "visual_style:infographic" in state.operations_applied:
            visual_note = "a SaaS-style infographic card"
        elif gen_tag in ("image_gen:hf_flux_schnell", "image_gen:pollinations_free"):
            visual_note = "an AI-generated image"
        else:
            visual_note = "Pillow-processed visual(s)"

        publish_dict: Optional[dict[str, Any]] = None
        requires_hitl = True
        if self.state.request.auto_publish and state.post_id:
            if comp_ok:
                with get_session(cfg.database_url) as session:
                    rec = session.get(PostRecord, state.post_id)
                    if rec:
                        rec.human_approved = True
                        rec.status = PostStatus.APPROVED.value
                        rec.human_notes = "Auto-approved via Copilot auto-publish"
                        session.commit()
                pub_state = run_approve_publish_flow(state.post_id)
                publish_dict = pub_state.result.model_dump() if pub_state.result else None
                with get_session(cfg.database_url) as session:
                    rec = session.get(PostRecord, state.post_id)
                    if rec and post_dict is not None:
                        post_dict["status"] = rec.status
                        post_dict["human_approved"] = rec.human_approved
                        post_dict["ig_media_id"] = rec.ig_media_id
                        post_dict["story_media_id"] = getattr(rec, "story_media_id", None)
                        post_dict["story_error"] = getattr(rec, "story_error", None)
                        post_dict["public_urls"] = json.loads(rec.public_urls_json or "[]")
                        post_dict["publish_error"] = rec.publish_error
                if publish_dict and str(publish_dict.get("status")) in ("PUBLISHED", "PostStatus.PUBLISHED"):
                    requires_hitl = False
                    story_note = (
                        f" and shared to Story (Story ID: `{publish_dict.get('story_media_id')}`)"
                        if publish_dict.get("story_media_id")
                        else ""
                    )
                    reply = (
                        f"Created **Post #{state.post_id}** ({brief.post_format}) with {visual_note}, "
                        f"passed Compliance Review, and **published live** "
                        f"(IG Media ID: `{publish_dict.get('ig_media_id')}`{story_note})."
                    )
                else:
                    err_msg = (publish_dict or {}).get("error_message") or "Publish did not complete"
                    reply = (
                        f"Created **Post #{state.post_id}** and passed Compliance Review, but publishing failed: "
                        f"{err_msg}. Review the card on the right."
                    )
            else:
                reply = (
                    f"Staged **Post #{state.post_id}** with {visual_note}, but auto-publish was held because "
                    f"Compliance Reviewer did not approve (revisions: {state.revision_count}). Review on the right."
                )
        else:
            reply = (
                f"Staged **Post #{state.post_id}** ({brief.post_format}) with 3 caption variants, "
                f"hashtags, and {visual_note}. Compliance status: "
                f"**{'Passed' if comp_ok else 'Flagged for revision'}** "
                f"(revisions: {state.revision_count}). Review and approve on the right before publishing."
            )

        out = ChatTurnResponse(
            run_id=state.run_id,
            intent="create_post",
            assistant_reply=reply,
            requires_hitl_approval=requires_hitl,
            post=post_dict,
            publish_result=publish_dict,
        )
        self.state.response = out
        append_chat_message(
            role="assistant",
            content=reply,
            intent="create_post",
            metadata={
                "run_id": state.run_id,
                "post_id": state.post_id,
                "image_paths": post_dict.get("image_paths", []) if post_dict else [],
            },
            database_url=cfg.database_url,
            workspace_id=rt.workspace_id,
        )
        return out

    @listen("engage_comments")
    def handle_engage(self) -> ChatTurnResponse:
        """Execute EngageFlow with untrusted-comment sanitization and HITL flags."""
        cfg = get_settings()
        rt = get_runtime_config()
        state = run_engage_flow()
        total = len(state.triage.drafts) if state.triage else 0
        flagged = state.triage.flagged_count if state.triage else 0
        blocked = state.triage.injection_attempts_blocked if state.triage else 0
        reply = (
            f"Triaged **{total}** comment(s) with untrusted-input isolation: "
            f"**{flagged}** flagged for human review and **{blocked}** prompt-injection attempt(s) blocked. "
            "Open the **Comments** tab to approve or ignore replies."
        )
        out = ChatTurnResponse(
            run_id=state.run_id,
            intent="engage_comments",
            assistant_reply=reply,
            requires_hitl_approval=True,
            comments_triaged=total,
            flagged_comments=flagged,
        )
        self.state.response = out
        append_chat_message(
            role="assistant",
            content=reply,
            intent="engage_comments",
            metadata={"run_id": state.run_id, "flagged": flagged, "blocked": blocked},
            database_url=cfg.database_url,
            workspace_id=rt.workspace_id,
        )
        return out

    @listen("weekly_report")
    def handle_weekly_report(self) -> ChatTurnResponse:
        """Execute WeeklyReportFlow grounded strictly in verified metrics."""
        cfg = get_settings()
        rt = get_runtime_config()
        state = run_weekly_report_flow("Last 7 Days")
        report_dict = state.report.model_dump() if state.report else None
        reply = (
            state.report.markdown_summary
            if state.report
            else "Weekly insights are currently unavailable."
        )
        out = ChatTurnResponse(
            run_id=state.run_id,
            intent="weekly_report",
            assistant_reply=reply,
            report=report_dict,
        )
        self.state.response = out
        append_chat_message(
            role="assistant",
            content=reply,
            intent="weekly_report",
            metadata={"run_id": state.run_id},
            database_url=cfg.database_url,
            workspace_id=rt.workspace_id,
        )
        return out

    @listen("publish_blocked_hitl")
    def handle_publish_blocked(self) -> ChatTurnResponse:
        """Enforce HITL safety rule: never publish autonomously from chat text."""
        cfg = get_settings()
        rt = get_runtime_config()
        with get_session(cfg.database_url) as session:
            post_count = len(
                session.scalars(
                    select(PostRecord.id).where(PostRecord.workspace_id == rt.workspace_id)
                ).all()
            )
        if post_count == 0:
            reply = (
                "No post is staged in this workspace yet. Ask me to **draft a post** (e.g., "
                "`Draft a post about AI agents`), then click **Approve post** and **Publish approved post** "
                "on the approval card."
            )
        else:
            reply = (
                f"For account safety, FeedPilot cannot publish directly from chat text alone. "
                f"You have **{post_count}** post(s) in **Live workspace & approval card** (or the "
                "**Approval & publish** tab) — click **Approve post** and **Publish approved post** there."
            )
        out = ChatTurnResponse(
            run_id=self.state.run_id,
            intent="publish_blocked_hitl",
            assistant_reply=reply,
            requires_hitl_approval=True,
        )
        self.state.response = out
        append_chat_message(
            role="assistant",
            content=reply,
            intent="publish_blocked_hitl",
            database_url=cfg.database_url,
            workspace_id=rt.workspace_id,
        )
        return out

    @listen("strategy_qa")
    def handle_strategy_qa(self) -> ChatTurnResponse:
        """Answer general strategy or workspace status questions."""
        cfg = get_settings()
        rt = get_runtime_config()
        assert self.state.classification is not None
        reports = list_weekly_reports(cfg.database_url, rt.workspace_id)
        reply = self.state.classification.assistant_reply
        if reports and "report" in self.state.request.message.lower():
            reply = f"{reply}\n\nLatest report source: `{reports[0]['data_source']}`."
        out = ChatTurnResponse(
            run_id=self.state.run_id,
            intent="strategy_qa",
            assistant_reply=reply,
        )
        self.state.response = out
        append_chat_message(
            role="assistant",
            content=reply,
            intent="strategy_qa",
            database_url=cfg.database_url,
            workspace_id=rt.workspace_id,
        )
        return out


def run_chat_copilot_flow(request: ChatRequest) -> ChatCopilotState:
    """Execute ChatCopilotFlow synchronously and return final state."""
    flow = ChatCopilotFlow(initial_state=ChatCopilotState(request=request))
    flow.kickoff()
    return flow.state
