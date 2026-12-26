"""Flow 3: ApprovePublishFlow — strictly HITL-gated publishing of approved posts."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import uuid
from typing import Optional
from crewai import Crew, Process
from crewai.flow.flow import Flow, listen, router, start
from pydantic import BaseModel, Field
from sqlalchemy import select

from agents.publisher import create_publish_task, create_publisher_agent
from config import get_settings
from models.db import PostRecord, get_session
from models.schemas import PostStatus, PublishResultOutput
from tools.instagram_api import InstagramAPIError, InstagramClient
from tools.llm_provider import get_llm, reset_trace_context, set_trace_context
from tools.media_host import get_media_host
from tools.runtime_context import get_runtime_config


class ApprovePublishState(BaseModel):
    """Typed Pydantic state for ApprovePublishFlow."""

    run_id: str = Field(default_factory=lambda: f"pub_{uuid.uuid4().hex[:10]}")
    post_id: int
    public_image_urls: list[str] = Field(default_factory=list)
    approval_ok: bool = False
    block_reason: str = ""
    result: Optional[PublishResultOutput] = None


class ApprovePublishFlow(Flow[ApprovePublishState]):
    """CrewAI Flow that enforces explicit human approval before calling Instagram API."""

    @start()
    def verify_human_approval(self) -> bool:
        """Check SQLite PostRecord to confirm human_approved=True and status=APPROVED."""
        cfg = get_settings()
        ws = get_runtime_config().workspace_id
        with get_session(cfg.database_url) as session:
            rec = session.get(PostRecord, self.state.post_id)
            if rec is None or rec.workspace_id != ws:
                self.state.approval_ok = False
                self.state.block_reason = f"Post #{self.state.post_id} not found."
                return False
            if rec.status == PostStatus.PUBLISHED.value and rec.ig_media_id:
                # Idempotent guard: already published, never double-post to Instagram.
                self.state.approval_ok = True
                self.state.result = PublishResultOutput(
                    post_id=rec.id,
                    status=PostStatus.PUBLISHED,
                    dry_run=cfg.feedpilot_dry_run,
                    ig_media_id=rec.ig_media_id,
                    story_media_id=getattr(rec, "story_media_id", None),
                    story_error=getattr(rec, "story_error", None),
                    published_urls=json.loads(rec.public_urls_json or "[]"),
                    attempts=1,
                )
                return True
            if not rec.human_approved or rec.status not in (
                PostStatus.APPROVED.value,
                PostStatus.SCHEDULED.value,
                PostStatus.FAILED.value,
            ):
                self.state.approval_ok = False
                self.state.block_reason = (
                    f"Human approval required before publishing Post #{self.state.post_id} "
                    f"(current status={rec.status}, human_approved={rec.human_approved})."
                )
                return False
            self.state.approval_ok = True
            return True

    @router(verify_human_approval)
    def route_gate(self) -> str:
        """Route to publish, already-published idempotent exit, or hard block."""
        if self.state.result is not None and self.state.result.status == PostStatus.PUBLISHED:
            return "already_published"
        return "approved_for_publish" if self.state.approval_ok else "blocked_hitl"

    @listen("already_published")
    def handle_already_published(self) -> PublishResultOutput:
        """Return existing published result without re-posting."""
        assert self.state.result is not None
        return self.state.result

    @listen("blocked_hitl")
    def handle_blocked(self) -> PublishResultOutput:
        """Refuse to publish without explicit human approval."""
        res = PublishResultOutput(
            post_id=self.state.post_id,
            status=PostStatus.FAILED,
            dry_run=get_settings().feedpilot_dry_run,
            error_message=self.state.block_reason,
        )
        self.state.result = res
        return res

    @listen("approved_for_publish")
    def execute_publish(self) -> PublishResultOutput:
        """Expose media to public URL, run Publisher agent trace, and call Instagram API."""
        cfg = get_settings()
        token = set_trace_context(self.state.run_id, "ApprovePublishFlow")
        try:
            with get_session(cfg.database_url) as session:
                rec = session.get(PostRecord, self.state.post_id)
                assert rec is not None
                local_paths: list[str] = json.loads(rec.image_paths_json or "[]")
                alt_texts: list[str] = json.loads(rec.alt_texts_json or "[]")
                hashtags: list[str] = json.loads(rec.hashtags_json or "[]")
                full_caption = rec.selected_caption.strip()
                if hashtags:
                    tags_line = " ".join(hashtags)
                    if tags_line not in full_caption:
                        full_caption = f"{full_caption}\n\n{tags_line}".strip()

                media_host = get_media_host(cfg)
                override_urls = [u.strip() for u in self.state.public_image_urls if u.strip()]
                public_urls = override_urls if override_urls else [media_host.publish_file(p) for p in local_paths]

                # Run Publisher Crew for pre-flight validation & observability (never calls publish tool twice)
                publisher = create_publisher_agent(llm=get_llm(temperature=0.0))
                pub_task = create_publish_task(
                    publisher,
                    post_id=rec.id,
                    image_urls=public_urls,
                    caption=full_caption,
                    alt_texts=alt_texts,
                    post_format=rec.post_format,
                    dry_plan_only=True,
                )
                Crew(
                    agents=[publisher],
                    tasks=[pub_task],
                    process=Process.sequential,
                    verbose=False,
                ).kickoff()

                if rec.status == PostStatus.PUBLISHED.value and rec.ig_media_id:
                    out = PublishResultOutput(
                        post_id=rec.id,
                        status=PostStatus.PUBLISHED,
                        dry_run=cfg.feedpilot_dry_run,
                        ig_media_id=rec.ig_media_id,
                        story_media_id=getattr(rec, "story_media_id", None),
                        story_error=getattr(rec, "story_error", None),
                        published_urls=json.loads(rec.public_urls_json or "[]"),
                        attempts=1,
                    )
                    self.state.result = out
                    return out

                # Execute deterministic official Instagram API publish (or dry-run)
                ig_client = InstagramClient(cfg)
                try:
                    is_reel = rec.post_format == "reel" or (
                        len(public_urls) == 1
                        and public_urls[0].lower().split("?")[0].endswith(".mp4")
                    )
                    if is_reel:
                        if not public_urls:
                            raise InstagramAPIError("No Reel video available to publish.")
                        api_res = ig_client.publish_reel(
                            video_url=public_urls[0],
                            caption=full_caption,
                        )
                    elif rec.post_format == "carousel" or len(public_urls) > 1:
                        api_res = ig_client.publish_carousel(
                            image_urls=public_urls,
                            caption=full_caption,
                            alt_texts=alt_texts,
                        )
                    else:
                        if not public_urls:
                            raise InstagramAPIError("No media image available to publish.")
                        api_res = ig_client.publish_single_image(
                            image_url=public_urls[0],
                            caption=full_caption,
                            alt_text=alt_texts[0] if alt_texts else None,
                        )

                    rec.status = PostStatus.PUBLISHED.value
                    rec.public_urls_json = json.dumps(public_urls)
                    rec.ig_media_id = api_res["ig_media_id"]
                    rec.publish_error = None
                    session.commit()

                    story_media_id: Optional[str] = None
                    story_error: Optional[str] = None
                    all_creation_ids = list(api_res.get("creation_ids", []))
                    if is_reel and getattr(rec, "also_share_to_story", True):
                        try:
                            story_res = ig_client.publish_story(
                                media_url=public_urls[0],
                                is_video=True,
                            )
                            story_media_id = story_res.get("ig_media_id")
                            all_creation_ids.extend(story_res.get("creation_ids", []))
                            rec.story_media_id = story_media_id
                            rec.story_error = None
                        except Exception as st_exc:
                            story_error = str(st_exc)
                            rec.story_error = story_error
                        session.commit()

                    out = PublishResultOutput(
                        post_id=rec.id,
                        status=PostStatus.PUBLISHED,
                        dry_run=api_res.get("dry_run", cfg.feedpilot_dry_run),
                        ig_media_id=api_res["ig_media_id"],
                        story_media_id=story_media_id,
                        story_error=story_error,
                        creation_ids=all_creation_ids,
                        published_urls=public_urls,
                        attempts=api_res.get("attempts", 1),
                    )
                except Exception as exc:
                    rec.status = PostStatus.FAILED.value
                    rec.public_urls_json = json.dumps(public_urls)
                    rec.publish_error = str(exc)
                    session.commit()
                    out = PublishResultOutput(
                        post_id=rec.id,
                        status=PostStatus.FAILED,
                        dry_run=cfg.feedpilot_dry_run,
                        published_urls=public_urls,
                        error_message=str(exc),
                    )

                self.state.result = out
                return out
        finally:
            reset_trace_context(token)


def run_approve_publish_flow(
    post_id: int,
    public_image_urls: Optional[list[str]] = None,
) -> ApprovePublishState:
    """Execute ApprovePublishFlow synchronously and return final state."""
    flow = ApprovePublishFlow(
        initial_state=ApprovePublishState(
            post_id=post_id,
            public_image_urls=list(public_image_urls or []),
        )
    )
    flow.kickoff()
    return flow.state


def run_due_scheduled_posts() -> list[PublishResultOutput]:
    """Publish all human-approved SCHEDULED posts in the active workspace whose time has arrived."""
    cfg = get_settings()
    ws = get_runtime_config().workspace_id
    now = datetime.now(timezone.utc)
    due_ids: list[int] = []
    with get_session(cfg.database_url) as session:
        rows = session.scalars(
            select(PostRecord).where(
                PostRecord.workspace_id == ws,
                PostRecord.status == PostStatus.SCHEDULED.value,
                PostRecord.human_approved.is_(True),
            )
        ).all()
        for r in rows:
            sched = r.scheduled_for
            if sched is None:
                due_ids.append(r.id)
            else:
                sched_utc = sched if sched.tzinfo else sched.replace(tzinfo=timezone.utc)
                if sched_utc <= now:
                    due_ids.append(r.id)
    results: list[PublishResultOutput] = []
    for pid in due_ids:
        st = run_approve_publish_flow(pid)
        if st.result:
            results.append(st.result)
    return results
