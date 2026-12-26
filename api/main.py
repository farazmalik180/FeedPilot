"""FastAPI REST API for FeedPilot multi-agent Instagram manager."""

from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import delete, select

from config import get_settings
from flows.approve_publish_flow import run_approve_publish_flow, run_due_scheduled_posts
from flows.chat_flow import run_chat_copilot_flow
from flows.create_post_flow import run_create_post_flow
from flows.engage_flow import run_engage_flow
from flows.onboarding_flow import run_onboarding_flow
from flows.weekly_report_flow import run_weekly_report_flow
from models.db import (
    BrandProfileRecord,
    ChatMessageRecord,
    CommentRecord,
    OAuthTokenRecord,
    PostRecord,
    TraceRecord,
    WeeklyReportRecord,
    WorkspaceSettingsRecord,
    get_latest_brand_profile,
    get_oauth_token,
    get_session,
    get_workspace_settings,
    init_db,
    list_chat_messages,
    list_traces,
    list_weekly_reports,
    save_oauth_token,
    upsert_workspace_settings,
)
from models.schemas import (
    AspectRatio,
    BrandProfileInput,
    ChatRequest,
    CommentStatus,
    PostBriefInput,
    PostStatus,
    WorkspaceProfileUpdate,
    normalize_instagram_handle,
)
from tools.instagram_api import InstagramAPIError, InstagramClient
from tools.logging_config import get_logger
from tools.runtime_context import (
    RuntimeConfig,
    get_runtime_config,
    reset_runtime_config,
    sanitize_workspace_id,
    set_runtime_config,
)

logger = get_logger("feedpilot.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg = get_settings()
    cfg.ensure_directories()
    init_db(cfg.database_url)
    yield


app = FastAPI(
    title="FeedPilot API",
    version="0.3.0",
    description="Multi-agent AI Instagram manager powered by CrewAI Flows, Groq, and Official Instagram API.",
    lifespan=lifespan,
)


@app.middleware("http")
async def bind_runtime_context_middleware(request: Request, call_next):
    """Bind per-user workspace isolation, session BYOK overrides, and structured request logging."""
    start_ts = time.perf_counter()
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    dry_hdr = request.headers.get("X-Dry-Run")
    dry_override: Optional[bool] = None
    if dry_hdr is not None and dry_hdr.strip() != "":
        dry_override = dry_hdr.strip().lower() in ("1", "true", "yes")

    ws_id = sanitize_workspace_id(request.headers.get("X-Workspace-ID"))
    ig_token = request.headers.get("X-IG-Access-Token") or None
    ig_uid = request.headers.get("X-IG-User-ID") or None

    # Hydrate encrypted workspace OAuth token if live header wasn't sent directly
    if not ig_token:
        stored = get_oauth_token(get_settings().database_url, workspace_id=ws_id)
        if stored and stored.get("access_token"):
            ig_token = stored["access_token"]
            ig_uid = ig_uid or stored.get("ig_user_id") or None

    rt = RuntimeConfig(
        workspace_id=ws_id,
        groq_api_key=request.headers.get("X-Groq-Api-Key") or None,
        groq_model=request.headers.get("X-Groq-Model") or None,
        dry_run=dry_override,
        instagram_access_token=ig_token,
        instagram_user_id=ig_uid,
        language=request.headers.get("X-Output-Language") or "English",
    )
    token = set_runtime_config(rt)
    try:
        response = await call_next(request)
        latency_ms = int((time.perf_counter() - start_ts) * 1000)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_request",
            extra={
                "request_id": request_id,
                "workspace_id": ws_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
            },
        )
        return response
    finally:
        reset_runtime_config(token)


class ApprovePostBody(BaseModel):
    """Human approval payload for staging a post for publication."""

    selected_variant_index: Optional[int] = Field(default=None, ge=0, le=2)
    edited_caption: Optional[str] = None
    human_notes: str = ""
    scheduled_for: Optional[datetime] = None


class RejectPostBody(BaseModel):
    """Human rejection payload."""

    reason: str = "Rejected by human reviewer"


class PublishPostBody(BaseModel):
    """Optional public HTTPS media URL override when publishing without S3/tunnel."""

    public_image_urls: list[str] = Field(default_factory=list)


class ApproveCommentReplyBody(BaseModel):
    """Human approval payload for sending an Instagram comment reply."""

    reply_text: Optional[str] = None


class EngageRequestBody(BaseModel):
    """Optional media ID filter when fetching and triaging comments."""

    media_id: Optional[str] = None


class WeeklyReportRequestBody(BaseModel):
    """Period label for weekly analytics generation."""

    period_label: str = "Last 7 Days"


class QuickstartBody(BaseModel):
    """Optional language/niche customization for the 1-click sample tour."""

    language: str = "English"
    niche: str = "AI tools & creator productivity"
    account_handle: str = "@creator_demo"


def _serialize_post(rec: PostRecord) -> dict[str, Any]:
    return {
        "id": rec.id,
        "workspace_id": rec.workspace_id,
        "topic": rec.topic,
        "post_format": rec.post_format,
        "status": rec.status,
        "is_sponsored": rec.is_sponsored,
        "captions": json.loads(rec.captions_json or "{}"),
        "selected_variant_index": rec.selected_variant_index,
        "selected_caption": rec.selected_caption,
        "hashtags": json.loads(rec.hashtags_json or "[]"),
        "image_paths": json.loads(rec.image_paths_json or "[]"),
        "public_urls": json.loads(rec.public_urls_json or "[]"),
        "alt_texts": json.loads(rec.alt_texts_json or "[]"),
        "compliance": json.loads(rec.compliance_json or "{}"),
        "revision_count": rec.revision_count,
        "human_approved": rec.human_approved,
        "human_notes": rec.human_notes,
        "scheduled_for": rec.scheduled_for.isoformat() if rec.scheduled_for else None,
        "also_share_to_story": getattr(rec, "also_share_to_story", True),
        "ig_media_id": rec.ig_media_id,
        "story_media_id": getattr(rec, "story_media_id", None),
        "story_error": getattr(rec, "story_error", None),
        "publish_error": rec.publish_error,
        "run_id": rec.run_id,
        "created_at": rec.created_at.isoformat() if rec.created_at else None,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    """Return runtime status and configuration flags (never exposing secrets)."""
    cfg = get_settings()
    rt = get_runtime_config()
    init_db(cfg.database_url)
    eff_dry = rt.dry_run if rt.dry_run is not None else cfg.feedpilot_dry_run
    eff_groq = bool(rt.groq_api_key or cfg.groq_api_key)
    eff_ig = bool(
        (rt.instagram_access_token or cfg.instagram_access_token)
        and (rt.instagram_user_id or cfg.instagram_user_id)
    )
    server_groq = bool(cfg.groq_api_key.strip())
    server_ig = bool(cfg.instagram_access_token.strip() and cfg.instagram_user_id.strip())
    owner_mode = bool(server_groq and server_ig and not cfg.feedpilot_dry_run)
    ws_profile = get_workspace_settings(cfg.database_url, rt.workspace_id)
    return {
        "status": "ok",
        "api_version": app.version,
        "workspace_id": rt.workspace_id,
        "account_handle": ws_profile.get("account_handle", ""),
        "dry_run": eff_dry,
        "groq_configured": eff_groq,
        "groq_model": rt.groq_model or cfg.groq_model,
        "instagram_configured": eff_ig,
        "media_host_backend": cfg.media_host_backend,
        "language": rt.language,
        "owner_mode": owner_mode,
        "server_groq_configured": server_groq,
        "server_instagram_configured": server_ig,
        "default_workspace_id": cfg.feedpilot_default_workspace_id,
        "default_handle": cfg.feedpilot_default_handle,
        "default_ig_user_id": cfg.instagram_user_id,
        "free_image_gen": "pollinations_free",
    }


@app.get("/workspace/profile")
def read_workspace_profile() -> dict[str, Any]:
    """Return active workspace's saved @handle, niche, and language."""
    cfg = get_settings()
    rt = get_runtime_config()
    return get_workspace_settings(cfg.database_url, rt.workspace_id)


@app.post("/workspace/profile")
def save_workspace_profile(body: WorkspaceProfileUpdate) -> dict[str, Any]:
    """Persist validated Instagram @handle and defaults for the active workspace."""
    cfg = get_settings()
    rt = get_runtime_config()
    return upsert_workspace_settings(
        account_handle=body.account_handle,
        niche=body.niche,
        language=body.language,
        database_url=cfg.database_url,
        workspace_id=rt.workspace_id,
    )


@app.get("/media/{filename}")
def serve_media(filename: str):
    """Serve processed local media files for preview and tunnel-based IG publishing."""
    cfg = get_settings()
    media_root = Path(cfg.local_media_dir).resolve()
    target = (media_root / Path(filename).name).resolve()
    if not str(target).startswith(str(media_root)) or not target.exists():
        raise HTTPException(status_code=404, detail="Media asset not found")
    return FileResponse(target)


@app.get("/auth/instagram/url")
def get_instagram_oauth_url() -> dict[str, str]:
    """Return the Business Login for Instagram authorization URL."""
    client = InstagramClient(get_settings())
    return {"authorize_url": client.build_oauth_authorize_url()}


@app.get("/auth/instagram/callback")
def instagram_oauth_callback(code: str = Query(...)) -> dict[str, Any]:
    """Handle Business Login OAuth callback and persist encrypted long-lived token."""
    cfg = get_settings()
    ws = get_runtime_config().workspace_id
    client = InstagramClient(cfg)
    try:
        token_data = client.exchange_code_for_long_lived_token(code)
    except InstagramAPIError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ig_uid = str(token_data.get("user_id") or cfg.instagram_user_id or "me")
    save_oauth_token(
        ig_user_id=ig_uid,
        access_token=token_data["access_token"],
        database_url=cfg.database_url,
        workspace_id=ws,
    )
    return {
        "connected": True,
        "workspace_id": ws,
        "ig_user_id": ig_uid,
        "expires_in": token_data.get("expires_in", 5184000),
        "dry_run": token_data.get("dry_run", client.dry_run),
    }


@app.post("/auth/instagram/verify")
def verify_instagram_connection() -> dict[str, Any]:
    """Verify active Instagram token via GET /me and sync verified @username into workspace."""
    cfg = get_settings()
    rt = get_runtime_config()
    client = InstagramClient(cfg)
    try:
        profile = client.get_profile()
    except InstagramAPIError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    username = profile.get("username", "")
    if username:
        try:
            handle = normalize_instagram_handle(username)
            cur = get_workspace_settings(cfg.database_url, rt.workspace_id)
            upsert_workspace_settings(
                account_handle=handle,
                niche=cur.get("niche", "Creator & digital workflows"),
                language=cur.get("language", rt.language),
                database_url=cfg.database_url,
                workspace_id=rt.workspace_id,
            )
        except ValueError:
            pass
    return {"verified": True, "profile": profile}


@app.post("/chat")
def chat_copilot_turn(body: ChatRequest) -> dict[str, Any]:
    """Run ChatCopilotFlow for natural-language multi-agent orchestration."""
    state = run_chat_copilot_flow(body)
    return state.response.model_dump() if state.response else {"run_id": state.run_id}


@app.get("/chat/history")
def chat_copilot_history(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    """Return persisted Copilot chat history for the active workspace."""
    cfg = get_settings()
    ws = get_runtime_config().workspace_id
    return {"messages": list_chat_messages(limit=limit, database_url=cfg.database_url, workspace_id=ws)}


@app.post("/demo/quickstart")
def run_quickstart_tour(body: QuickstartBody | None = None) -> dict[str, Any]:
    """Populate the caller's workspace with a complete 1-click guided sample."""
    req = body or QuickstartBody()
    try:
        handle = normalize_instagram_handle(req.account_handle) or "@creator_demo"
    except ValueError:
        handle = "@creator_demo"
    upsert_workspace_settings(
        account_handle=handle,
        niche=req.niche,
        language=req.language,
        database_url=get_settings().database_url,
        workspace_id=get_runtime_config().workspace_id,
    )
    onboard = run_onboarding_flow(
        BrandProfileInput(
            account_handle=handle,
            niche=req.niche,
            target_audience="Creators, solo founders, and curious learners",
            tone_keywords=["clear", "helpful", "authentic"],
            goals=["earn saves", "spark helpful comments"],
            language=req.language,
        )
    )
    created = run_create_post_flow(
        PostBriefInput(
            topic="3 simple workflows that save 5 hours every week",
            goal="earn saves and meaningful comments",
            post_format="single_image",
            is_sponsored=False,
            aspect_ratio=AspectRatio.PORTRAIT,
            overlay_text="Save 5 Hours/Week",
            watermark_text=handle,
            language=req.language,
        )
    )
    engage = run_engage_flow()
    report = run_weekly_report_flow("Sample 7-Day Snapshot")
    return {
        "workspace_id": get_runtime_config().workspace_id,
        "account_handle": handle,
        "onboard_run_id": onboard.run_id,
        "post_id": created.post_id,
        "comments_triaged": len(engage.triage.drafts) if engage.triage else 0,
        "report_ready": report.report is not None,
    }


@app.post("/workspace/reset")
def reset_workspace() -> dict[str, Any]:
    """Clear all records belonging exclusively to the caller's workspace."""
    cfg = get_settings()
    ws = get_runtime_config().workspace_id
    with get_session(cfg.database_url) as session:
        for model in (
            BrandProfileRecord,
            PostRecord,
            CommentRecord,
            WeeklyReportRecord,
            TraceRecord,
            OAuthTokenRecord,
            WorkspaceSettingsRecord,
            ChatMessageRecord,
        ):
            session.execute(delete(model).where(model.workspace_id == ws))
        session.commit()
    return {"reset": True, "workspace_id": ws}


@app.post("/onboarding")
def run_onboarding(brand_input: BrandProfileInput) -> dict[str, Any]:
    """Run OnboardingFlow to build and persist brand profile + 7-day calendar."""
    state = run_onboarding_flow(brand_input)
    return {
        "run_id": state.run_id,
        "brand_profile": state.brand_profile.model_dump() if state.brand_profile else None,
    }


@app.get("/brand-profile")
def get_brand_profile() -> dict[str, Any]:
    """Return latest saved BrandProfileOutput for the active workspace."""
    profile = get_latest_brand_profile(get_settings().database_url)
    return {"brand_profile": profile.model_dump() if profile else None}


@app.post("/posts/upload")
async def upload_post_images(files: list[UploadFile] = File(...)) -> dict[str, list[str]]:
    """Save uploaded images into LOCAL_MEDIA_DIR for Visual Editor processing."""
    cfg = get_settings()
    media_dir = Path(cfg.local_media_dir)
    media_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []
    for f in files:
        ext = Path(f.filename or "upload.jpg").suffix or ".jpg"
        dest = media_dir / f"upload_{uuid.uuid4().hex[:8]}{ext}"
        content = await f.read()
        dest.write_bytes(content)
        saved_paths.append(str(dest))
    return {"image_paths": saved_paths}


@app.post("/posts/create")
def create_post(brief: PostBriefInput) -> dict[str, Any]:
    """Run CreatePostFlow and stage a new post awaiting explicit human approval."""
    state = run_create_post_flow(brief)
    cfg = get_settings()
    with get_session(cfg.database_url) as session:
        rec = session.get(PostRecord, state.post_id) if state.post_id else None
        post_dict = _serialize_post(rec) if rec else None
    return {
        "run_id": state.run_id,
        "revision_count": state.revision_count,
        "post": post_dict,
    }


@app.get("/posts")
def list_posts() -> dict[str, Any]:
    """List all staged and published posts for the active workspace newest-first."""
    cfg = get_settings()
    ws = get_runtime_config().workspace_id
    with get_session(cfg.database_url) as session:
        rows = session.scalars(
            select(PostRecord)
            .where(PostRecord.workspace_id == ws)
            .order_by(PostRecord.id.desc())
        ).all()
        return {"posts": [_serialize_post(r) for r in rows]}


@app.post("/posts/{post_id}/approve")
def approve_post(post_id: int, body: ApprovePostBody) -> dict[str, Any]:
    """Grant explicit human approval for a post (and optionally select/edit caption)."""
    cfg = get_settings()
    ws = get_runtime_config().workspace_id
    with get_session(cfg.database_url) as session:
        rec = session.get(PostRecord, post_id)
        if not rec or rec.workspace_id != ws:
            raise HTTPException(status_code=404, detail=f"Post #{post_id} not found")

        if body.selected_variant_index is not None:
            rec.selected_variant_index = body.selected_variant_index
            captions = json.loads(rec.captions_json or "{}")
            variants = captions.get("variants", [])
            if 0 <= body.selected_variant_index < len(variants) and not body.edited_caption:
                rec.selected_caption = variants[body.selected_variant_index]["full_caption"]

        if body.edited_caption is not None and body.edited_caption.strip():
            rec.selected_caption = body.edited_caption.strip()

        rec.human_approved = True
        rec.human_notes = body.human_notes
        rec.scheduled_for = body.scheduled_for
        rec.status = (
            PostStatus.SCHEDULED.value if body.scheduled_for else PostStatus.APPROVED.value
        )
        session.commit()
        session.refresh(rec)
        return {"post": _serialize_post(rec)}


@app.post("/posts/{post_id}/reject")
def reject_post(post_id: int, body: RejectPostBody) -> dict[str, Any]:
    """Reject a staged post so it cannot be published."""
    cfg = get_settings()
    ws = get_runtime_config().workspace_id
    with get_session(cfg.database_url) as session:
        rec = session.get(PostRecord, post_id)
        if not rec or rec.workspace_id != ws:
            raise HTTPException(status_code=404, detail=f"Post #{post_id} not found")
        rec.human_approved = False
        rec.status = PostStatus.REJECTED.value
        rec.human_notes = body.reason
        session.commit()
        session.refresh(rec)
        return {"post": _serialize_post(rec)}


@app.post("/posts/{post_id}/publish")
def publish_post(post_id: int, body: PublishPostBody | None = None) -> dict[str, Any]:
    """Run ApprovePublishFlow for a post (blocks unless human_approved=True)."""
    override_urls = body.public_image_urls if body else []
    state = run_approve_publish_flow(post_id, public_image_urls=override_urls)
    if state.result and not state.approval_ok:
        raise HTTPException(status_code=403, detail=state.result.error_message)
    return {
        "run_id": state.run_id,
        "result": state.result.model_dump() if state.result else None,
    }


@app.post("/posts/run-scheduled")
def trigger_due_scheduled_posts() -> dict[str, Any]:
    """Publish all due human-approved SCHEDULED posts in the active workspace."""
    results = run_due_scheduled_posts()
    return {"published_count": len(results), "results": [r.model_dump() for r in results]}


@app.post("/comments/triage")
def triage_comments(body: EngageRequestBody | None = None) -> dict[str, Any]:
    """Run EngageFlow to fetch, sanitize, and draft replies for comments."""
    media_id = body.media_id if body else None
    state = run_engage_flow(media_id=media_id)
    return {
        "run_id": state.run_id,
        "triage": state.triage.model_dump() if state.triage else None,
    }


@app.get("/comments")
def list_comments() -> dict[str, Any]:
    """List triaged comments and drafted replies for the active workspace."""
    cfg = get_settings()
    ws = get_runtime_config().workspace_id
    with get_session(cfg.database_url) as session:
        rows = session.scalars(
            select(CommentRecord)
            .where(CommentRecord.workspace_id == ws)
            .order_by(CommentRecord.id.desc())
        ).all()
        return {
            "comments": [
                {
                    "id": r.id,
                    "ig_comment_id": r.ig_comment_id,
                    "ig_media_id": r.ig_media_id,
                    "username": r.username,
                    "comment_text": r.comment_text,
                    "sentiment": r.sentiment,
                    "is_sensitive": r.is_sensitive,
                    "prompt_injection_detected": r.prompt_injection_detected,
                    "needs_human_review": r.needs_human_review,
                    "flag_reason": r.flag_reason,
                    "suggested_reply": r.suggested_reply,
                    "status": r.status,
                    "human_approved": r.human_approved,
                    "ig_reply_id": r.ig_reply_id,
                    "run_id": r.run_id,
                }
                for r in rows
            ]
        }


@app.post("/comments/{comment_id}/approve-reply")
def approve_and_send_comment_reply(
    comment_id: int, body: ApproveCommentReplyBody
) -> dict[str, Any]:
    """Explicitly approve and send a drafted reply to an Instagram comment."""
    cfg = get_settings()
    ws = get_runtime_config().workspace_id
    with get_session(cfg.database_url) as session:
        rec = session.get(CommentRecord, comment_id)
        if not rec or rec.workspace_id != ws:
            raise HTTPException(status_code=404, detail=f"Comment #{comment_id} not found")
        final_reply = (body.reply_text or rec.suggested_reply).strip()
        if not final_reply:
            raise HTTPException(status_code=400, detail="Reply text cannot be empty")

        client = InstagramClient(cfg)
        try:
            res = client.reply_to_comment(rec.ig_comment_id, final_reply)
        except InstagramAPIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        rec.suggested_reply = final_reply
        rec.human_approved = True
        rec.status = CommentStatus.SENT.value
        rec.ig_reply_id = res.get("id")
        session.commit()
        return {
            "sent": True,
            "ig_reply_id": rec.ig_reply_id,
            "dry_run": res.get("dry_run", client.dry_run),
        }


@app.post("/comments/{comment_id}/ignore")
def ignore_comment(comment_id: int) -> dict[str, Any]:
    """Mark a comment as ignored without replying."""
    cfg = get_settings()
    ws = get_runtime_config().workspace_id
    with get_session(cfg.database_url) as session:
        rec = session.get(CommentRecord, comment_id)
        if not rec or rec.workspace_id != ws:
            raise HTTPException(status_code=404, detail=f"Comment #{comment_id} not found")
        rec.status = CommentStatus.IGNORED.value
        rec.human_approved = False
        session.commit()
        return {"ignored": True, "id": comment_id}


@app.post("/reports/weekly")
def generate_weekly_report(body: WeeklyReportRequestBody | None = None) -> dict[str, Any]:
    """Run WeeklyReportFlow and return Analyst summary."""
    label = body.period_label if body else "Last 7 Days"
    state = run_weekly_report_flow(period_label=label)
    return {
        "run_id": state.run_id,
        "report": state.report.model_dump() if state.report else None,
    }


@app.get("/reports")
def get_weekly_reports() -> dict[str, Any]:
    """List saved weekly reports for the active workspace."""
    return {"reports": list_weekly_reports(get_settings().database_url)}


@app.get("/traces")
def get_traces(
    run_id: Optional[str] = None, limit: int = Query(default=150, ge=1, le=500)
) -> dict[str, Any]:
    """Return agent execution traces, token usage, and estimated USD cost for the active workspace."""
    traces = list_traces(run_id=run_id, limit=limit, database_url=get_settings().database_url)
    total_tokens = sum(t["total_tokens"] for t in traces)
    total_cost = round(sum(t["estimated_cost_usd"] for t in traces), 6)

    by_run: dict[str, dict[str, Any]] = {}
    for t in traces:
        rid = t["run_id"]
        bucket = by_run.setdefault(
            rid,
            {
                "run_id": rid,
                "flow_name": t["flow_name"],
                "steps": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
            },
        )
        bucket["steps"] += 1
        bucket["total_tokens"] += t["total_tokens"]
        bucket["estimated_cost_usd"] = round(
            bucket["estimated_cost_usd"] + t["estimated_cost_usd"], 6
        )

    return {
        "total_tokens": total_tokens,
        "estimated_cost_usd": total_cost,
        "runs": list(by_run.values()),
        "steps": traces,
    }
