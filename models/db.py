"""SQLite persistence layer using SQLAlchemy 2.0 with per-workspace isolation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    select,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from config import get_settings
from models.schemas import (
    AgentStepTrace,
    BrandProfileOutput,
    CommentStatus,
    PostStatus,
    WeeklyReportOutput,
)
from tools.crypto import decrypt_token, encrypt_token, redact_secrets
from tools.runtime_context import get_runtime_config


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""


class BrandProfileRecord(Base):
    """Stored brand profile and 7-day calendar scoped to a workspace."""

    __tablename__ = "brand_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(String(64), default="default", index=True)
    account_handle: Mapped[str] = mapped_column(String(120), index=True)
    niche: Mapped[str] = mapped_column(String(200), default="")
    profile_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class PostRecord(Base):
    """Stored Instagram post draft, review history, and publication metadata."""

    __tablename__ = "posts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(String(64), default="default", index=True)
    topic: Mapped[str] = mapped_column(String(300))
    post_format: Mapped[str] = mapped_column(String(32), default="single_image")
    status: Mapped[str] = mapped_column(String(32), default=PostStatus.DRAFT.value, index=True)
    is_sponsored: Mapped[bool] = mapped_column(Boolean, default=False)
    captions_json: Mapped[str] = mapped_column(Text, default="{}")
    selected_variant_index: Mapped[int] = mapped_column(Integer, default=0)
    selected_caption: Mapped[str] = mapped_column(Text, default="")
    hashtags_json: Mapped[str] = mapped_column(Text, default="[]")
    image_paths_json: Mapped[str] = mapped_column(Text, default="[]")
    public_urls_json: Mapped[str] = mapped_column(Text, default="[]")
    alt_texts_json: Mapped[str] = mapped_column(Text, default="[]")
    compliance_json: Mapped[str] = mapped_column(Text, default="{}")
    revision_count: Mapped[int] = mapped_column(Integer, default=0)
    human_approved: Mapped[bool] = mapped_column(Boolean, default=False)
    human_notes: Mapped[str] = mapped_column(Text, default="")
    scheduled_for: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    also_share_to_story: Mapped[bool] = mapped_column(Boolean, default=True)
    ig_media_id: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    story_media_id: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    story_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    publish_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    run_id: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class CommentRecord(Base):
    """Stored Instagram comment and HITL-gated reply draft scoped to a workspace."""

    __tablename__ = "comments"
    __table_args__ = (
        UniqueConstraint("workspace_id", "ig_comment_id", name="uq_workspace_comment"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(String(64), default="default", index=True)
    ig_comment_id: Mapped[str] = mapped_column(String(120), index=True)
    ig_media_id: Mapped[str] = mapped_column(String(120), index=True)
    username: Mapped[str] = mapped_column(String(120))
    comment_text: Mapped[str] = mapped_column(Text)
    sentiment: Mapped[str] = mapped_column(String(32), default="neutral")
    is_sensitive: Mapped[bool] = mapped_column(Boolean, default=False)
    prompt_injection_detected: Mapped[bool] = mapped_column(Boolean, default=False)
    needs_human_review: Mapped[bool] = mapped_column(Boolean, default=False)
    flag_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    suggested_reply: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(32), default=CommentStatus.PENDING.value)
    human_approved: Mapped[bool] = mapped_column(Boolean, default=False)
    ig_reply_id: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    run_id: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class WeeklyReportRecord(Base):
    """Stored Analyst weekly reports."""

    __tablename__ = "weekly_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(String(64), default="default", index=True)
    period_label: Mapped[str] = mapped_column(String(120))
    account_handle: Mapped[str] = mapped_column(String(120))
    data_source: Mapped[str] = mapped_column(String(64))
    report_json: Mapped[str] = mapped_column(Text)
    run_id: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class TraceRecord(Base):
    """Stored agent step trace with token and cost telemetry."""

    __tablename__ = "agent_traces"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(String(64), default="default", index=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    flow_name: Mapped[str] = mapped_column(String(64), index=True)
    agent_name: Mapped[str] = mapped_column(String(120))
    step_name: Mapped[str] = mapped_column(String(120))
    model: Mapped[str] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(32))
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    details: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class OAuthTokenRecord(Base):
    """Stores Business Login for Instagram user token metadata per workspace."""

    __tablename__ = "oauth_tokens"
    __table_args__ = (
        UniqueConstraint("workspace_id", "ig_user_id", name="uq_workspace_ig_user"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(String(64), default="default", index=True)
    ig_user_id: Mapped[str] = mapped_column(String(120), index=True)
    username: Mapped[str] = mapped_column(String(120), default="")
    access_token: Mapped[str] = mapped_column(Text)
    token_type: Mapped[str] = mapped_column(String(32), default="long_lived")
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class WorkspaceSettingsRecord(Base):
    """Per-workspace user identity (@handle) and preferences."""

    __tablename__ = "workspace_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    account_handle: Mapped[str] = mapped_column(String(64), default="")
    niche: Mapped[str] = mapped_column(String(200), default="Creator & digital workflows")
    language: Mapped[str] = mapped_column(String(40), default="English")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class ChatMessageRecord(Base):
    """Persisted Copilot Chat conversation turn scoped to a workspace."""

    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(String(64), default="default", index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    intent: Mapped[str] = mapped_column(String(64), default="")
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


_engines: dict[str, Any] = {}
_session_factories: dict[str, sessionmaker[Session]] = {}


def _ensure_workspace_columns(engine: Any) -> None:
    """Safely add workspace_id column to legacy single-tenant SQLite tables if missing."""
    tables = [
        "brand_profiles",
        "posts",
        "comments",
        "weekly_reports",
        "agent_traces",
        "oauth_tokens",
    ]
    with engine.begin() as conn:
        for table in tables:
            cols = conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
            col_names = {c[1] for c in cols}
            if cols and "workspace_id" not in col_names:
                conn.execute(
                    text(f"ALTER TABLE {table} ADD COLUMN workspace_id VARCHAR(64) DEFAULT 'default'")
                )
        post_cols = conn.execute(text("PRAGMA table_info(posts)")).fetchall()
        post_col_names = {c[1] for c in post_cols}
        if post_cols:
            if "also_share_to_story" not in post_col_names:
                conn.execute(text("ALTER TABLE posts ADD COLUMN also_share_to_story BOOLEAN DEFAULT 1"))
            if "story_media_id" not in post_col_names:
                conn.execute(text("ALTER TABLE posts ADD COLUMN story_media_id VARCHAR(120)"))
            if "story_error" not in post_col_names:
                conn.execute(text("ALTER TABLE posts ADD COLUMN story_error TEXT"))


def get_engine(database_url: Optional[str] = None):
    """Get or create SQLAlchemy engine for the configured database URL."""
    url = database_url or get_settings().database_url
    if url not in _engines:
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        engine = create_engine(url, connect_args=connect_args, future=True)
        Base.metadata.create_all(engine)
        if url.startswith("sqlite"):
            _ensure_workspace_columns(engine)
        _engines[url] = engine
        _session_factories[url] = sessionmaker(bind=engine, expire_on_commit=False)
    return _engines[url]


def get_session(database_url: Optional[str] = None) -> Session:
    """Create a new SQLAlchemy session."""
    url = database_url or get_settings().database_url
    get_engine(url)
    return _session_factories[url]()


def init_db(database_url: Optional[str] = None) -> None:
    """Initialize all database tables."""
    get_engine(database_url)


def dispose_engines() -> None:
    """Dispose all cached SQLAlchemy engines (releases SQLite file handles on Windows)."""
    for eng in _engines.values():
        eng.dispose()
    _engines.clear()
    _session_factories.clear()


def _active_workspace(workspace_id: Optional[str]) -> str:
    return workspace_id or get_runtime_config().workspace_id or "default"


def save_brand_profile(
    profile: BrandProfileOutput,
    niche: str = "",
    database_url: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> BrandProfileRecord:
    """Persist a generated BrandProfileOutput for the active workspace."""
    ws = _active_workspace(workspace_id)
    with get_session(database_url) as session:
        rec = BrandProfileRecord(
            workspace_id=ws,
            account_handle=profile.account_handle,
            niche=niche,
            profile_json=profile.model_dump_json(),
        )
        session.add(rec)
        session.commit()
        session.refresh(rec)
        return rec


def get_latest_brand_profile(
    database_url: Optional[str] = None, workspace_id: Optional[str] = None
) -> Optional[BrandProfileOutput]:
    """Return the most recently created brand profile for the active workspace."""
    ws = _active_workspace(workspace_id)
    with get_session(database_url) as session:
        stmt = (
            select(BrandProfileRecord)
            .where(BrandProfileRecord.workspace_id == ws)
            .order_by(BrandProfileRecord.id.desc())
            .limit(1)
        )
        rec = session.scalar(stmt)
        if not rec:
            return None
        return BrandProfileOutput.model_validate_json(rec.profile_json)


def save_trace(
    trace: AgentStepTrace,
    database_url: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> TraceRecord:
    """Persist an agent step trace for the active workspace."""
    ws = _active_workspace(workspace_id)
    with get_session(database_url) as session:
        rec = TraceRecord(
            workspace_id=ws,
            run_id=trace.run_id,
            flow_name=trace.flow_name,
            agent_name=trace.agent_name,
            step_name=trace.step_name,
            model=trace.model,
            status=trace.status,
            prompt_tokens=trace.prompt_tokens,
            completion_tokens=trace.completion_tokens,
            total_tokens=trace.total_tokens,
            estimated_cost_usd=trace.estimated_cost_usd,
            latency_ms=trace.latency_ms,
            details=redact_secrets(trace.details),
        )
        session.add(rec)
        session.commit()
        session.refresh(rec)
        return rec


def list_traces(
    run_id: Optional[str] = None,
    limit: int = 100,
    database_url: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """List recorded traces for the active workspace, optionally filtered by run_id."""
    ws = _active_workspace(workspace_id)
    with get_session(database_url) as session:
        if run_id:
            stmt = (
                select(TraceRecord)
                .where(TraceRecord.workspace_id == ws, TraceRecord.run_id == run_id)
                .order_by(TraceRecord.id.asc())
            )
        else:
            stmt = (
                select(TraceRecord)
                .where(TraceRecord.workspace_id == ws)
                .order_by(TraceRecord.id.desc())
                .limit(limit)
            )
        rows = session.scalars(stmt).all()
        return [
            {
                "id": r.id,
                "workspace_id": r.workspace_id,
                "run_id": r.run_id,
                "flow_name": r.flow_name,
                "agent_name": r.agent_name,
                "step_name": r.step_name,
                "model": r.model,
                "status": r.status,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "total_tokens": r.total_tokens,
                "estimated_cost_usd": round(r.estimated_cost_usd, 6),
                "latency_ms": r.latency_ms,
                "details": r.details,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]


def save_weekly_report(
    report: WeeklyReportOutput,
    run_id: str = "",
    database_url: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> WeeklyReportRecord:
    """Persist a generated WeeklyReportOutput for the active workspace."""
    ws = _active_workspace(workspace_id)
    with get_session(database_url) as session:
        rec = WeeklyReportRecord(
            workspace_id=ws,
            period_label=report.period_label,
            account_handle=report.account_handle,
            data_source=report.data_source,
            report_json=report.model_dump_json(),
            run_id=run_id,
        )
        session.add(rec)
        session.commit()
        session.refresh(rec)
        return rec


def list_weekly_reports(
    database_url: Optional[str] = None, workspace_id: Optional[str] = None
) -> list[dict[str, Any]]:
    """Return all saved weekly reports for the active workspace newest-first."""
    ws = _active_workspace(workspace_id)
    with get_session(database_url) as session:
        rows = session.scalars(
            select(WeeklyReportRecord)
            .where(WeeklyReportRecord.workspace_id == ws)
            .order_by(WeeklyReportRecord.id.desc())
        ).all()
        out = []
        for r in rows:
            data = json.loads(r.report_json)
            data["id"] = r.id
            data["workspace_id"] = r.workspace_id
            data["run_id"] = r.run_id
            data["created_at"] = r.created_at.isoformat() if r.created_at else None
            out.append(data)
        return out


def upsert_workspace_settings(
    account_handle: str,
    niche: str = "Creator & digital workflows",
    language: str = "English",
    database_url: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> dict[str, Any]:
    """Create or update the active workspace's Instagram handle and defaults."""
    ws = _active_workspace(workspace_id)
    with get_session(database_url) as session:
        rec = session.scalar(
            select(WorkspaceSettingsRecord).where(WorkspaceSettingsRecord.workspace_id == ws)
        )
        if rec:
            rec.account_handle = account_handle
            rec.niche = niche
            rec.language = language
        else:
            rec = WorkspaceSettingsRecord(
                workspace_id=ws,
                account_handle=account_handle,
                niche=niche,
                language=language,
            )
            session.add(rec)
        session.commit()
        session.refresh(rec)
        return {
            "workspace_id": rec.workspace_id,
            "account_handle": rec.account_handle,
            "niche": rec.niche,
            "language": rec.language,
        }


def get_workspace_settings(
    database_url: Optional[str] = None, workspace_id: Optional[str] = None
) -> dict[str, Any]:
    """Return saved workspace @handle and defaults, or empty defaults if unset."""
    ws = _active_workspace(workspace_id)
    with get_session(database_url) as session:
        rec = session.scalar(
            select(WorkspaceSettingsRecord).where(WorkspaceSettingsRecord.workspace_id == ws)
        )
        if not rec:
            cfg = get_settings()
            return {
                "workspace_id": ws,
                "account_handle": cfg.feedpilot_default_handle or "",
                "niche": cfg.feedpilot_default_niche or "Creator & digital workflows",
                "language": "English",
            }
        cfg = get_settings()
        return {
            "workspace_id": rec.workspace_id,
            "account_handle": rec.account_handle or cfg.feedpilot_default_handle or "",
            "niche": rec.niche or cfg.feedpilot_default_niche or "Creator & digital workflows",
            "language": rec.language,
        }


def append_chat_message(
    role: str,
    content: str,
    intent: str = "",
    metadata: Optional[dict[str, Any]] = None,
    database_url: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> dict[str, Any]:
    """Persist a Copilot chat turn for the active workspace."""
    ws = _active_workspace(workspace_id)
    with get_session(database_url) as session:
        rec = ChatMessageRecord(
            workspace_id=ws,
            role=role,
            content=redact_secrets(content),
            intent=intent,
            metadata_json=json.dumps(metadata or {}),
        )
        session.add(rec)
        session.commit()
        session.refresh(rec)
        return {
            "id": rec.id,
            "role": rec.role,
            "content": rec.content,
            "intent": rec.intent,
            "metadata": json.loads(rec.metadata_json or "{}"),
            "created_at": rec.created_at.isoformat() if rec.created_at else None,
        }


def list_chat_messages(
    limit: int = 50, database_url: Optional[str] = None, workspace_id: Optional[str] = None
) -> list[dict[str, Any]]:
    """List Copilot chat history for the active workspace chronologically."""
    ws = _active_workspace(workspace_id)
    with get_session(database_url) as session:
        rows = session.scalars(
            select(ChatMessageRecord)
            .where(ChatMessageRecord.workspace_id == ws)
            .order_by(ChatMessageRecord.id.asc())
            .limit(limit)
        ).all()
        return [
            {
                "id": r.id,
                "role": r.role,
                "content": r.content,
                "intent": r.intent,
                "metadata": json.loads(r.metadata_json or "{}"),
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]


def save_oauth_token(
    ig_user_id: str,
    access_token: str,
    username: str = "",
    database_url: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> None:
    """Encrypt and store an Instagram OAuth token per workspace."""
    ws = _active_workspace(workspace_id)
    encrypted = encrypt_token(access_token)
    with get_session(database_url) as session:
        existing = session.scalar(
            select(OAuthTokenRecord).where(
                OAuthTokenRecord.workspace_id == ws,
                OAuthTokenRecord.ig_user_id == ig_user_id,
            )
        )
        if existing:
            existing.access_token = encrypted
            if username:
                existing.username = username
        else:
            session.add(
                OAuthTokenRecord(
                    workspace_id=ws,
                    ig_user_id=ig_user_id,
                    username=username,
                    access_token=encrypted,
                    token_type="long_lived",
                )
            )
        session.commit()


def get_oauth_token(
    database_url: Optional[str] = None, workspace_id: Optional[str] = None
) -> Optional[dict[str, str]]:
    """Retrieve and decrypt the latest stored OAuth token for the active workspace."""
    ws = _active_workspace(workspace_id)
    with get_session(database_url) as session:
        rec = session.scalar(
            select(OAuthTokenRecord)
            .where(OAuthTokenRecord.workspace_id == ws)
            .order_by(OAuthTokenRecord.id.desc())
            .limit(1)
        )
        if not rec:
            return None
        return {
            "ig_user_id": rec.ig_user_id,
            "username": rec.username,
            "access_token": decrypt_token(rec.access_token),
        }
