"""Flow 4: EngageFlow — untrusted comment sanitization, hierarchical triage, and HITL-gated replies."""

from __future__ import annotations

import uuid
from typing import Any, Optional
from crewai import Crew, Process
from crewai.flow.flow import Flow, listen, start
from pydantic import BaseModel, Field
from sqlalchemy import select

from agents.community_manager import create_comment_triage_task, create_community_manager_agent
from agents.compliance_reviewer import create_compliance_reviewer_agent
from config import get_settings
from models.db import CommentRecord, get_session
from models.schemas import CommentReplyDraft, CommentStatus, CommentTriageOutput
from tools.instagram_api import InstagramClient
from tools.llm_provider import get_llm, reset_trace_context, set_trace_context
from tools.runtime_context import get_runtime_config
from tools.security import SanitizedCommentResult, sanitize_untrusted_comment


class EngageState(BaseModel):
    """Typed Pydantic state for EngageFlow."""

    run_id: str = Field(default_factory=lambda: f"eng_{uuid.uuid4().hex[:10]}")
    media_id: Optional[str] = None
    raw_comments: list[dict[str, Any]] = Field(default_factory=list)
    sanitized_payload: str = ""
    triage: Optional[CommentTriageOutput] = None


class EngageFlow(Flow[EngageState]):
    """CrewAI Flow that treats comments as untrusted data and drafts HITL-gated replies."""

    @start()
    def fetch_and_sanitize(self) -> str:
        """Fetch comments and wrap every comment inside untrusted XML data envelopes."""
        cfg = get_settings()
        client = InstagramClient(cfg)
        comments = client.fetch_comments(media_id=self.state.media_id)
        self.state.raw_comments = comments

        envelopes: list[str] = []
        for c in comments:
            scan = sanitize_untrusted_comment(
                comment_id=c["ig_comment_id"],
                username=c["username"],
                text=c["text"],
            )
            c["_scan"] = scan
            envelopes.append(scan.sanitized_data_block)

        self.state.sanitized_payload = "\n\n".join(envelopes)
        return self.state.sanitized_payload

    @listen(fetch_and_sanitize)
    def triage_and_stage_replies(self, payload: str) -> CommentTriageOutput:
        """Run hierarchical/supervised triage and persist drafts with strict HITL gating."""
        cfg = get_settings()
        if not self.state.raw_comments:
            empty = CommentTriageOutput(drafts=[], flagged_count=0, injection_attempts_blocked=0)
            self.state.triage = empty
            return empty

        token = set_trace_context(self.state.run_id, "EngageFlow")
        try:
            cm_agent = create_community_manager_agent(llm=get_llm(temperature=0.2))
            compliance_agent = create_compliance_reviewer_agent(llm=get_llm(temperature=0.0))
            triage_task = create_comment_triage_task(cm_agent, payload)

            # Use hierarchical process when a live Groq key is active so the manager coordinates
            # Community Manager + Compliance Reviewer; use sequential in zero-key dry-run to avoid
            # manager delegation loops against deterministic mock outputs.
            active_groq_key = get_runtime_config().groq_api_key or cfg.groq_api_key
            if active_groq_key:
                crew = Crew(
                    agents=[cm_agent, compliance_agent],
                    tasks=[triage_task],
                    process=Process.hierarchical,
                    manager_llm=get_llm(model=cfg.groq_manager_model, temperature=0.1),
                    verbose=False,
                )
            else:
                crew = Crew(
                    agents=[cm_agent],
                    tasks=[triage_task],
                    process=Process.sequential,
                    verbose=False,
                )

            result = crew.kickoff()
            triage = (
                result.pydantic
                if isinstance(result.pydantic, CommentTriageOutput)
                else CommentTriageOutput.model_validate_json(result.raw)
            )

            # Deterministic security enforcement layer: never rely solely on LLM for injection/sensitivity flags
            scan_by_id: dict[str, SanitizedCommentResult] = {
                c["ig_comment_id"]: c["_scan"] for c in self.state.raw_comments
            }
            raw_by_id: dict[str, dict[str, Any]] = {
                c["ig_comment_id"]: c for c in self.state.raw_comments
            }
            enforced_drafts: list[CommentReplyDraft] = []
            for d in triage.drafts:
                scan = scan_by_id.get(d.ig_comment_id)
                if scan:
                    if scan.prompt_injection_detected:
                        d.prompt_injection_detected = True
                        d.needs_human_review = True
                        d.sentiment = "spam"
                        d.flag_reason = (
                            d.flag_reason
                            or f"Prompt injection detected ({', '.join(scan.injection_reasons)})."
                        )
                    if scan.is_sensitive:
                        d.is_sensitive = True
                        d.needs_human_review = True
                        d.sentiment = "sensitive"
                        d.flag_reason = (
                            d.flag_reason
                            or f"Sensitive topic detected ({', '.join(scan.sensitivity_reasons)})."
                        )
                    if d.sentiment == "negative":
                        d.needs_human_review = True
                enforced_drafts.append(d)

            triage.drafts = enforced_drafts
            triage.flagged_count = sum(1 for d in enforced_drafts if d.needs_human_review)
            triage.injection_attempts_blocked = sum(
                1 for d in enforced_drafts if d.prompt_injection_detected
            )
            self.state.triage = triage

            ws = get_runtime_config().workspace_id
            with get_session(cfg.database_url) as session:
                for d in enforced_drafts:
                    raw = raw_by_id.get(d.ig_comment_id, {})
                    existing = session.scalar(
                        select(CommentRecord).where(
                            CommentRecord.workspace_id == ws,
                            CommentRecord.ig_comment_id == d.ig_comment_id,
                        )
                    )
                    status_val = (
                        CommentStatus.FLAGGED.value
                        if d.needs_human_review
                        else CommentStatus.PENDING.value
                    )
                    if existing:
                        existing.sentiment = d.sentiment
                        existing.is_sensitive = d.is_sensitive
                        existing.prompt_injection_detected = d.prompt_injection_detected
                        existing.needs_human_review = d.needs_human_review
                        existing.flag_reason = d.flag_reason
                        existing.suggested_reply = d.suggested_reply
                        existing.status = status_val
                        existing.run_id = self.state.run_id
                    else:
                        session.add(
                            CommentRecord(
                                workspace_id=ws,
                                ig_comment_id=d.ig_comment_id,
                                ig_media_id=raw.get("ig_media_id", "dry_media_001"),
                                username=d.username,
                                comment_text=raw.get("text", d.original_text_excerpt),
                                sentiment=d.sentiment,
                                is_sensitive=d.is_sensitive,
                                prompt_injection_detected=d.prompt_injection_detected,
                                needs_human_review=d.needs_human_review,
                                flag_reason=d.flag_reason,
                                suggested_reply=d.suggested_reply,
                                status=status_val,
                                human_approved=False,
                                run_id=self.state.run_id,
                            )
                        )
                session.commit()
            return triage
        finally:
            reset_trace_context(token)


def run_engage_flow(media_id: Optional[str] = None) -> EngageState:
    """Execute EngageFlow synchronously and return final state."""
    flow = EngageFlow(initial_state=EngageState(media_id=media_id))
    flow.kickoff()
    return flow.state
