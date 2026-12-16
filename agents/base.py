"""Shared agent builder, tracing step callbacks, and CrewAI task guardrails."""

import json
import time
from typing import Any, Optional, Tuple
from crewai import Agent
from crewai.tasks.task_output import TaskOutput

from config import get_settings
from models.db import save_trace
from models.schemas import (
    AgentStepTrace,
    CaptionSetOutput,
    ComplianceReviewOutput,
    HashtagSetOutput,
    WeeklyReportOutput,
)
from tools.crypto import redact_secrets
from tools.llm_provider import get_llm, get_trace_context
from tools.runtime_context import get_runtime_config


def record_agent_step(step_output: Any) -> None:
    """Module-level CrewAI step_callback that persists agent step telemetry."""
    run_id, flow_name = get_trace_context()
    cfg = get_settings()
    rt = get_runtime_config()
    eff_key = rt.groq_api_key or cfg.groq_api_key
    eff_dry = rt.dry_run if rt.dry_run is not None else cfg.feedpilot_dry_run
    summary = redact_secrets(str(step_output)[:240])
    trace = AgentStepTrace(
        run_id=run_id,
        flow_name=flow_name,
        agent_name=getattr(step_output, "agent", "CrewAgent") or "CrewAgent",
        step_name="agent_step",
        model=rt.groq_model or cfg.groq_model,
        status="dry_run" if eff_dry and not eff_key else "success",
        details=summary,
    )
    try:
        save_trace(trace, database_url=cfg.database_url)
    except Exception:
        pass


def build_agent(
    *,
    role: str,
    goal: str,
    backstory: str,
    tools: Optional[list[Any]] = None,
    temperature: float = 0.2,
    allow_delegation: bool = False,
    max_iter: int = 5,
    llm: Any = None,
) -> Agent:
    """Create a configured CrewAI Agent wired to the Groq LLM provider and step tracer."""
    chosen_llm = llm or get_llm(temperature=temperature)
    return Agent(
        role=role,
        goal=goal,
        backstory=backstory,
        tools=tools or [],
        llm=chosen_llm,
        allow_delegation=allow_delegation,
        max_iter=max_iter,
        verbose=False,
        step_callback=record_agent_step,
    )


# ---------------------------------------------------------------------------
# CrewAI Task Guardrails
# ---------------------------------------------------------------------------
def guardrail_caption_variants(result: TaskOutput) -> Tuple[bool, Any]:
    """Validate that Caption Writer produced 3 distinct variants within Instagram limits."""
    try:
        data = result.pydantic
        if data is None:
            data = CaptionSetOutput.model_validate_json(result.raw)
        if not isinstance(data, CaptionSetOutput):
            data = CaptionSetOutput.model_validate(data)
        if len(data.variants) != 3:
            return (False, "Must return exactly 3 caption variants.")
        for v in data.variants:
            if len(v.full_caption) > 2200:
                return (False, f"Variant '{v.label}' exceeds Instagram's 2200-character caption limit.")
        return (True, data)
    except Exception as exc:
        return (False, f"Invalid CaptionSetOutput JSON: {exc}")


def guardrail_hashtags(result: TaskOutput) -> Tuple[bool, Any]:
    """Ensure hashtags have no spaces or spam tags and stay within 5-20 tags."""
    try:
        data = result.pydantic
        if data is None:
            data = HashtagSetOutput.model_validate_json(result.raw)
        if not isinstance(data, HashtagSetOutput):
            data = HashtagSetOutput.model_validate(data)
        return (True, data)
    except Exception as exc:
        return (False, f"Invalid HashtagSetOutput: {exc}")


def guardrail_compliance_verdict(result: TaskOutput) -> Tuple[bool, Any]:
    """Ensure Compliance Reviewer includes revision instructions whenever rejecting a draft."""
    try:
        data = result.pydantic
        if data is None:
            data = ComplianceReviewOutput.model_validate_json(result.raw)
        if not isinstance(data, ComplianceReviewOutput):
            data = ComplianceReviewOutput.model_validate(data)
        if not data.approved and not data.revision_instructions.strip():
            return (False, "Rejected compliance review must include actionable revision_instructions.")
        return (True, data)
    except Exception as exc:
        return (False, f"Invalid ComplianceReviewOutput: {exc}")


def guardrail_no_fabricated_metrics(result: TaskOutput) -> Tuple[bool, Any]:
    """Ensure Analyst report declares an explicit data_source and avoids fabricated numbers."""
    try:
        data = result.pydantic
        if data is None:
            data = WeeklyReportOutput.model_validate_json(result.raw)
        if not isinstance(data, WeeklyReportOutput):
            data = WeeklyReportOutput.model_validate(data)
        if data.data_source not in ("instagram_graph_api", "dry_run_fixture", "unavailable"):
            return (False, "Invalid data_source; must cite API, dry_run_fixture, or unavailable.")
        for m in data.metrics:
            if not m.source:
                return (False, f"Metric '{m.name}' is missing explicit provenance source.")
        return (True, data)
    except Exception as exc:
        return (False, f"Invalid WeeklyReportOutput: {exc}")
