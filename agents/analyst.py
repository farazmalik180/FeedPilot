"""Agent 8: Analyst — summarizes verified Instagram insights without ever inventing numbers."""

from __future__ import annotations

from crewai import Agent, Task

from agents.base import build_agent, guardrail_no_fabricated_metrics
from models.schemas import WeeklyReportOutput
from tools.instagram_tools import fetch_verified_insights_tool


def create_analyst_agent(llm=None) -> Agent:
    """Instantiate the Analyst agent."""
    return build_agent(
        role="Analyst",
        goal=(
            "Pull official Instagram Insights (or dry-run fixture data) and synthesize an honest, "
            "actionable weekly performance summary using ONLY observed numbers."
        ),
        backstory=(
            "You are a rigorous data analyst. You never estimate, extrapolate, or fabricate "
            "metrics. If an endpoint returns no data or lacks insights, you explicitly list it "
            "under missing_metrics."
        ),
        tools=[fetch_verified_insights_tool],
        temperature=0.1,
        llm=llm,
    )


def create_weekly_report_task(
    agent: Agent,
    insights_payload_json: str,
    period_label: str = "Last 7 Days",
) -> Task:
    """Build the CrewAI Task that produces a grounded WeeklyReportOutput."""
    return Task(
        description=(
            f"Create a weekly Instagram performance report for '{period_label}' using ONLY the "
            "verified metrics below. STRICT RULE: Never invent or alter any number.\n\n"
            f"Verified Insights Payload:\n{insights_payload_json}\n\n"
            "Return WeeklyReportOutput JSON with exact metric values, sources, highlights, "
            "recommendations, and a concise markdown_summary."
        ),
        expected_output="A WeeklyReportOutput JSON object grounded strictly in provided metrics.",
        agent=agent,
        output_pydantic=WeeklyReportOutput,
        guardrail=guardrail_no_fabricated_metrics,
        guardrail_max_retries=2,
    )
