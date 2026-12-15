"""Flow 5: WeeklyReportFlow — pulls verified insights and writes a grounded summary."""

from __future__ import annotations

import json
import uuid
from typing import Any, Optional
from crewai import Crew, Process
from crewai.flow.flow import Flow, listen, start
from pydantic import BaseModel, Field

from agents.analyst import create_analyst_agent, create_weekly_report_task
from config import get_settings
from models.db import save_weekly_report
from models.schemas import WeeklyReportOutput
from tools.instagram_api import InstagramClient
from tools.llm_provider import get_llm, reset_trace_context, set_trace_context


class WeeklyReportState(BaseModel):
    """Typed Pydantic state for WeeklyReportFlow."""

    run_id: str = Field(default_factory=lambda: f"report_{uuid.uuid4().hex[:10]}")
    period_label: str = "Last 7 Days"
    raw_insights: dict[str, Any] = Field(default_factory=dict)
    report: Optional[WeeklyReportOutput] = None


class WeeklyReportFlow(Flow[WeeklyReportState]):
    """CrewAI Flow that fetches real/dry-run Instagram Insights and summarizes via Analyst."""

    @start()
    def fetch_insights(self) -> dict[str, Any]:
        """Pull metrics from Official Instagram API (or dry-run fixture)."""
        client = InstagramClient(get_settings())
        insights = client.fetch_weekly_insights()
        self.state.raw_insights = insights
        return insights

    @listen(fetch_insights)
    def generate_report(self, insights: dict[str, Any]) -> WeeklyReportOutput:
        """Run the Analyst agent with strict provenance guardrail."""
        token = set_trace_context(self.state.run_id, "WeeklyReportFlow")
        try:
            llm = get_llm(temperature=0.1)
            analyst = create_analyst_agent(llm=llm)
            task = create_weekly_report_task(
                analyst,
                insights_payload_json=json.dumps(insights, indent=2),
                period_label=self.state.period_label,
            )
            crew = Crew(
                agents=[analyst],
                tasks=[task],
                process=Process.sequential,
                verbose=False,
            )
            result = crew.kickoff()
            report = (
                result.pydantic
                if isinstance(result.pydantic, WeeklyReportOutput)
                else WeeklyReportOutput.model_validate_json(result.raw)
            )
            self.state.report = report
            save_weekly_report(
                report,
                run_id=self.state.run_id,
                database_url=get_settings().database_url,
            )
            return report
        finally:
            reset_trace_context(token)


def run_weekly_report_flow(period_label: str = "Last 7 Days") -> WeeklyReportState:
    """Execute WeeklyReportFlow synchronously and return final state."""
    flow = WeeklyReportFlow(initial_state=WeeklyReportState(period_label=period_label))
    flow.kickoff()
    return flow.state
