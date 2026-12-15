"""Flow 1: OnboardingFlow — builds and persists the brand profile and 7-day calendar."""

from __future__ import annotations

import uuid
from typing import Optional
from crewai import Crew, Process
from crewai.flow.flow import Flow, listen, start
from pydantic import BaseModel, Field

from agents.brand_strategist import create_brand_strategist_agent, create_brand_strategy_task
from config import get_settings
from models.db import save_brand_profile
from models.schemas import BrandProfileInput, BrandProfileOutput
from tools.llm_provider import get_llm, reset_trace_context, set_trace_context


class OnboardingState(BaseModel):
    """Typed Pydantic state for OnboardingFlow."""

    run_id: str = Field(default_factory=lambda: f"onboard_{uuid.uuid4().hex[:10]}")
    brand_input: BrandProfileInput
    brand_profile: Optional[BrandProfileOutput] = None


class OnboardingFlow(Flow[OnboardingState]):
    """CrewAI Flow that runs Brand Strategist sequentially and persists the profile."""

    @start()
    def validate_and_prepare(self) -> str:
        """Initialize tracing context and validate onboarding brief."""
        return self.state.brand_input.account_handle

    @listen(validate_and_prepare)
    def generate_strategy(self, account_handle: str) -> BrandProfileOutput:
        """Run the Brand Strategist CrewAI sequential pipeline."""
        token = set_trace_context(self.state.run_id, "OnboardingFlow")
        try:
            llm = get_llm(temperature=0.3)
            strategist = create_brand_strategist_agent(llm=llm)
            task = create_brand_strategy_task(strategist, self.state.brand_input)
            crew = Crew(
                agents=[strategist],
                tasks=[task],
                process=Process.sequential,
                verbose=False,
            )
            result = crew.kickoff()
            profile = (
                result.pydantic
                if isinstance(result.pydantic, BrandProfileOutput)
                else BrandProfileOutput.model_validate_json(result.raw)
            )
            self.state.brand_profile = profile
            save_brand_profile(
                profile,
                niche=self.state.brand_input.niche,
                database_url=get_settings().database_url,
            )
            return profile
        finally:
            reset_trace_context(token)


def run_onboarding_flow(brand_input: BrandProfileInput) -> OnboardingState:
    """Execute OnboardingFlow synchronously and return final state."""
    flow = OnboardingFlow(initial_state=OnboardingState(brand_input=brand_input))
    flow.kickoff()
    return flow.state
