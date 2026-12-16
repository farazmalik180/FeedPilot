"""Agent 1: Brand Strategist — defines brand voice, pillars, and a 7-day content calendar."""

from __future__ import annotations

from crewai import Agent, Task

from agents.base import build_agent
from models.schemas import BrandProfileInput, BrandProfileOutput
from tools.runtime_context import get_runtime_config


def create_brand_strategist_agent(llm=None) -> Agent:
    """Instantiate the Brand Strategist agent."""
    return build_agent(
        role="Brand Strategist",
        goal=(
            "Translate the creator's niche, audience, and goals into a coherent brand voice "
            "and a practical 7-day Instagram content calendar."
        ),
        backstory=(
            "You are a senior social brand strategist who helps solo creators and boutique "
            "brands stand out without gimmicks. You align every content pillar to audience "
            "pain points and produce structured, realistic weekly calendars."
        ),
        tools=[],
        temperature=0.3,
        llm=llm,
    )


def create_brand_strategy_task(
    agent: Agent, brand_input: BrandProfileInput
) -> Task:
    """Build the CrewAI Task that generates a BrandProfileOutput."""
    lang = brand_input.language or get_runtime_config().language or "English"
    return Task(
        description=(
            f"Create a complete Instagram brand profile and 7-day content calendar for "
            f"account {brand_input.account_handle}.\n"
            f"Target Output Language: {lang}\n"
            f"Niche: {brand_input.niche}\n"
            f"Target Audience: {brand_input.target_audience}\n"
            f"Tone Keywords: {', '.join(brand_input.tone_keywords)}\n"
            f"Goals: {', '.join(brand_input.goals)}\n"
            f"Forbidden Topics: {', '.join(brand_input.forbidden_topics) or 'None'}\n"
            f"Timezone: {brand_input.posting_timezone}\n\n"
            f"Write positioning_statement, voice_guidelines, and calendar topics/hooks in {lang}. "
            "Return strictly valid JSON matching BrandProfileOutput with 7 calendar days (1..7)."
        ),
        expected_output=(
            "A BrandProfileOutput JSON object containing positioning_statement, "
            "voice_guidelines, content_pillars, avoid_list, and a 7-day calendar."
        ),
        agent=agent,
        output_pydantic=BrandProfileOutput,
    )
