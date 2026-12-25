"""Agent 2: Caption Writer — generates 3 distinct caption variants in the brand voice."""

from __future__ import annotations

from typing import Optional
from crewai import Agent, Task

from agents.base import build_agent, guardrail_caption_variants
from models.schemas import BrandProfileOutput, CaptionSetOutput, PostBriefInput
from tools.runtime_context import get_runtime_config


def create_caption_writer_agent(llm=None) -> Agent:
    """Instantiate the Caption Writer agent."""
    return build_agent(
        role="Caption Writer",
        goal=(
            "Write 3 distinct, scroll-stopping Instagram caption variants (short_punchy, "
            "storytelling, educational) tailored to the brand voice and compliance rules."
        ),
        backstory=(
            "You are an editorial copywriter specializing in clear educational Instagram hooks, clean scannable "
            "micro-stories, and helpful calls to action. You avoid sensationalist clickbait or exaggerated hype, "
            "never make fabricated claims, and always honor sponsorship disclosures (#ad) when required."
        ),
        tools=[],
        temperature=0.4,
        llm=llm,
    )


def create_caption_task(
    agent: Agent,
    brief: PostBriefInput,
    brand_profile: Optional[BrandProfileOutput] = None,
    revision_feedback: Optional[str] = None,
) -> Task:
    """Build the CrewAI Task that generates 3 caption variants."""
    lang = brief.language or get_runtime_config().language or "English"
    voice_ctx = (
        f"Brand Voice: {', '.join(brand_profile.voice_guidelines)}\n"
        f"Avoid: {', '.join(brand_profile.avoid_list)}\n"
        if brand_profile
        else "Brand Voice: Clear, authentic, and helpful.\n"
    )
    sponsored_line = (
        f"Sponsored: true (Partner: {brief.sponsored_partner or 'Partner'}). "
        "MANDATORY: Include #ad clearly at the start of every caption variant.\n"
        if brief.is_sponsored
        else "Sponsored: false\n"
    )
    revision_block = (
        f"\nCOMPLIANCE FEEDBACK TO FIX (MANDATORY):\n{revision_feedback}\n"
        if revision_feedback
        else ""
    )
    return Task(
        description=(
            f"Topic: {brief.topic}\n"
            f"Target Output Language: {lang}\n"
            f"Goal: {brief.goal}\n"
            f"Format: {brief.post_format}\n"
            f"{sponsored_line}"
            f"{voice_ctx}"
            f"{revision_block}\n"
            f"Write all hooks, bodies, CTAs, and full_captions naturally in {lang}. "
            "Keep the tone truthful, calm, practical, and free of clickbait, fake urgency, or unverified claims. "
            "NEVER invent percentages, statistics, durations, or benchmark numbers (such as '40% faster' or 'saved 3 hours') "
            "unless those exact figures were explicitly provided in the topic; explain real-world impact qualitatively instead. "
            "Generate exactly 3 variants labeled 'short_punchy', 'storytelling', and 'educational'. "
            "Keep every full_caption under 2200 characters."
        ),
        expected_output=(
            "A CaptionSetOutput JSON object with 3 variants and recommended_index."
        ),
        agent=agent,
        output_pydantic=CaptionSetOutput,
        guardrail=guardrail_caption_variants,
        guardrail_max_retries=2,
    )
