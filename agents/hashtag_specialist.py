"""Agent 3: Hashtag Specialist — curates relevant, non-spammy tiered hashtags."""

from __future__ import annotations

from typing import Optional
from crewai import Agent, Task

from agents.base import build_agent, guardrail_hashtags
from models.schemas import HashtagSetOutput, PostBriefInput


def create_hashtag_specialist_agent(llm=None) -> Agent:
    """Instantiate the Hashtag Specialist agent."""
    return build_agent(
        role="Hashtag Specialist",
        goal=(
            "Select 8-15 relevant niche, community, and broad hashtags that maximize organic "
            "discovery while strictly avoiding banned or spammy engagement-bait tags."
        ),
        backstory=(
            "You are an Instagram search and discovery specialist. You know that spammy tags "
            "like #follow4follow or #viral hurt distribution, so you build focused tiered sets "
            "grounded in the post topic and caption context."
        ),
        tools=[],
        temperature=0.2,
        llm=llm,
    )


def create_hashtag_task(
    agent: Agent,
    brief: PostBriefInput,
    context_tasks: Optional[list[Task]] = None,
) -> Task:
    """Build the CrewAI Task that generates a HashtagSetOutput."""
    return Task(
        description=(
            f"Generate a relevant, non-spammy hashtag set for an Instagram {brief.post_format} "
            f"about: {brief.topic} (goal: {brief.goal}).\n"
            "Group into niche_tags, community_tags, and broad_tags, and include 5-20 tags in "
            "combined_hashtags. Never use #follow4follow, #like4like, #f4f, #l4l, #followback, or #viral."
        ),
        expected_output="A HashtagSetOutput JSON object with categorized tags and rationale.",
        agent=agent,
        context=context_tasks or [],
        output_pydantic=HashtagSetOutput,
        guardrail=guardrail_hashtags,
        guardrail_max_retries=2,
    )
