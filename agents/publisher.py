"""Agent 6: Publisher — publishes strictly human-approved posts via official Instagram API."""

from __future__ import annotations

import json
from crewai import Agent, Task

from agents.base import build_agent
from models.schemas import PublishResultOutput
from tools.instagram_tools import expose_media_public_url_tool, publish_instagram_post_tool


def create_publisher_agent(llm=None) -> Agent:
    """Instantiate the Publisher agent."""
    return build_agent(
        role="Publisher",
        goal=(
            "Publish ONLY human-approved single-image or carousel posts to Instagram using the "
            "official Business Login for Instagram API, with retries and clear diagnostics."
        ),
        backstory=(
            "You are a release engineer for social publishing. You verify human approval before "
            "touching external APIs, ensure media URLs are publicly reachable, and surface "
            "exact creation IDs or actionable error messages."
        ),
        tools=[expose_media_public_url_tool, publish_instagram_post_tool],
        temperature=0.0,
        llm=llm,
    )


def create_publish_task(
    agent: Agent,
    post_id: int,
    image_urls: list[str],
    caption: str,
    alt_texts: list[str],
    post_format: str,
    dry_plan_only: bool = False,
) -> Task:
    """Build the CrewAI Task to publish (or pre-flight validate) an approved post."""
    action_instruction = (
        "Pre-flight verify the public URLs, caption, and alt texts ONLY — do NOT invoke "
        "publish_instagram_post (ApprovePublishFlow handles the single deterministic API call). "
        "Return PublishResultOutput JSON with status='APPROVED'."
        if dry_plan_only
        else "Return PublishResultOutput JSON with status, ig_media_id, creation_ids, and any error_message."
    )
    return Task(
        description=(
            f"Publish approved Post #{post_id} ({post_format}).\n"
            f"Public Image URLs: {json.dumps(image_urls)}\n"
            f"Alt Texts: {json.dumps(alt_texts)}\n"
            f"Caption:\n{caption}\n\n"
            f"{action_instruction}"
        ),
        expected_output="A PublishResultOutput JSON object.",
        agent=agent,
        output_pydantic=PublishResultOutput,
    )
