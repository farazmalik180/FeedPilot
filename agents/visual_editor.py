"""Agent 4: Visual Editor — processes images with Pillow tools and writes accessibility alt text."""

from __future__ import annotations

from typing import Optional
from crewai import Agent, Task

from agents.base import build_agent
from models.schemas import PostBriefInput, VisualEditOutput
from tools.visual_tools import VISUAL_EDITOR_TOOLS


def create_visual_editor_agent(llm=None) -> Agent:
    """Instantiate the Visual Editor agent with Pillow image tools."""
    return build_agent(
        role="Visual Editor",
        goal=(
            "Prepare Instagram-ready images using Pillow tools (crop to 1:1, 4:5, or 9:16, "
            "resize, brightness/contrast, optional text overlay and watermark) and write "
            "accurate, descriptive alt text for accessibility."
        ),
        backstory=(
            "You are a visual production specialist obsessed with clean framing, legible "
            "overlays, and inclusive alt text. You apply deterministic Pillow edits and verify "
            "every image meets Instagram aspect-ratio and resolution guidelines."
        ),
        tools=VISUAL_EDITOR_TOOLS,
        temperature=0.1,
        llm=llm,
    )


def create_visual_edit_task(
    agent: Agent,
    brief: PostBriefInput,
    processed_paths: list[str],
    public_urls: list[str],
    operations_applied: list[str],
    context_tasks: Optional[list[Task]] = None,
) -> Task:
    """Build the CrewAI Task for visual finalization and alt-text authoring."""
    return Task(
        description=(
            f"Finalize visual metadata and write descriptive alt_texts for {len(processed_paths)} "
            f"processed image(s) for topic '{brief.topic}'.\n"
            f"Aspect Ratio: {brief.aspect_ratio.value}\n"
            f"Edited Image Paths: {processed_paths}\n"
            f"Public URLs: {public_urls}\n"
            f"Operations Applied: {operations_applied}\n"
            "Write one clear, concise alt text per image describing the visual subject and any text overlay."
        ),
        expected_output="A VisualEditOutput JSON object with edited_image_paths, public_urls, aspect_ratio, alt_texts, and operations_applied.",
        agent=agent,
        context=context_tasks or [],
        output_pydantic=VisualEditOutput,
    )
