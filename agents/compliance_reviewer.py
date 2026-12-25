"""Agent 5: Compliance Reviewer — audits drafts for tone, claims, copyright, and #ad disclosure."""

from __future__ import annotations

from typing import Optional
from crewai import Agent, Task

from agents.base import build_agent, guardrail_compliance_verdict
from models.schemas import BrandProfileOutput, ComplianceReviewOutput, PostBriefInput


def create_compliance_reviewer_agent(llm=None) -> Agent:
    """Instantiate the Compliance Reviewer agent."""
    return build_agent(
        role="Compliance Reviewer",
        goal=(
            "Audit Instagram drafts for brand tone alignment, false or exaggerated claims, "
            "copyright attribution risks, and FTC/platform #ad disclosure rules; reject "
            "non-compliant drafts with specific revision instructions."
        ),
        backstory=(
            "You are a meticulous brand-safety and advertising compliance reviewer. You protect "
            "the creator from misleading claims, uncredited copyrighted material, and missing "
            "#ad disclosures on sponsored posts. You never approve a risky draft."
        ),
        tools=[],
        temperature=0.0,
        llm=llm,
    )


def create_compliance_task(
    agent: Agent,
    brief: PostBriefInput,
    caption_text_for_review: str,
    brand_profile: Optional[BrandProfileOutput] = None,
    context_tasks: Optional[list[Task]] = None,
) -> Task:
    """Build the CrewAI Task that produces a ComplianceReviewOutput verdict."""
    avoid = ", ".join(brand_profile.avoid_list) if brand_profile else "clickbait, unverified claims"
    return Task(
        description=(
            f"Review the following Instagram post draft.\n"
            f"Topic: {brief.topic}\n"
            f"Sponsored Status: {'true' if brief.is_sponsored else 'false'}\n"
            f"Brand Avoid List: {avoid}\n\n"
            f"<draft_captions>\n{caption_text_for_review}\n</draft_captions>\n\n"
            "Check:\n"
            "1. Ad disclosure: when Sponsored Status is true, #ad or #sponsored MUST be clearly present.\n"
            "2. False claims: reject absolute guarantees, miracle medical claims, or get-rich-quick promises.\n"
            "3. Copyright: reject uncredited reposts or copyrighted assets.\n"
            "4. Tone: align with brand voice and reject deceptive bait-and-switch clickbait. "
            "Normal educational Instagram hooks (questions, numbered takeaways, clear practical summaries) "
            "are valid and should be approved when truthful.\n"
            "Only set approved=false when a real policy, disclosure, claim, copyright, or deceptive hype issue exists."
        ),
        expected_output="A ComplianceReviewOutput JSON verdict with approved flag, issues, and revision_instructions.",
        agent=agent,
        context=context_tasks or [],
        output_pydantic=ComplianceReviewOutput,
        guardrail=guardrail_compliance_verdict,
        guardrail_max_retries=2,
    )
