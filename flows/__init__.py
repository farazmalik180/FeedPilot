"""CrewAI Flow orchestration pipelines for FeedPilot."""

from flows.approve_publish_flow import (
    ApprovePublishFlow,
    run_approve_publish_flow,
    run_due_scheduled_posts,
)
from flows.chat_flow import ChatCopilotFlow, run_chat_copilot_flow
from flows.create_post_flow import CreatePostFlow, run_create_post_flow
from flows.engage_flow import EngageFlow, run_engage_flow
from flows.onboarding_flow import OnboardingFlow, run_onboarding_flow
from flows.weekly_report_flow import WeeklyReportFlow, run_weekly_report_flow

__all__ = [
    "ApprovePublishFlow",
    "ChatCopilotFlow",
    "CreatePostFlow",
    "EngageFlow",
    "OnboardingFlow",
    "WeeklyReportFlow",
    "run_approve_publish_flow",
    "run_chat_copilot_flow",
    "run_create_post_flow",
    "run_due_scheduled_posts",
    "run_engage_flow",
    "run_onboarding_flow",
    "run_weekly_report_flow",
]
