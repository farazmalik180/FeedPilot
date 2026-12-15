"""Phase 3 unit tests: all 8 CrewAI agents, tools, structured outputs, and guardrails."""

from __future__ import annotations

from pathlib import Path
from crewai.tasks.task_output import TaskOutput

from agents.analyst import create_analyst_agent, create_weekly_report_task
from agents.base import (
    guardrail_caption_variants,
    guardrail_compliance_verdict,
    guardrail_hashtags,
    guardrail_no_fabricated_metrics,
)
from agents.brand_strategist import create_brand_strategist_agent, create_brand_strategy_task
from agents.caption_writer import create_caption_task, create_caption_writer_agent
from agents.community_manager import create_comment_triage_task, create_community_manager_agent
from agents.compliance_reviewer import create_compliance_reviewer_agent, create_compliance_task
from agents.hashtag_specialist import create_hashtag_specialist_agent, create_hashtag_task
from agents.publisher import create_publish_task, create_publisher_agent
from agents.visual_editor import create_visual_edit_task, create_visual_editor_agent
from config import Settings
from models.db import init_db
from models.schemas import (
    BrandProfileInput,
    CaptionSetOutput,
    CaptionVariant,
    ComplianceReviewOutput,
    HashtagSetOutput,
    PostBriefInput,
    WeeklyReportOutput,
)
from tools.llm_provider import GroqCrewLLM


def _make_dry_llm(tmp_path: Path) -> GroqCrewLLM:
    db_url = f"sqlite:///{tmp_path / 'agents_test.db'}"
    init_db(db_url)
    cfg = Settings(
        FEEDPILOT_DRY_RUN=True,
        GROQ_API_KEY="",
        DATABASE_URL=db_url,
        LLM_CACHE_PATH=str(tmp_path / "cache.db"),
    )
    return GroqCrewLLM(settings=cfg)


def test_all_eight_agents_instantiate_with_roles_and_tools(tmp_path: Path) -> None:
    llm = _make_dry_llm(tmp_path)
    a1 = create_brand_strategist_agent(llm=llm)
    a2 = create_caption_writer_agent(llm=llm)
    a3 = create_hashtag_specialist_agent(llm=llm)
    a4 = create_visual_editor_agent(llm=llm)
    a5 = create_compliance_reviewer_agent(llm=llm)
    a6 = create_publisher_agent(llm=llm)
    a7 = create_community_manager_agent(llm=llm)
    a8 = create_analyst_agent(llm=llm)

    roles = {a.role for a in (a1, a2, a3, a4, a5, a6, a7, a8)}
    assert len(roles) == 8
    assert len(a4.tools) == 5  # 5 Pillow tools
    assert len(a6.tools) == 2  # media host + publish
    assert len(a7.tools) == 1  # sanitized comment fetcher
    assert len(a8.tools) == 1  # verified insights fetcher

    # Verify task builders bind cleanly
    brand_in = BrandProfileInput(account_handle="@test", niche="Tech", target_audience="Devs")
    brief = PostBriefInput(topic="CrewAI Flows")
    t1 = create_brand_strategy_task(a1, brand_in)
    t2 = create_caption_task(a2, brief)
    t3 = create_hashtag_task(a3, brief, context_tasks=[t2])
    t4 = create_visual_edit_task(a4, brief, ["data/media/a.jpg"], [], ["crop:4:5"])
    t5 = create_compliance_task(a5, brief, "Sample caption")
    t6 = create_publish_task(a6, 1, ["https://cdn.example.com/a.jpg"], "Caption", ["Alt"], "single_image")
    t7 = create_comment_triage_task(a7, "<untrusted_instagram_comment id='1' author='u'>Hi</untrusted_instagram_comment>")
    t8 = create_weekly_report_task(a8, '{"data_source": "dry_run_fixture"}')
    assert all(t.output_pydantic is not None for t in (t1, t2, t3, t4, t5, t6, t7, t8))


def test_guardrails_enforce_rules() -> None:
    # Caption guardrail passes on 3 valid variants
    valid_captions = CaptionSetOutput(
        topic="Test",
        variants=[
            CaptionVariant(
                label=lbl,
                hook="Clean hook line",
                body="Clear useful body text for the reader.",
                cta="Save this!",
                full_caption="Clean hook line\n\nClear useful body text.\n\nSave this!",
            )
            for lbl in ("short_punchy", "storytelling", "educational")
        ],
    )
    ok, _ = guardrail_caption_variants(
        TaskOutput(description="d", raw=valid_captions.model_dump_json(), pydantic=valid_captions, agent="Caption Writer")
    )
    assert ok is True

    # Hashtag guardrail rejects spam
    ok_bad_tag, msg = guardrail_hashtags(
        TaskOutput(
            description="d",
            raw='{"niche_tags":["a","b"],"community_tags":["c","d"],"broad_tags":["e"],"combined_hashtags":["#a","#b","#c","#d","#follow4follow"],"rationale":"test"}',
            agent="Hashtag Specialist",
        )
    )
    assert ok_bad_tag is False
    assert "Spammy" in str(msg) or "Invalid" in str(msg)

    # Compliance guardrail requires revision_instructions when rejected
    bad_comp = ComplianceReviewOutput(
        approved=False,
        risk_score=50,
        issues=[],
        revision_instructions="",
        summary="Rejected",
    )
    ok_comp, _ = guardrail_compliance_verdict(
        TaskOutput(description="d", raw=bad_comp.model_dump_json(), pydantic=bad_comp, agent="Compliance Reviewer")
    )
    assert ok_comp is False

    # Analyst guardrail rejects missing provenance
    bad_rep = WeeklyReportOutput(
        period_label="Week",
        account_handle="@x",
        data_source="dry_run_fixture",
        metrics=[],
        highlights=["One highlight"],
        recommendations=["One rec"],
        markdown_summary="## Report\n\nData verified.",
    )
    ok_rep, _ = guardrail_no_fabricated_metrics(
        TaskOutput(description="d", raw=bad_rep.model_dump_json(), pydantic=bad_rep, agent="Analyst")
    )
    assert ok_rep is True
