"""Flow 2: CreatePostFlow — Pillow visual prep, Caption Writer <-> Compliance Reviewer loop (max 2), Hashtags & Visual metadata."""

from __future__ import annotations

import json
import uuid
from typing import Optional
from crewai import Crew, Process
from crewai.flow.flow import Flow, listen, or_, router, start
from pydantic import BaseModel, Field

from agents.caption_writer import create_caption_task, create_caption_writer_agent
from agents.compliance_reviewer import create_compliance_reviewer_agent, create_compliance_task
from agents.hashtag_specialist import create_hashtag_specialist_agent, create_hashtag_task
from agents.visual_editor import create_visual_edit_task, create_visual_editor_agent
from config import get_settings
from models.db import PostRecord, get_latest_brand_profile, get_session, get_workspace_settings
from models.schemas import (
    BrandProfileOutput,
    CaptionSetOutput,
    ComplianceReviewOutput,
    HashtagSetOutput,
    PostBriefInput,
    PostStatus,
    VisualEditOutput,
)
from tools.image_gen import build_image_prompt, generate_free_ai_image
from tools.llm_provider import get_llm, reset_trace_context, set_trace_context
from tools.reel_animator import create_animated_reel
from tools.runtime_context import get_runtime_config
from tools.visual_engine import (
    add_text_overlay,
    add_watermark,
    adjust_brightness_contrast,
    crop_to_aspect_ratio,
    resize_image,
)

MAX_COMPLIANCE_REVISIONS = 2


def _draft_reel_narration(
    topic: str,
    goal: str,
    language: str,
    eff_dry: bool,
    has_groq_key: bool,
) -> str:
    """Draft a crisp 20-25 word spoken voiceover script for animated Reels."""
    fallback = (
        f"{topic}. "
        "Autonomous AI agents perceive context, plan steps, and take real action across your workflow. "
        "Follow for daily practical AI insights."
    )
    if eff_dry or not has_groq_key:
        return fallback
    try:
        resp = get_llm(temperature=0.4).call(
            [
                {
                    "role": "system",
                    "content": (
                        "Write a natural 20 to 25 word spoken Instagram Reel voiceover script in the requested language. "
                        "Return ONLY plain spoken sentences with no hashtags, emojis, or stage directions."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Language: {language}\nTopic: {topic}\nGoal: {goal}",
                },
            ]
        )
        cleaned = str(resp).strip().strip('"').strip("'")
        if cleaned and not cleaned.startswith("{"):
            return cleaned[:320]
    except Exception:
        pass
    return fallback


class CreatePostState(BaseModel):
    """Typed Pydantic state for CreatePostFlow."""

    run_id: str = Field(default_factory=lambda: f"post_{uuid.uuid4().hex[:10]}")
    brief: PostBriefInput
    brand_profile: Optional[BrandProfileOutput] = None
    processed_image_paths: list[str] = Field(default_factory=list)
    operations_applied: list[str] = Field(default_factory=list)
    caption_set: Optional[CaptionSetOutput] = None
    compliance_review: Optional[ComplianceReviewOutput] = None
    revision_count: int = 0
    hashtag_set: Optional[HashtagSetOutput] = None
    visual_output: Optional[VisualEditOutput] = None
    post_id: Optional[int] = None


class CreatePostFlow(Flow[CreatePostState]):
    """CrewAI Flow orchestrating post drafting, bounded compliance revision, hashtags, and visuals."""

    @start()
    def prepare_visuals_and_context(self) -> str:
        """Load brand profile, generate free AI visuals when unprovided, and apply Pillow edits."""
        cfg = get_settings()
        rt = get_runtime_config()
        eff_dry = rt.dry_run if rt.dry_run is not None else cfg.feedpilot_dry_run
        self.state.brand_profile = get_latest_brand_profile(cfg.database_url)

        raw_paths = list(self.state.brief.image_paths)
        ops: list[str] = []
        ratio = self.state.brief.aspect_ratio.value

        if self.state.brief.post_format == "reel":
            ws_settings = get_workspace_settings(cfg.database_url, rt.workspace_id)
            niche = ws_settings.get("niche") or cfg.feedpilot_default_niche
            if not raw_paths:
                scene_cues = [
                    "futuristic AI agent core architecture, glowing neural nodes, clean 3D studio render",
                    "autonomous AI software agent orchestrating tools and workflows on holographic displays",
                    "next-generation multi-agent collaboration in a sleek modern tech workspace",
                ]
                scene_srcs: list[str] = []
                for idx_s, cue in enumerate(scene_cues):
                    sc_prompt = build_image_prompt(
                        f"{self.state.brief.topic} — {cue}",
                        niche=niche,
                        overlay_text="",
                    )
                    sp, src_tag = generate_free_ai_image(
                        sc_prompt,
                        f"{cfg.local_media_dir}/reel_scene_{self.state.run_id}_{idx_s + 1}.jpg",
                        aspect_ratio="9:16",
                        dry_run=eff_dry,
                        seed=101 + idx_s * 101,
                        subtitle=f"AI Agents Scene {idx_s + 1}",
                    )
                    raw_paths.append(sp)
                    scene_srcs.append(src_tag)
                ops.append(f"image_gen:{scene_srcs[0]}")
            else:
                ops.append("uploaded_reel_scenes")

            topic_short = self.state.brief.topic.strip()
            scene_captions = [
                topic_short[:48] or "How AI Agents Work",
                "Real-World Workflows",
                "The Autonomous Future",
            ]
            narration = _draft_reel_narration(
                topic=topic_short or "How AI Agents Work",
                goal=self.state.brief.goal,
                language=self.state.brief.language,
                eff_dry=eff_dry,
                has_groq_key=bool(rt.groq_api_key or cfg.groq_api_key),
            )
            reel_mp4 = create_animated_reel(
                scene_paths=raw_paths,
                scene_captions=scene_captions,
                output_path=f"{cfg.local_media_dir}/reel_{self.state.run_id}.mp4",
                watermark_text=self.state.brief.watermark_text,
                seconds_per_scene=0.5 if eff_dry else 2.5,
                fps=12 if eff_dry else 24,
                narration_text=narration,
                language=self.state.brief.language,
                enable_tts=not eff_dry,
            )
            ops.append("reel_animation:9x16_mp4")
            ops.append("reel_audio:voiceover_and_ambient" if not eff_dry else "reel_audio:ambient_synth")
            self.state.processed_image_paths = [reel_mp4]
            self.state.operations_applied = ops
            return self.state.run_id

        if not raw_paths:
            ws_settings = get_workspace_settings(cfg.database_url, rt.workspace_id)
            niche = ws_settings.get("niche") or cfg.feedpilot_default_niche
            prompt_text = build_image_prompt(
                self.state.brief.topic,
                niche=niche,
                overlay_text=self.state.brief.overlay_text or "",
            )
            if self.state.brief.post_format == "carousel":
                p1, src1 = generate_free_ai_image(
                    prompt_text,
                    f"{cfg.local_media_dir}/gen_{self.state.run_id}_1.jpg",
                    aspect_ratio=ratio,
                    dry_run=eff_dry,
                    seed=101,
                    subtitle="FeedPilot Carousel Slide 1",
                )
                p2, _ = generate_free_ai_image(
                    f"{prompt_text}, second angle variation",
                    f"{cfg.local_media_dir}/gen_{self.state.run_id}_2.jpg",
                    aspect_ratio=ratio,
                    dry_run=eff_dry,
                    seed=202,
                    subtitle="FeedPilot Carousel Slide 2",
                )
                raw_paths = [p1, p2]
                ops.append(f"image_gen:{src1}")
            else:
                p1, src1 = generate_free_ai_image(
                    prompt_text,
                    f"{cfg.local_media_dir}/gen_{self.state.run_id}.jpg",
                    aspect_ratio=ratio,
                    dry_run=eff_dry,
                    subtitle="FeedPilot Studio Asset",
                )
                raw_paths = [p1]
                ops.append(f"image_gen:{src1}")

        processed: list[str] = []
        for idx, img_path in enumerate(raw_paths):
            cur = crop_to_aspect_ratio(img_path, ratio=ratio, output_dir=cfg.local_media_dir)
            cur = resize_image(cur, width=1080, output_dir=cfg.local_media_dir)
            cur = adjust_brightness_contrast(
                cur, brightness=1.02, contrast=1.05, output_dir=cfg.local_media_dir
            )
            if self.state.brief.overlay_text:
                cur = add_text_overlay(
                    cur,
                    text=self.state.brief.overlay_text,
                    position="bottom",
                    output_dir=cfg.local_media_dir,
                )
            if self.state.brief.watermark_text:
                cur = add_watermark(
                    cur,
                    watermark_text=self.state.brief.watermark_text,
                    output_dir=cfg.local_media_dir,
                )
            processed.append(cur)
            if idx == 0:
                ops.extend([f"crop:{ratio}", "resize:1080", "enhance:b=1.02,c=1.05"])
                if self.state.brief.overlay_text:
                    ops.append("text_overlay")
                if self.state.brief.watermark_text:
                    ops.append("watermark")

        self.state.processed_image_paths = processed
        self.state.operations_applied = ops
        return self.state.run_id

    @listen(prepare_visuals_and_context)
    def draft_and_audit_initial(self, _run_id: str) -> ComplianceReviewOutput:
        """Draft initial 3 captions and run initial Compliance Reviewer pass."""
        token = set_trace_context(self.state.run_id, "CreatePostFlow")
        try:
            llm = get_llm(temperature=0.3)
            writer = create_caption_writer_agent(llm=llm)
            reviewer = create_compliance_reviewer_agent(llm=get_llm(temperature=0.0))

            caption_task = create_caption_task(
                writer, self.state.brief, brand_profile=self.state.brand_profile
            )
            writer_crew = Crew(
                agents=[writer], tasks=[caption_task], process=Process.sequential, verbose=False
            )
            cap_res = writer_crew.kickoff()
            captions = (
                cap_res.pydantic
                if isinstance(cap_res.pydantic, CaptionSetOutput)
                else CaptionSetOutput.model_validate_json(cap_res.raw)
            )
            self.state.caption_set = captions

            captions_text = "\n\n".join(
                f"[{v.label}] {v.full_caption}" for v in captions.variants
            )
            comp_task = create_compliance_task(
                reviewer,
                self.state.brief,
                caption_text_for_review=captions_text,
                brand_profile=self.state.brand_profile,
            )
            comp_crew = Crew(
                agents=[reviewer], tasks=[comp_task], process=Process.sequential, verbose=False
            )
            comp_res = comp_crew.kickoff()
            review = (
                comp_res.pydantic
                if isinstance(comp_res.pydantic, ComplianceReviewOutput)
                else ComplianceReviewOutput.model_validate_json(comp_res.raw)
            )
            self.state.compliance_review = review
            return review
        finally:
            reset_trace_context(token)

    @router(draft_and_audit_initial)
    def route_after_compliance(self) -> str:
        """Branch to revision loop if Compliance Reviewer rejected the draft."""
        if self.state.compliance_review and self.state.compliance_review.approved:
            return "compliance_passed"
        return "needs_revision"

    @listen("needs_revision")
    def run_revision_loop(self) -> str:
        """Send rejected draft back to Caption Writer up to MAX_COMPLIANCE_REVISIONS (2) times."""
        token = set_trace_context(self.state.run_id, "CreatePostFlow")
        try:
            writer = create_caption_writer_agent(llm=get_llm(temperature=0.25))
            reviewer = create_compliance_reviewer_agent(llm=get_llm(temperature=0.0))

            while (
                self.state.revision_count < MAX_COMPLIANCE_REVISIONS
                and self.state.compliance_review is not None
                and not self.state.compliance_review.approved
            ):
                self.state.revision_count += 1
                feedback = self.state.compliance_review.revision_instructions
                rev_task = create_caption_task(
                    writer,
                    self.state.brief,
                    brand_profile=self.state.brand_profile,
                    revision_feedback=feedback,
                )
                cap_res = Crew(
                    agents=[writer], tasks=[rev_task], process=Process.sequential, verbose=False
                ).kickoff()
                captions = (
                    cap_res.pydantic
                    if isinstance(cap_res.pydantic, CaptionSetOutput)
                    else CaptionSetOutput.model_validate_json(cap_res.raw)
                )
                self.state.caption_set = captions

                captions_text = "\n\n".join(
                    f"[{v.label}] {v.full_caption}" for v in captions.variants
                )
                comp_task = create_compliance_task(
                    reviewer,
                    self.state.brief,
                    caption_text_for_review=captions_text,
                    brand_profile=self.state.brand_profile,
                )
                comp_res = Crew(
                    agents=[reviewer], tasks=[comp_task], process=Process.sequential, verbose=False
                ).kickoff()
                self.state.compliance_review = (
                    comp_res.pydantic
                    if isinstance(comp_res.pydantic, ComplianceReviewOutput)
                    else ComplianceReviewOutput.model_validate_json(comp_res.raw)
                )
            return "revision_finished"
        finally:
            reset_trace_context(token)

    @listen(or_("compliance_passed", run_revision_loop))
    def generate_hashtags_visuals_and_stage(self) -> int:
        """Run sequential Hashtag Specialist + Visual Editor crew with context passing and stage post for HITL."""
        token = set_trace_context(self.state.run_id, "CreatePostFlow")
        try:
            llm = get_llm(temperature=0.2)
            hashtag_agent = create_hashtag_specialist_agent(llm=llm)
            visual_agent = create_visual_editor_agent(llm=get_llm(temperature=0.1))

            hashtag_task = create_hashtag_task(hashtag_agent, self.state.brief)
            visual_task = create_visual_edit_task(
                visual_agent,
                self.state.brief,
                processed_paths=self.state.processed_image_paths,
                public_urls=[],
                operations_applied=self.state.operations_applied,
                context_tasks=[hashtag_task],
            )
            crew = Crew(
                agents=[hashtag_agent, visual_agent],
                tasks=[hashtag_task, visual_task],
                process=Process.sequential,
                verbose=False,
            )
            crew.kickoff()

            if hashtag_task.output and isinstance(hashtag_task.output.pydantic, HashtagSetOutput):
                self.state.hashtag_set = hashtag_task.output.pydantic
            elif hashtag_task.output:
                self.state.hashtag_set = HashtagSetOutput.model_validate_json(hashtag_task.output.raw)

            if visual_task.output and isinstance(visual_task.output.pydantic, VisualEditOutput):
                self.state.visual_output = visual_task.output.pydantic
            elif visual_task.output:
                self.state.visual_output = VisualEditOutput.model_validate_json(visual_task.output.raw)
            else:
                self.state.visual_output = VisualEditOutput(
                    edited_image_paths=self.state.processed_image_paths,
                    public_urls=[],
                    aspect_ratio=self.state.brief.aspect_ratio,
                    alt_texts=[f"Visual asset for {self.state.brief.topic}"],
                    operations_applied=self.state.operations_applied,
                )

            # Enforce actual processed local paths so downstream preview/publish always uses Pillow outputs
            self.state.visual_output.edited_image_paths = self.state.processed_image_paths
            self.state.visual_output.operations_applied = self.state.operations_applied

            cfg = get_settings()
            captions = self.state.caption_set
            rec_idx = captions.recommended_index if captions else 0
            selected_caption = (
                captions.variants[rec_idx].full_caption if captions else ""
            )
            is_approved_compliance = bool(
                self.state.compliance_review and self.state.compliance_review.approved
            )
            stage_status = (
                PostStatus.PENDING_APPROVAL.value
                if is_approved_compliance
                else PostStatus.REVISION_REQUESTED.value
            )

            with get_session(cfg.database_url) as session:
                rec = PostRecord(
                    workspace_id=get_runtime_config().workspace_id,
                    topic=self.state.brief.topic,
                    post_format=self.state.brief.post_format,
                    status=stage_status,
                    is_sponsored=self.state.brief.is_sponsored,
                    captions_json=captions.model_dump_json() if captions else "{}",
                    selected_variant_index=rec_idx,
                    selected_caption=selected_caption,
                    hashtags_json=json.dumps(
                        self.state.hashtag_set.combined_hashtags if self.state.hashtag_set else []
                    ),
                    image_paths_json=json.dumps(self.state.processed_image_paths),
                    public_urls_json=json.dumps([]),
                    alt_texts_json=json.dumps(self.state.visual_output.alt_texts),
                    compliance_json=(
                        self.state.compliance_review.model_dump_json()
                        if self.state.compliance_review
                        else "{}"
                    ),
                    revision_count=self.state.revision_count,
                    human_approved=False,  # Strict HITL gate
                    scheduled_for=self.state.brief.scheduled_for,
                    run_id=self.state.run_id,
                )
                session.add(rec)
                session.commit()
                session.refresh(rec)
                self.state.post_id = rec.id
                return rec.id
        finally:
            reset_trace_context(token)


def run_create_post_flow(brief: PostBriefInput) -> CreatePostState:
    """Execute CreatePostFlow synchronously and return final state."""
    flow = CreatePostFlow(initial_state=CreatePostState(brief=brief))
    flow.kickoff()
    return flow.state
