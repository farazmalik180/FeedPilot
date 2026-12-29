"""Flow 2: CreatePostFlow — Pillow visual prep, Caption Writer <-> Compliance Reviewer loop (max 2), Hashtags & Visual metadata."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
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
from tools.infographic_engine import (
    InfographicFeature,
    InfographicNode,
    InfographicSpec,
    InfographicStep,
    render_infographic_carousel_slide2,
    render_infographic_post,
)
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


class ReelScene(BaseModel):
    """Single chapter slide inside a ~1-minute educational Reel."""

    badge: str = Field(..., min_length=2, max_length=32)
    title: str = Field(..., min_length=3, max_length=55)
    takeaway: str = Field(..., min_length=8, max_length=150)
    visual_cue: str = Field(..., min_length=8, max_length=180)


class ReelStoryboard(BaseModel):
    """Structured ~55-60s 8-beat documentary Reel storyboard."""

    narration: str = Field(..., min_length=120, max_length=1800)
    scenes: list[ReelScene] = Field(..., min_length=6, max_length=8)


def _fallback_reel_storyboard(topic: str) -> ReelStoryboard:
    """Deterministic 8-beat fast-cut documentary ~1-minute fallback storyboard."""
    short = (topic or "Autonomous AI Agents").strip()[:48]
    return ReelStoryboard(
        narration=(
            f"Right now, {short} is changing how modern software actually executes behind the scenes. "
            "Traditional chatbots waited passively for every single prompt, answered once, and immediately stopped. "
            "Autonomous agents work very differently because they inspect live context before taking any step. "
            "First, a reasoning loop evaluates system state, conversation history, and clear business objectives. "
            "Next, it breaks one complicated assignment into small, verifiable milestones executed in order. "
            "Each milestone calls live APIs, queries structured databases, reads files, and runs automated tests. "
            "In real engineering teams, specialized planner, writer, compliance, and publisher agents cross-check outputs together. "
            "Strict human approval checkpoints and prompt-injection defenses inspect every draft before anything publishes live. "
            "Follow now for clear daily breakdowns on practical AI engineering workflows."
        ),
        scenes=[
            ReelScene(
                badge="01 / 08  |  HOOK",
                title=short,
                takeaway="Beyond static prompts to autonomous software execution.",
                visual_cue="glowing futuristic AI core awakening in dark 3D obsidian studio",
            ),
            ReelScene(
                badge="02 / 08  |  LIMITS",
                title="Why Chatbots Stopped",
                takeaway="One prompt answered once without memory or real action.",
                visual_cue="minimalist glowing terminal frozen in dark glass cube studio lighting",
            ),
            ReelScene(
                badge="03 / 08  |  PERCEIVE",
                title="Live Context First",
                takeaway="Agents read files, logs, and user intent before acting.",
                visual_cue="luminous sensor streams feeding golden light into neural prism",
            ),
            ReelScene(
                badge="04 / 08  |  PLANNING",
                title="Multi-Step Reasoning",
                takeaway="Big tasks decompose into small verifiable milestones.",
                visual_cue="floating 3D architectural node graph connected by neon indigo lasers",
            ),
            ReelScene(
                badge="05 / 08  |  TOOL USE",
                title="Real API Execution",
                takeaway="APIs, databases, and code tools turn plans into outputs.",
                visual_cue="holographic developer console linking APIs databases and cloud servers",
            ),
            ReelScene(
                badge="06 / 08  |  TEAMWORK",
                title="Specialized Agent Crews",
                takeaway="Writer, reviewer, and publisher agents cross-check each draft.",
                visual_cue="sleek robotic nodes collaborating around glowing holographic table",
            ),
            ReelScene(
                badge="07 / 08  |  SAFETY",
                title="Guardrails & Approval",
                takeaway="Policy checks and human approval prevent costly errors.",
                visual_cue="digital shield cybersecurity verification lock glowing indigo neon",
            ),
            ReelScene(
                badge="08 / 08  |  NEXT",
                title="Always-On Workflows",
                takeaway="Save this breakdown and follow for daily practical AI engineering.",
                visual_cue="modern autonomous workstation glowing sunrise city horizon",
            ),
        ],
    )


def _draft_reel_storyboard(
    topic: str,
    goal: str,
    language: str,
    eff_dry: bool,
    has_groq_key: bool,
) -> ReelStoryboard:
    """Draft an 8-beat fast-cut ~55-60s documentary Reel storyboard via Groq."""
    fallback = _fallback_reel_storyboard(topic)
    if eff_dry or not has_groq_key:
        return fallback
    try:
        resp = get_llm(temperature=0.45).call(
            [
                {
                    "role": "system",
                    "content": (
                        "You script viral, fast-paced 1-minute vertical documentary Reels. "
                        "Write a crisp spoken narration of 135 to 155 words (~55 seconds aloud) in the requested language. "
                        "Open IMMEDIATELY in sentence 1 with a concrete, intriguing real-world hook (never start with 'Ever wondered...'). "
                        "Build through 8 tight beats: Hook -> Old Limit -> How It Works -> Mechanism -> Real Tooling -> Concrete Example -> Twist/Guardrail -> CTA. "
                        "Return plain spoken sentences in `narration` with NO emojis, hashtags, or stage directions. "
                        "Provide 8 matching `scenes` entries, each with a sharp 2-4 word `title`, a concise 8-14 word `takeaway`, "
                        "a short uppercase `badge` like '01 / 08  |  HOOK', and a distinct 3D `visual_cue` matching that exact beat."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Language: {language}\nTopic: {topic}\nGoal: {goal}",
                },
            ],
            response_model=ReelStoryboard,
        )
        if isinstance(resp, ReelStoryboard) and 6 <= len(resp.scenes) <= 8:
            return resp
        return ReelStoryboard.model_validate(resp)
    except Exception:
        return fallback


_INFOGRAPHIC_PATTERN = re.compile(
    r"\b(infographic|diagram|saas|what\s+is|what\s+are|what\s+exactly\s+is|"
    r"explain|workflow\s+automation|architecture|comparison|cheat\s*sheet|connected\s+nodes)\b",
    re.IGNORECASE,
)


def _should_use_infographic(brief: PostBriefInput) -> bool:
    if brief.visual_style == "infographic":
        return True
    if brief.visual_style == "ai_art":
        return False
    return bool(_INFOGRAPHIC_PATTERN.search(f"{brief.topic} {brief.goal}"))


def _fallback_infographic_spec(topic: str, post_format: str) -> InfographicSpec:
    clean = topic.strip() or "AI Automation"
    low = clean.lower()
    if "n8n" in low:
        hub = "n8n"
        h_top, h_acc = "What is", "n8n?"
        sub = "A powerful workflow automation tool to connect, automate and simplify your work."
        nodes = [
            InfographicNode(label="AI Model", icon="brain"),
            InfographicNode(label="Gmail", icon="mail"),
            InfographicNode(label="WhatsApp", icon="chat"),
            InfographicNode(label="Sheets", icon="sheet"),
            InfographicNode(label="Webhooks", icon="webhook"),
        ]
        feats = [
            InfographicFeature(icon="bolt", label="Automate Tasks"),
            InfographicFeature(icon="puzzle", label="Integrate Tools"),
            InfographicFeature(icon="brain", label="Build AI Agents"),
            InfographicFeature(icon="rocket", label="Boost Output"),
        ]
        theme = "magenta"
    else:
        short_hub = " ".join(clean.replace("?", "").split()[:2])[:18] or "AI Hub"
        hub = short_hub
        h_top, h_acc = "Understanding", short_hub
        sub = f"A visual breakdown of how {short_hub} connects tools, context, and automation."
        nodes = [
            InfographicNode(label="LLM Core", icon="brain"),
            InfographicNode(label="Email", icon="mail"),
            InfographicNode(label="Messaging", icon="chat"),
            InfographicNode(label="Database", icon="database"),
            InfographicNode(label="APIs", icon="webhook"),
        ]
        feats = [
            InfographicFeature(icon="bolt", label="Automate Tasks"),
            InfographicFeature(icon="link", label="Connect APIs"),
            InfographicFeature(icon="brain", label="Smart Routing"),
            InfographicFeature(icon="rocket", label="Scale Speed"),
        ]
        theme = "magenta" if any(k in low for k in ("magenta", "pink", "saas", "workflow")) else "indigo"

    return InfographicSpec(
        hub_label=hub,
        nodes=nodes,
        headline_top=h_top,
        headline_accent=h_acc,
        subtitle=sub[:118],
        features=feats,
        cta_pill="Swipe to Learn More ->" if post_format == "carousel" else "Save & Try This ->",
        accent_theme=theme,  # type: ignore[arg-type]
        steps_title=f"How {hub} Works Step-by-Step"[:38],
        steps=[
            InfographicStep(title="1. Trigger Event", detail="Starts automatically from a webhook, form, or schedule."),
            InfographicStep(title="2. Connect Apps", detail="Routes structured JSON smoothly between email, sheets, and APIs."),
            InfographicStep(title="3. AI Decision", detail="Calls an LLM node to classify, summarize, or generate content."),
            InfographicStep(title="4. Deliver Result", detail="Sends final verified outputs across your team tools."),
        ],
    )


def _draft_infographic_spec(
    topic: str,
    goal: str,
    language: str,
    post_format: str,
    eff_dry: bool,
    has_groq_key: bool,
) -> InfographicSpec:
    """Ask Groq for a crisp structured InfographicSpec tailored to the user's topic."""
    fallback = _fallback_infographic_spec(topic, post_format)
    if eff_dry or not has_groq_key:
        return fallback
    try:
        resp = get_llm(temperature=0.25).call(
            [
                {
                    "role": "system",
                    "content": (
                        "Design a clean SaaS Instagram infographic diagram card in JSON matching InfographicSpec.\n"
                        "- `hub_label`: very short core subject name (1-2 words, e.g. 'n8n', 'CrewAI', 'RAG').\n"
                        "- `nodes`: 5 short app/tool/component nodes connecting into the hub (`label` <= 14 chars; pick best matching `icon`).\n"
                        "- `headline_top`: 1-3 words (e.g. 'What is' or 'How it works:').\n"
                        "- `headline_accent`: bold focal 1-2 words (e.g. 'n8n?' or 'AI Agents').\n"
                        "- `subtitle`: 1 concise sentence (10-16 words) explaining it simply.\n"
                        "- `features`: exactly 4 short 2-word takeaways (`label` <= 20 chars).\n"
                        "- `cta_pill`: 'Swipe to Learn More ->' if carousel else a 3-4 word takeaway pill.\n"
                        "- `accent_theme`: 'magenta' if pink/magenta or workflow automation is requested, else 'indigo' or 'emerald'.\n"
                        "- `steps`: 4 concise numbered steps showing how it works."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Language: {language}\nFormat: {post_format}\nTopic: {topic}\nGoal: {goal}",
                },
            ],
            response_model=InfographicSpec,
        )
        if isinstance(resp, InfographicSpec):
            return resp
        return InfographicSpec.model_validate(resp)
    except Exception:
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
            if (
                len(raw_paths) == 1
                and str(raw_paths[0]).lower().endswith(".mp4")
                and Path(raw_paths[0]).exists()
            ):
                ops.append("reel_animation:9x16_mp4")
                ops.append("reel_audio:voiceover_and_ambient" if not eff_dry else "reel_audio:ambient_synth")
                self.state.processed_image_paths = [str(raw_paths[0])]
                self.state.operations_applied = ops
                return self.state.run_id

            ws_settings = get_workspace_settings(cfg.database_url, rt.workspace_id)
            niche = ws_settings.get("niche") or cfg.feedpilot_default_niche
            topic_short = self.state.brief.topic.strip() or "How AI Agents Work"
            storyboard = _draft_reel_storyboard(
                topic=topic_short,
                goal=self.state.brief.goal,
                language=self.state.brief.language,
                eff_dry=eff_dry,
                has_groq_key=bool(rt.groq_api_key or cfg.groq_api_key),
            )

            if not raw_paths:
                def _render_scene(idx_s: int, sc: ReelScene) -> tuple[str, str]:
                    sc_prompt = build_image_prompt(
                        f"{self.state.brief.topic} — {sc.visual_cue}",
                        niche=niche,
                        overlay_text="",
                    )
                    return generate_free_ai_image(
                        sc_prompt,
                        f"{cfg.local_media_dir}/reel_scene_{self.state.run_id}_{idx_s + 1}.jpg",
                        aspect_ratio="9:16",
                        dry_run=eff_dry,
                        seed=101 + idx_s * 101,
                        subtitle=sc.title,
                        background_only=True,
                    )

                with ThreadPoolExecutor(max_workers=2) as pool:
                    results = list(
                        pool.map(
                            lambda pair: _render_scene(pair[0], pair[1]),
                            enumerate(storyboard.scenes),
                        )
                    )
                raw_paths = [p for p, _ in results]
                scene_srcs = [src for _, src in results]
                ops.append(f"image_gen:{scene_srcs[0]}")
            else:
                ops.append("uploaded_reel_scenes")

            n_scenes = len(raw_paths)
            scenes_meta = storyboard.scenes[:n_scenes]
            scene_captions = [s.title for s in scenes_meta]
            scene_subtitles = [s.takeaway for s in scenes_meta]
            scene_badges = [s.badge for s in scenes_meta]

            reel_mp4 = create_animated_reel(
                scene_paths=raw_paths,
                scene_captions=scene_captions,
                scene_subtitles=scene_subtitles,
                scene_badges=scene_badges,
                output_path=f"{cfg.local_media_dir}/reel_{self.state.run_id}.mp4",
                watermark_text=self.state.brief.watermark_text,
                seconds_per_scene=0.45 if eff_dry else 6.8,
                fps=10 if eff_dry else 24,
                width=360 if eff_dry else 1080,
                height=640 if eff_dry else 1920,
                narration_text=storyboard.narration,
                language=self.state.brief.language,
                enable_tts=not eff_dry,
            )
            ops.append("reel_animation:9x16_mp4")
            ops.append("reel_style:documentary_kinetic_subtitles")
            ops.append("reel_audio:voiceover_and_ambient" if not eff_dry else "reel_audio:ambient_synth")
            self.state.processed_image_paths = [reel_mp4]
            self.state.operations_applied = ops
            return self.state.run_id

        if not raw_paths:
            if _should_use_infographic(self.state.brief):
                spec = _draft_infographic_spec(
                    topic=self.state.brief.topic,
                    goal=self.state.brief.goal,
                    language=self.state.brief.language,
                    post_format=self.state.brief.post_format,
                    eff_dry=eff_dry,
                    has_groq_key=bool(rt.groq_api_key or cfg.groq_api_key),
                )
                target_ratio = ratio if ratio in ("4:5", "1:1") else "4:5"
                s1 = render_infographic_post(
                    spec,
                    output_path=f"{cfg.local_media_dir}/infographic_{self.state.run_id}_1.jpg",
                    aspect_ratio=target_ratio,
                    watermark_text=self.state.brief.watermark_text,
                )
                slides = [s1]
                if self.state.brief.post_format == "carousel":
                    s2 = render_infographic_carousel_slide2(
                        spec,
                        output_path=f"{cfg.local_media_dir}/infographic_{self.state.run_id}_2.jpg",
                        aspect_ratio=target_ratio,
                        watermark_text=self.state.brief.watermark_text,
                    )
                    slides.append(s2)
                ops.append("visual_style:infographic")
                ops.append(f"crop:{target_ratio}")
                self.state.processed_image_paths = slides
                self.state.operations_applied = ops
                return self.state.run_id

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
                if self.state.caption_set and self.state.caption_set.variants:
                    prev_excerpt = " | ".join(
                        v.full_caption[:140].replace("\n", " ")
                        for v in self.state.caption_set.variants
                    )
                    feedback = (
                        f"{feedback}\n"
                        "Rewrite calmly with zero clickbait or hype; fix this prior draft:\n"
                        f"{prev_excerpt}"
                    )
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
                    also_share_to_story=self.state.brief.also_share_to_story,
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
