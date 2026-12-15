"""FeedPilot Streamlit Studio — human-in-the-loop multi-agent Instagram manager."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="FeedPilot — Multi-agent Instagram studio",
    page_icon=":material/auto_awesome:",
    layout="wide",
)


def _api_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    with httpx.Client(timeout=60.0) as client:
        resp = client.get(f"{API_BASE_URL}{path}", params=params)
        resp.raise_for_status()
        return resp.json()


def _api_post(path: str, json_body: dict[str, Any] | None = None) -> dict[str, Any]:
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{API_BASE_URL}{path}", json=json_body)
        resp.raise_for_status()
        return resp.json()


def _api_upload(files: list[Any]) -> list[str]:
    multipart = [("files", (f.name, f.getvalue(), f.type or "image/jpeg")) for f in files]
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(f"{API_BASE_URL}/posts/upload", files=multipart)
        resp.raise_for_status()
        return resp.json().get("image_paths", [])


st.title("FeedPilot studio")
st.caption("Multi-agent CrewAI Instagram manager with human-in-the-loop safety gates")

try:
    health = _api_get("/health")
    backend_online = True
except Exception as exc:
    health = {}
    backend_online = False
    st.error(
        f"Cannot reach FastAPI backend at {API_BASE_URL}. Start it with `uvicorn api.main:app --reload`. Details: {exc}",
        title="Backend offline",
    )

if backend_online:
    with st.container(horizontal=True):
        st.metric(
            "Execution mode",
            "DRY-RUN" if health.get("dry_run") else "LIVE",
            border=True,
        )
        st.metric(
            "LLM provider",
            health.get("groq_model", "groq"),
            delta="Groq key active" if health.get("groq_configured") else "Mock fallback",
            delta_color="off",
            border=True,
        )
        st.metric(
            "Instagram API",
            "Connected" if health.get("instagram_configured") else "Dry-run / not linked",
            border=True,
        )
        st.metric(
            "Media host",
            health.get("media_host_backend", "local"),
            border=True,
        )

    section = st.segmented_control(
        "Workspace section",
        [
            "Brand onboarding",
            "Create post",
            "Approval & publish",
            "Comments",
            "Weekly analytics",
            "Agent traces",
        ],
        default="Create post",
        key="nav_section",
    )

    # ------------------------------------------------------------------
    # 1. Brand Onboarding
    # ------------------------------------------------------------------
    if section == "Brand onboarding":
        st.subheader("Brand strategist & 7-day calendar")
        with st.form("onboarding_form"):
            col1, col2 = st.columns(2)
            handle = col1.text_input("Instagram handle", value="@feedpilot_studio")
            niche = col2.text_input("Niche", value="AI engineering & visual creator workflows")
            audience = st.text_input(
                "Target audience", value="Solo builders, indie creators, and technical founders"
            )
            tone_raw = st.text_input("Tone keywords (comma-separated)", value="practical, clear, honest")
            goals_raw = st.text_input("Goals (comma-separated)", value="educate audience, earn saves")
            forbidden_raw = st.text_input("Forbidden topics (comma-separated)", value="hype, clickbait")
            submitted = st.form_submit_button(
                "Run OnboardingFlow", type="primary", icon=":material/explore:"
            )

        if submitted:
            with st.spinner("Running Brand Strategist agent..."):
                payload = {
                    "account_handle": handle.strip(),
                    "niche": niche.strip(),
                    "target_audience": audience.strip(),
                    "tone_keywords": [x.strip() for x in tone_raw.split(",") if x.strip()],
                    "goals": [x.strip() for x in goals_raw.split(",") if x.strip()],
                    "forbidden_topics": [x.strip() for x in forbidden_raw.split(",") if x.strip()],
                }
                res = _api_post("/onboarding", payload)
                st.success(f"Brand profile generated (run {res['run_id']}).")

        existing = _api_get("/brand-profile").get("brand_profile")
        if existing:
            with st.container(border=True):
                st.markdown(f"**Positioning:** {existing['positioning_statement']}")
                st.markdown(f"**Content pillars:** {', '.join(existing['content_pillars'])}")
                st.markdown(f"**Voice guidelines:** {', '.join(existing['voice_guidelines'])}")
                cal_df = pd.DataFrame(existing["seven_day_calendar"])
                st.dataframe(
                    cal_df,
                    alt="7-day Instagram content calendar generated by Brand Strategist",
                )

    # ------------------------------------------------------------------
    # 2. Create Post
    # ------------------------------------------------------------------
    elif section == "Create post":
        st.subheader("Create post studio (Caption Writer + Compliance loop + Visual Editor)")
        with st.form("create_post_form"):
            topic = st.text_input("Post topic", value="5-step checklist for reliable multi-agent workflows")
            col1, col2, col3 = st.columns(3)
            goal = col1.text_input("Goal", value="earn saves and thoughtful comments")
            post_format = col2.selectbox("Format", ["single_image", "carousel"])
            aspect_ratio = col3.selectbox("Aspect ratio", ["4:5", "1:1", "9:16"])

            c1, c2, c3 = st.columns(3)
            is_sponsored = c1.checkbox("Sponsored post (requires #ad)", value=False)
            overlay_text = c2.text_input("Optional image overlay text", value="")
            watermark_text = c3.text_input("Optional watermark text", value="@feedpilot")

            uploaded_files = st.file_uploader(
                "Upload post image(s) (leave empty to auto-generate sample asset in dry-run)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )
            create_btn = st.form_submit_button(
                "Generate draft via CreatePostFlow",
                type="primary",
                icon=":material/edit_note:",
            )

        if create_btn:
            with st.spinner("Running Caption Writer, Compliance Reviewer loop, Hashtag Specialist, and Visual Editor..."):
                image_paths = _api_upload(uploaded_files) if uploaded_files else []
                payload = {
                    "topic": topic,
                    "goal": goal,
                    "post_format": post_format,
                    "is_sponsored": is_sponsored,
                    "image_paths": image_paths,
                    "aspect_ratio": aspect_ratio,
                    "overlay_text": overlay_text or None,
                    "watermark_text": watermark_text or None,
                }
                res = _api_post("/posts/create", payload)
                st.success(
                    f"Post #{res['post']['id']} staged for human approval "
                    f"(compliance revisions: {res['revision_count']}, run: {res['run_id']})."
                )

    # ------------------------------------------------------------------
    # 3. Approval & Publish Queue
    # ------------------------------------------------------------------
    elif section == "Approval & publish":
        st.subheader("Human-in-the-loop approval & publish queue")
        posts = _api_get("/posts").get("posts", [])
        if not posts:
            st.info("No posts staged yet. Create a draft in 'Create post' first.")
        for post in posts:
            pid = post["id"]
            with st.container(border=True):
                top_left, top_right = st.columns([3, 1])
                top_left.markdown(f"### Post #{pid}: {post['topic']}")
                top_right.markdown(
                    f"**Status:** `{post['status']}`  \n"
                    f"**Human approved:** `{post['human_approved']}`  \n"
                    f"**Revisions:** `{post['revision_count']}`"
                )

                compliance = post.get("compliance", {})
                if compliance:
                    if compliance.get("approved"):
                        st.success(f"Compliance: {compliance.get('summary', 'Passed')}")
                    else:
                        st.warning(
                            f"Compliance flagged (risk {compliance.get('risk_score', 0)}/100): "
                            f"{compliance.get('revision_instructions', '')}"
                        )

                img_paths = post.get("image_paths", [])
                alt_texts = post.get("alt_texts", [])
                if img_paths:
                    cols = st.columns(min(3, len(img_paths)))
                    for idx, p in enumerate(img_paths):
                        alt = alt_texts[idx] if idx < len(alt_texts) else f"Post #{pid} visual {idx + 1}"
                        if Path(p).exists():
                            cols[idx % len(cols)].image(p, caption=f"Asset {idx + 1}", alt=alt)

                variants = post.get("captions", {}).get("variants", [])
                if variants:
                    labels = [f"{i}: {v['label']}" for i, v in enumerate(variants)]
                    chosen_idx = st.selectbox(
                        f"Caption variant for Post #{pid}",
                        options=list(range(len(variants))),
                        format_func=lambda i: labels[i],
                        index=min(post.get("selected_variant_index", 0), len(variants) - 1),
                        key=f"var_{pid}",
                    )
                    edited_cap = st.text_area(
                        f"Editable caption for Post #{pid}",
                        value=variants[chosen_idx]["full_caption"],
                        height=140,
                        key=f"cap_{pid}",
                    )
                else:
                    chosen_idx = 0
                    edited_cap = st.text_area(
                        f"Editable caption for Post #{pid}",
                        value=post.get("selected_caption", ""),
                        height=120,
                        key=f"cap_{pid}",
                    )

                st.caption(f"Hashtags: {' '.join(post.get('hashtags', []))}")

                with st.container(horizontal=True):
                    if st.button(
                        "Approve post",
                        key=f"approve_{pid}",
                        type="primary",
                        icon=":material/check_circle:",
                    ):
                        _api_post(
                            f"/posts/{pid}/approve",
                            {
                                "selected_variant_index": chosen_idx,
                                "edited_caption": edited_cap,
                            },
                        )
                        st.rerun()

                    if st.button(
                        "Reject post",
                        key=f"reject_{pid}",
                        icon=":material/cancel:",
                    ):
                        _api_post(f"/posts/{pid}/reject", {"reason": "Rejected in UI"})
                        st.rerun()

                    if st.button(
                        "Publish approved post",
                        key=f"publish_{pid}",
                        disabled=not post.get("human_approved"),
                        icon=":material/send:",
                    ):
                        pub_res = _api_post(f"/posts/{pid}/publish", {})
                        r = pub_res.get("result", {})
                        if r.get("status") == "PUBLISHED":
                            st.success(f"Published! IG Media ID: {r.get('ig_media_id')}")
                        else:
                            st.error(f"Publish failed: {r.get('error_message')}")
                        st.rerun()

                if post.get("ig_media_id"):
                    st.info(f"Published IG Media ID: `{post['ig_media_id']}`")
                if post.get("publish_error"):
                    st.error(f"Publish error: {post['publish_error']}")

    # ------------------------------------------------------------------
    # 4. Comments & Prompt-Injection Guard
    # ------------------------------------------------------------------
    elif section == "Comments":
        st.subheader("Community manager queue (prompt-injection shielded)")
        if st.button("Fetch & triage comments via EngageFlow", type="primary", icon=":material/forum:"):
            with st.spinner("Sanitizing comments and running hierarchical triage..."):
                res = _api_post("/comments/triage", {})
                triage = res.get("triage", {})
                st.success(
                    f"Triaged {len(triage.get('drafts', []))} comments | "
                    f"Flagged: {triage.get('flagged_count', 0)} | "
                    f"Injections blocked: {triage.get('injection_attempts_blocked', 0)}"
                )

        comments = _api_get("/comments").get("comments", [])
        for c in comments:
            cid = c["id"]
            with st.container(border=True):
                st.markdown(
                    f"**@{c['username']}** (`{c['sentiment']}` | status: `{c['status']}`)"
                )
                st.text(c["comment_text"])
                if c.get("prompt_injection_detected"):
                    st.error(
                        f"Prompt injection blocked: {c.get('flag_reason')}",
                        title="Security alert",
                    )
                elif c.get("needs_human_review"):
                    st.warning(
                        f"Flagged for human review: {c.get('flag_reason')}",
                        title="Sensitive comment",
                    )

                reply_box = st.text_input(
                    f"Draft reply to @{c['username']}",
                    value=c["suggested_reply"],
                    key=f"reply_{cid}",
                )
                with st.container(horizontal=True):
                    if st.button(
                        "Approve & send reply",
                        key=f"send_reply_{cid}",
                        type="primary",
                        disabled=c["status"] == "SENT",
                        icon=":material/reply:",
                    ):
                        _api_post(f"/comments/{cid}/approve-reply", {"reply_text": reply_box})
                        st.rerun()
                    if st.button(
                        "Ignore",
                        key=f"ignore_{cid}",
                        disabled=c["status"] in ("SENT", "IGNORED"),
                        icon=":material/visibility_off:",
                    ):
                        _api_post(f"/comments/{cid}/ignore", {})
                        st.rerun()

    # ------------------------------------------------------------------
    # 5. Weekly Analytics
    # ------------------------------------------------------------------
    elif section == "Weekly analytics":
        st.subheader("Analyst weekly report (strictly verified metrics)")
        if st.button("Generate weekly report via WeeklyReportFlow", type="primary", icon=":material/analytics:"):
            with st.spinner("Fetching Instagram Insights..."):
                _api_post("/reports/weekly", {"period_label": "Last 7 Days"})
                st.rerun()

        reports = _api_get("/reports").get("reports", [])
        if reports:
            latest = reports[0]
            st.caption(f"Data source: `{latest['data_source']}` | Account: `{latest['account_handle']}`")
            metrics = latest.get("metrics", [])
            if metrics:
                m_cols = st.columns(len(metrics))
                for i, m in enumerate(metrics):
                    m_cols[i].metric(
                        m["name"].replace("_", " ").title(),
                        m["value"] if m["value"] is not None else "Unavailable",
                        border=True,
                        height="stretch",
                    )
                df_m = pd.DataFrame(metrics)
                if not df_m.empty and df_m["value"].notna().any():
                    st.echarts_chart(
                        {
                            "dataset": {"source": df_m[["name", "value"]]},
                            "tooltip": {"trigger": "axis"},
                            "xAxis": {"type": "category"},
                            "yAxis": {"type": "value"},
                            "series": [{"type": "bar"}],
                        },
                        alt="Verified weekly Instagram metrics chart",
                    )
            st.markdown(latest.get("markdown_summary", ""))
        else:
            st.info("No weekly reports generated yet.")

    # ------------------------------------------------------------------
    # 6. Agent Traces & Cost Telemetry
    # ------------------------------------------------------------------
    elif section == "Agent traces":
        st.subheader("Agent step traces, token usage & cost estimate")
        trace_data = _api_get("/traces")
        c1, c2, c3 = st.columns(3)
        c1.metric("Recorded runs", len(trace_data.get("runs", [])), border=True)
        c2.metric("Total tokens", trace_data.get("total_tokens", 0), border=True)
        c3.metric(
            "Estimated cost (USD)",
            f"${trace_data.get('estimated_cost_usd', 0.0):.6f}",
            border=True,
        )

        runs = trace_data.get("runs", [])
        if runs:
            st.markdown("#### Cost & tokens per flow run")
            runs_df = pd.DataFrame(runs)
            st.dataframe(
                runs_df,
                alt="Summary table of flow runs with token counts and estimated USD cost",
            )

        steps = trace_data.get("steps", [])
        if steps:
            st.markdown("#### Detailed agent step trace")
            steps_df = pd.DataFrame(steps)
            st.dataframe(
                steps_df,
                alt="Detailed chronological log of every agent step, status, tokens, and latency",
            )
