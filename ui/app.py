"""FeedPilot Streamlit Studio — industry-grade AI Instagram Copilot with BYOK & HITL gates."""

from __future__ import annotations

import hashlib
import hmac
import os
import threading
import uuid
from pathlib import Path
from typing import Any
import httpx
import pandas as pd
import streamlit as st

from config import get_settings


def _api_base_url() -> str:
    return os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")


def _use_inprocess_asgi() -> bool:
    return os.getenv("FEEDPILOT_INPROCESS_ASGI", "false").lower() == "true"


@st.cache_resource
def _get_inprocess_asgi_client():
    """Boot FastAPI app in-process once per container (zero TCP sockets/ports)."""
    from starlette.testclient import TestClient
    from api.main import app as fastapi_app

    client = TestClient(fastapi_app)
    client.__enter__()
    return client, threading.Lock()


LANGUAGE_OPTIONS = [
    "English",
    "Spanish",
    "French",
    "Arabic",
    "Urdu",
    "Hindi",
    "Portuguese",
    "German",
    "Japanese",
]

GROQ_MODEL_OPTIONS = [
    "groq/openai/gpt-oss-120b",
    "groq/openai/gpt-oss-20b",
    "groq/qwen/qwen3.8-27b",
]

st.set_page_config(
    page_title="FeedPilot — AI Instagram Copilot",
    page_icon=":material/auto_awesome:",
    layout="wide",
)


def _read_config_secret(env_name: str, settings_attr: str) -> str:
    """Resolve an optional secret/setting from env override, st.secrets, or Settings."""
    if env_name in os.environ:
        return os.environ[env_name].strip()
    try:
        if env_name in st.secrets:
            return str(st.secrets[env_name]).strip()
    except Exception:
        pass
    try:
        return str(getattr(get_settings(), settings_attr, "") or "").strip()
    except Exception:
        return ""


def _verify_passcode(candidate: str, expected_pass: str, expected_hash: str) -> bool:
    """Verify entered passcode in constant time against plaintext or SHA-256 hex digest."""
    cleaned = candidate.strip()
    if not cleaned:
        return False
    if expected_pass and hmac.compare_digest(cleaned, expected_pass):
        return True
    if expected_hash:
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        if hmac.compare_digest(digest.lower(), expected_hash.lower()):
            return True
    return False


_expected_pass = _read_config_secret("FEEDPILOT_PASSCODE", "feedpilot_passcode")
_expected_hash = _read_config_secret("FEEDPILOT_PASSCODE_HASH", "feedpilot_passcode_hash")
_passcode_required = bool(_expected_pass or _expected_hash)

if _passcode_required and not st.session_state.get("_app_unlocked", False):
    _, _lock_col, _ = st.columns([1, 1.4, 1])
    with _lock_col:
        st.title("FeedPilot — Locked")
        st.caption("Enter the studio passcode to unlock the AI Instagram Copilot.")
        with st.form("passcode_unlock_form", clear_on_submit=False):
            entered_passcode = st.text_input(
                "Passcode",
                type="password",
                placeholder="Enter passcode",
            )
            unlock_clicked = st.form_submit_button(
                "Unlock studio",
                type="primary",
                icon=":material/lock_open:",
                width="stretch",
            )
        if unlock_clicked:
            if _verify_passcode(entered_passcode, _expected_pass, _expected_hash):
                st.session_state["_app_unlocked"] = True
                st.rerun()
            else:
                st.error("Incorrect passcode. Please try again.")
    st.stop()

# Initialize per-visitor session state in one clear place
st.session_state.setdefault("workspace_id", f"ws_{uuid.uuid4().hex[:10]}")
st.session_state.setdefault("dry_run_mode", True)
st.session_state.setdefault("output_language", "English")
st.session_state.setdefault("groq_api_key", "")
st.session_state.setdefault("groq_model", GROQ_MODEL_OPTIONS[0])
st.session_state.setdefault("ig_access_token", "")
st.session_state.setdefault("ig_user_id", "")
st.session_state.setdefault("ig_verify_status", "")
st.session_state.setdefault("pending_chat_prompt", "")
st.session_state.setdefault("_server_bootstrapped", False)
st.session_state.setdefault("_server_owner_mode", False)
st.session_state.setdefault("_server_groq_configured", False)
st.session_state.setdefault("_server_ig_configured", False)
st.session_state.setdefault("_server_default_handle", "")

# Probe server defaults once per session so Owner/Personal deployments load pre-connected
if not st.session_state["_server_bootstrapped"]:
    try:
        if _use_inprocess_asgi():
            _client, _lock = _get_inprocess_asgi_client()
            with _lock:
                _hresp = _client.get("/health")
            _srv = _hresp.json() if getattr(_hresp, "status_code", 200) < 400 else {}
        else:
            with httpx.Client(timeout=5.0) as _hc:
                _hresp = _hc.get(f"{_api_base_url()}/health")
                _srv = _hresp.json()
        if isinstance(_srv, dict):
            st.session_state["_server_owner_mode"] = bool(_srv.get("owner_mode"))
            st.session_state["_server_groq_configured"] = bool(_srv.get("server_groq_configured"))
            st.session_state["_server_ig_configured"] = bool(_srv.get("server_instagram_configured"))
            st.session_state["_server_default_handle"] = str(_srv.get("default_handle") or "")
            if "dry_run" in _srv:
                st.session_state["dry_run_mode"] = bool(_srv.get("dry_run"))
            if _srv.get("server_instagram_configured") or _srv.get("owner_mode"):
                def_ws = str(_srv.get("default_workspace_id") or "").strip()
                if def_ws:
                    st.session_state["workspace_id"] = def_ws
                def_uid = str(_srv.get("default_ig_user_id") or "").strip()
                if def_uid:
                    st.session_state["ig_user_id"] = def_uid
                if _srv.get("owner_mode") or _srv.get("dry_run") is False:
                    st.session_state["dry_run_mode"] = False
            elif _srv.get("default_handle"):
                def_ws = str(_srv.get("default_workspace_id") or "").strip()
                if def_ws and def_ws != "default":
                    st.session_state["workspace_id"] = def_ws
    except Exception:
        pass
    st.session_state["_server_bootstrapped"] = True

# Apply deferred widget updates before Streamlit instantiates sidebar inputs
if "_pending_ig_user_id" in st.session_state:
    st.session_state["ig_user_id"] = st.session_state.pop("_pending_ig_user_id")


def _session_headers() -> dict[str, str]:
    live_byok_ready = bool(
        st.session_state["ig_access_token"].strip() and st.session_state["ig_user_id"].strip()
    )
    eff_dry = (
        False
        if (
            st.session_state["_server_owner_mode"]
            or st.session_state["_server_ig_configured"]
            or live_byok_ready
        )
        else st.session_state["dry_run_mode"]
    )
    headers: dict[str, str] = {
        "X-Workspace-ID": str(st.session_state["workspace_id"]),
        "X-Dry-Run": "true" if eff_dry else "false",
        "X-Output-Language": str(st.session_state["output_language"]),
    }
    if st.session_state["groq_api_key"].strip():
        headers["X-Groq-Api-Key"] = st.session_state["groq_api_key"].strip()
    if st.session_state["groq_model"]:
        headers["X-Groq-Model"] = st.session_state["groq_model"]
    if st.session_state["ig_access_token"].strip():
        headers["X-IG-Access-Token"] = st.session_state["ig_access_token"].strip()
    if st.session_state["ig_user_id"].strip():
        headers["X-IG-User-ID"] = st.session_state["ig_user_id"].strip()
    return headers


def _raise_for_api_error(resp: Any) -> None:
    """Raise a clear RuntimeError with FastAPI's JSON `detail` when HTTP >= 400."""
    status_code = getattr(resp, "status_code", 200)
    if isinstance(status_code, int) and status_code >= 400:
        detail = ""
        try:
            payload = resp.json()
            if isinstance(payload, dict) and payload.get("detail"):
                detail = str(payload["detail"])
        except Exception:
            detail = ""
        if detail:
            raise RuntimeError(detail)
    resp.raise_for_status()


def _api_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    if _use_inprocess_asgi():
        client, lock = _get_inprocess_asgi_client()
        with lock:
            resp = client.get(path, params=params, headers=_session_headers())
        _raise_for_api_error(resp)
        return resp.json()
    with httpx.Client(timeout=60.0) as client:
        resp = client.get(f"{_api_base_url()}{path}", params=params, headers=_session_headers())
        _raise_for_api_error(resp)
        return resp.json()


def _safe_api_get(path: str, default: dict[str, Any]) -> dict[str, Any]:
    try:
        return _api_get(path)
    except Exception:
        return default


def _api_post(path: str, json_body: dict[str, Any] | None = None) -> dict[str, Any]:
    if _use_inprocess_asgi():
        client, lock = _get_inprocess_asgi_client()
        with lock:
            resp = client.post(path, json=json_body, headers=_session_headers())
        _raise_for_api_error(resp)
        return resp.json()
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{_api_base_url()}{path}", json=json_body, headers=_session_headers())
        _raise_for_api_error(resp)
        return resp.json()


def _api_upload(files: list[Any]) -> list[str]:
    multipart = [("files", (f.name, f.getvalue(), f.type or "image/jpeg")) for f in files]
    if _use_inprocess_asgi():
        client, lock = _get_inprocess_asgi_client()
        with lock:
            resp = client.post("/posts/upload", files=multipart, headers=_session_headers())
        _raise_for_api_error(resp)
        return resp.json().get("image_paths", [])
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            f"{_api_base_url()}/posts/upload", files=multipart, headers=_session_headers()
        )
        _raise_for_api_error(resp)
        return resp.json().get("image_paths", [])


def _render_post_approval_card(post: dict[str, Any], key_prefix: str = "queue") -> None:
    """Render an interactive HITL approval & publish card for a single post."""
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
                    if str(p).lower().endswith(".mp4"):
                        cols[idx % len(cols)].video(p)
                    else:
                        cols[idx % len(cols)].image(p, caption=f"Asset {idx + 1}", alt=alt)

        variants = post.get("captions", {}).get("variants", [])
        if variants:
            labels = [f"{i}: {v['label']}" for i, v in enumerate(variants)]
            chosen_idx = st.selectbox(
                f"Caption variant for Post #{pid}",
                options=list(range(len(variants))),
                format_func=lambda i: labels[i],
                index=min(post.get("selected_variant_index", 0), len(variants) - 1),
                key=f"{key_prefix}_var_{pid}",
            )
            edited_cap = st.text_area(
                f"Editable caption for Post #{pid}",
                value=variants[chosen_idx]["full_caption"],
                height=130,
                key=f"{key_prefix}_cap_{pid}",
            )
        else:
            chosen_idx = 0
            edited_cap = st.text_area(
                f"Editable caption for Post #{pid}",
                value=post.get("selected_caption", ""),
                height=120,
                key=f"{key_prefix}_cap_{pid}",
            )

        st.caption(f"Hashtags: {' '.join(post.get('hashtags', []))}")

        public_url_override = ""
        if not st.session_state["dry_run_mode"] and post.get("status") != "PUBLISHED":
            existing_https = [
                u for u in post.get("public_urls", []) if isinstance(u, str) and u.startswith("https://")
            ]
            public_url_override = st.text_input(
                f"Public HTTPS image URL override for Post #{pid} (optional if S3 is configured)",
                value=", ".join(existing_https),
                placeholder="https://example.com/your-post-image.jpg",
                help="Meta's Instagram API requires a public HTTPS URL (no localhost). Required on Streamlit Cloud unless S3/R2 is set in Streamlit Secrets.",
                key=f"{key_prefix}_pub_url_{pid}",
            )

        with st.container(horizontal=True):
            if st.button(
                "Approve post",
                key=f"{key_prefix}_approve_{pid}",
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
                key=f"{key_prefix}_reject_{pid}",
                icon=":material/cancel:",
            ):
                _api_post(f"/posts/{pid}/reject", {"reason": "Rejected in UI"})
                st.rerun()

            if st.button(
                "Publish approved post",
                key=f"{key_prefix}_publish_{pid}",
                disabled=not post.get("human_approved"),
                icon=":material/send:",
            ):
                try:
                    override_list = [
                        u.strip() for u in public_url_override.split(",") if u.strip()
                    ]
                    payload = {"public_image_urls": override_list} if override_list else {}
                    pub_res = _api_post(f"/posts/{pid}/publish", payload)
                    r = pub_res.get("result", {})
                    if r.get("status") == "PUBLISHED":
                        msg = f"Published! IG Media ID: {r.get('ig_media_id')}"
                        if r.get("story_media_id"):
                            msg += f" | Story ID: {r.get('story_media_id')}"
                        st.success(msg)
                        if r.get("story_error"):
                            st.warning(f"Reel published, Story cross-post skipped: {r.get('story_error')}")
                    else:
                        st.error(f"Publish failed: {r.get('error_message')}")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Publish error: {exc}")

        if post.get("ig_media_id"):
            st.info(f"Published IG Media ID: `{post['ig_media_id']}`")
        if post.get("story_media_id"):
            st.info(f"Published Story ID: `{post['story_media_id']}`")
        if post.get("story_error"):
            st.warning(f"Story cross-post notice: {post['story_error']}")
        if post.get("publish_error"):
            st.error(f"Publish error: {post['publish_error']}")


# ------------------------------------------------------------------
# Sidebar: Global Setup Wizard & Session-Only BYOK
# ------------------------------------------------------------------
with st.sidebar:
    st.header("Quick setup", divider="gray")
    st.caption(
        "Live AI Instagram studio with compliance checks, free AI visuals, and human-approval gates."
    )
    st.text_input(
        "Private workspace ID",
        key="workspace_id",
        help="Isolates your @handle, drafts, chat history, comments, and traces.",
    )

    if st.session_state["_server_owner_mode"]:
        st.success(
            f"Personal Agent active for {st.session_state['_server_default_handle'] or 'your account'} — "
            "Groq, Instagram, S3 & Free AI Image Gen are pre-connected via Secrets.",
            icon=":material/verified_user:",
        )
    elif st.session_state["_server_ig_configured"]:
        st.info(
            f"Instagram is pre-connected for {st.session_state['_server_default_handle'] or 'your account'} via Secrets.",
            icon=":material/verified_user:",
        )

    if not st.session_state["dry_run_mode"] and not st.session_state["_server_ig_configured"] and (
        not st.session_state["ig_access_token"].strip()
        or not st.session_state["ig_user_id"].strip()
    ):
        st.warning(
            "Add your Instagram Business Login token and User ID below to publish live.",
            title="Live credentials needed",
        )

    st.selectbox(
        "Output language",
        options=LANGUAGE_OPTIONS,
        key="output_language",
        help="Language used by Copilot Chat, Brand Strategist, Caption Writer, and Community Manager.",
    )

    expander_label = (
        "Override API keys (optional — pre-configured)"
        if (st.session_state["_server_owner_mode"] or st.session_state["_server_ig_configured"])
        else "Bring your own API keys (session-only)"
    )
    with st.expander(expander_label):
        st.caption(
            "Keys stay in active browser session memory only and are redacted from logs/traces."
        )
        st.text_input(
            "Groq API key (optional)",
            type="password",
            key="groq_api_key",
            placeholder="gsk_...",
            help="Free key at console.groq.com.",
        )
        st.selectbox("Groq model", options=GROQ_MODEL_OPTIONS, key="groq_model")
        st.text_input(
            "Instagram Business Login token",
            type="password",
            key="ig_access_token",
            placeholder="IGAA... or EAA...",
        )
        st.text_input(
            "Instagram User ID",
            key="ig_user_id",
            placeholder="178414... (numeric ID, not @handle)",
            help="Numeric Instagram account ID (e.g. 178414...). Leave blank to auto-detect, or copy it from Meta Business Suite / Developer Dashboard.",
        )
        cur_uid_val = st.session_state["ig_user_id"].strip()
        if cur_uid_val and not cur_uid_val.isdigit():
            st.caption(
                ":material/warning: Enter a **numeric** Instagram account ID (`178414...`), not `@handle`. "
                "Or clear this box and click **Verify IG connection**."
            )
        if st.button("Verify IG connection", icon=":material/verified_user:", width="stretch"):
            st.session_state["ig_verify_status"] = ""
            try:
                ver = _api_post("/auth/instagram/verify", {})
                prof = ver.get("profile", {})
                resolved_uid = str(prof.get("user_id", "")).strip()
                cur_uid = st.session_state["ig_user_id"].strip()
                if resolved_uid and not prof.get("dry_run") and (not cur_uid or not cur_uid.isdigit()):
                    st.session_state["_pending_ig_user_id"] = resolved_uid
                if prof.get("dry_run"):
                    st.session_state["ig_verify_status"] = (
                        f"Simulated verification (@{prof.get('username', 'demo')}) — add live IG credentials to connect a real account."
                    )
                else:
                    st.session_state["ig_verify_status"] = (
                        f"Verified @{prof.get('username', 'account')} (ID: {resolved_uid})"
                    )
                st.rerun()
            except Exception as exc:
                st.error(f"Verification failed: {exc}")
        if st.session_state.get("ig_verify_status"):
            if st.session_state["dry_run_mode"]:
                st.info(st.session_state["ig_verify_status"])
            else:
                st.success(st.session_state["ig_verify_status"])
        st.info(
            "Meta Business Login uses Standard Access for your own Business/Creator account; "
            "public multi-user OAuth requires Meta App Review.",
            title="Instagram API access",
        )

    with st.container(horizontal=True):
        if st.button("New workspace", icon=":material/add_circle:", width="stretch"):
            st.session_state["workspace_id"] = f"ws_{uuid.uuid4().hex[:10]}"
            st.rerun()
        if st.button("Reset data", icon=":material/delete_sweep:", width="stretch"):
            try:
                _api_post("/workspace/reset", {})
                st.rerun()
            except Exception as exc:
                st.error(f"Reset failed: {exc}")

    if _passcode_required:
        if st.button("Lock app", icon=":material/lock:", width="stretch"):
            st.session_state["_app_unlocked"] = False
            st.rerun()


st.title("FeedPilot studio")
st.caption(
    "Conversational multi-agent Instagram Copilot with compliance loops, prompt-injection defense, and human approval gates"
)

try:
    with st.spinner("Starting FeedPilot AI engine..."):
        health = _api_get("/health")
    backend_online = True
except Exception as exc:
    health = {}
    backend_online = False
    st.error(
        f"Cannot reach FastAPI backend at {_api_base_url()}. Start it with `streamlit run streamlit_app.py`. Details: {exc}",
        title="Backend offline",
    )

if backend_online:
    active_handle = health.get("account_handle") or "Not set"
    with st.container(horizontal=True):
        st.metric(
            "Instagram handle",
            active_handle,
            border=True,
        )
        st.metric(
            "Mode",
            "Dry-run sandbox" if health.get("dry_run") else "Live Instagram",
            border=True,
        )
        st.metric(
            "AI engine",
            "Groq live" if health.get("groq_configured") else "Zero-key demo",
            border=True,
        )
        st.metric(
            "Language",
            health.get("language", st.session_state["output_language"]),
            border=True,
        )
        st.metric(
            "Instagram API",
            "Connected" if health.get("instagram_configured") else "Simulated",
            border=True,
        )

    section = st.segmented_control(
        "Workspace section",
        [
            "Copilot chat",
            "Brand onboarding",
            "Create post",
            "Approval & publish",
            "Comments",
            "Weekly analytics",
            "Agent traces",
        ],
        default="Copilot chat",
        key="nav_section",
    )

    # ------------------------------------------------------------------
    # 0. Copilot Chat + @handle Setup Bar + Inline HITL Action Card
    # ------------------------------------------------------------------
    if section == "Copilot chat":
        ws_prof = _safe_api_get("/workspace/profile", {"account_handle": "", "niche": "Creator & digital workflows"})
        with st.container(border=True):
            st.markdown("**Your Instagram identity**")
            c_h, c_n, c_b = st.columns([2, 3, 1], vertical_alignment="bottom")
            handle_in = c_h.text_input(
                "Instagram @handle",
                value=ws_prof.get("account_handle") or "",
                placeholder="@your_handle",
                help="Personalizes strategy, captions, and watermarks. Connect Business Login in the sidebar for live publishing.",
                key="copilot_handle_input",
            )
            niche_in = c_n.text_input(
                "Brand niche",
                value=ws_prof.get("niche") or "Creator & digital workflows",
                placeholder="e.g. Specialty coffee, fitness, SaaS engineering",
                key="copilot_niche_input",
            )
            save_handle = c_b.button(
                "Save handle", type="primary", icon=":material/person_check:", width="stretch"
            )
            if save_handle:
                if not handle_in.strip():
                    st.warning("Enter an Instagram handle such as `@your_brand`.")
                else:
                    try:
                        saved = _api_post(
                            "/workspace/profile",
                            {
                                "account_handle": handle_in.strip(),
                                "niche": niche_in.strip() or "Creator & digital workflows",
                                "language": st.session_state["output_language"],
                            },
                        )
                        st.success(f"Saved handle `{saved['account_handle']}` for this workspace.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not save handle: {exc}")

        # Starter prompt chips & 1-click tour
        with st.container(horizontal=True):
            if st.button("Plan my 7-day calendar", icon=":material/calendar_month:"):
                st.session_state["pending_chat_prompt"] = "Plan a 7-day content calendar for my brand"
            if st.button("Draft a post", icon=":material/edit_square:"):
                st.session_state["pending_chat_prompt"] = (
                    "Draft an educational carousel post about 3 high-leverage creator habits"
                )
            if st.button("Triage comments", icon=":material/forum:"):
                st.session_state["pending_chat_prompt"] = "Fetch and triage my recent Instagram comments"
            if st.button("Weekly report", icon=":material/analytics:"):
                st.session_state["pending_chat_prompt"] = "Show my weekly Instagram performance report"
            if st.button("1-click sample tour", icon=":material/rocket_launch:"):
                with st.spinner("Running full sample tour..."):
                    _api_post(
                        "/demo/quickstart",
                        {
                            "language": st.session_state["output_language"],
                            "niche": ws_prof.get("niche") or "Creator & digital workflows",
                            "account_handle": ws_prof.get("account_handle") or "@creator_demo",
                        },
                    )
                st.rerun()

        chat_col, preview_col = st.columns([3, 2])

        with chat_col:
            history = _safe_api_get("/chat/history", {"messages": []}).get("messages", [])
            if not history:
                with st.chat_message("assistant"):
                    st.markdown(
                        "Hi! I'm **FeedPilot Copilot**. Ask me to create a post (or leave images unattached and I'll **generate a free AI image** for you!), or:\n"
                        "- Build a **brand profile & 7-day calendar**\n"
                        "- **Generate an AI image & draft captions** (with compliance & `#ad` checks)\n"
                        "- **Triage comments** with prompt-injection screening\n"
                        "- Summarize your **weekly analytics**"
                    )
            for m in history:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
                    meta_imgs = m.get("metadata", {}).get("image_paths", [])
                    if isinstance(meta_imgs, list) and meta_imgs:
                        vis_imgs = [p for p in meta_imgs if isinstance(p, str) and Path(p).exists()][:2]
                        if vis_imgs:
                            img_cols = st.columns(len(vis_imgs))
                            for i, img_p in enumerate(vis_imgs):
                                if str(img_p).lower().endswith(".mp4"):
                                    img_cols[i].video(img_p)
                                else:
                                    img_cols[i].image(
                                        img_p,
                                        width=280,
                                        alt=f"Generated Instagram visual {i + 1}",
                                    )

            with st.expander("Attach image(s) or post options for next message"):
                chat_uploads = st.file_uploader(
                    "Upload image(s)",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                    key="chat_file_uploader",
                )
                c_ar, c_sp = st.columns(2)
                chat_ratio = c_ar.selectbox("Aspect ratio", ["4:5", "1:1", "9:16"], key="chat_ratio")
                chat_sponsored = c_sp.checkbox("Sponsored (#ad required)", key="chat_sponsored")
                chat_auto_publish = st.checkbox(
                    "Auto-publish immediately without advance review (if compliance passes)",
                    value=False,
                    key="chat_auto_publish",
                )

            typed_prompt = st.chat_input(
                "Ask FeedPilot to plan a calendar, draft a post, triage comments, or show analytics..."
            )
            active_prompt = typed_prompt or st.session_state.pop("pending_chat_prompt", "")
            if active_prompt:
                with st.chat_message("user"):
                    st.markdown(active_prompt)
                with st.chat_message("assistant"):
                    with st.spinner("FeedPilot agents are working..."):
                        try:
                            uploaded_paths = _api_upload(chat_uploads) if chat_uploads else []
                            res = _api_post(
                                "/chat",
                                {
                                    "message": active_prompt,
                                    "image_paths": uploaded_paths,
                                    "aspect_ratio": chat_ratio,
                                    "is_sponsored": True if chat_sponsored else None,
                                    "auto_publish": chat_auto_publish,
                                },
                            )
                            st.markdown(res.get("assistant_reply", "Done."))
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Copilot request failed: {exc}")

        with preview_col:
            st.markdown("#### Live workspace & approval card")
            posts = _safe_api_get("/posts", {"posts": []}).get("posts", [])
            if posts:
                _render_post_approval_card(posts[0], key_prefix="chat_card")
            else:
                st.info(
                    "Staged posts from Copilot Chat appear here for one-click review, editing, approval, and publishing."
                )

    # ------------------------------------------------------------------
    # 1. Brand Onboarding
    # ------------------------------------------------------------------
    elif section == "Brand onboarding":
        st.subheader("Brand strategist & 7-day calendar")
        ws_prof = _safe_api_get("/workspace/profile", {"account_handle": "", "niche": ""})
        with st.form("onboarding_form"):
            col1, col2 = st.columns(2)
            handle = col1.text_input(
                "Instagram handle", value=ws_prof.get("account_handle") or "@feedpilot_studio"
            )
            niche = col2.text_input(
                "Niche", value=ws_prof.get("niche") or "AI engineering & visual creator workflows"
            )
            audience = st.text_input(
                "Target audience", value="Solo builders, indie creators, and technical founders"
            )
            tone_raw = st.text_input("Tone keywords (comma-separated)", value="practical, clear, honest")
            goals_raw = st.text_input("Goals (comma-separated)", value="educate audience, earn saves")
            forbidden_raw = st.text_input("Forbidden topics (comma-separated)", value="hype, clickbait")
            submitted = st.form_submit_button(
                "Generate brand profile & 7-day calendar",
                type="primary",
                icon=":material/explore:",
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
                    "language": st.session_state["output_language"],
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
        ws_prof = _safe_api_get("/workspace/profile", {"account_handle": "", "niche": ""})
        with st.form("create_post_form"):
            topic = st.text_input("Post topic", value="5-step checklist for reliable multi-agent workflows")
            col1, col2, col3 = st.columns(3)
            goal = col1.text_input("Goal", value="earn saves and thoughtful comments")
            post_format = col2.selectbox("Format", ["single_image", "carousel", "reel"])
            aspect_ratio = col3.selectbox("Aspect ratio", ["4:5", "1:1", "9:16"])

            c1, c2, c3 = st.columns(3)
            is_sponsored = c1.checkbox("Sponsored post (requires #ad)", value=False)
            also_share_to_story = c1.checkbox(
                "Share Reels to Story too",
                value=True,
                help="Automatically cross-post published 9:16 Reels to your Instagram Story",
            )
            visual_style_label = c2.selectbox(
                "Visual style",
                ["Auto (Smart)", "SaaS Infographic Card", "AI 3D Artwork"],
                index=0,
            )
            overlay_text = c2.text_input("Optional image overlay text", value="")
            watermark_text = c3.text_input(
                "Optional watermark text",
                value=ws_prof.get("account_handle") or "@feedpilot",
            )

            uploaded_files = st.file_uploader(
                "Upload post image(s) (optional — leave empty to auto-generate an AI image)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )
            create_btn = st.form_submit_button(
                "Generate draft",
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
                    "language": st.session_state["output_language"],
                    "also_share_to_story": also_share_to_story,
                    "visual_style": (
                        "infographic"
                        if visual_style_label == "SaaS Infographic Card"
                        else ("ai_art" if visual_style_label == "AI 3D Artwork" else "auto")
                    ),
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
        if st.button("Publish due scheduled posts", icon=":material/schedule_send:"):
            sched_res = _api_post("/posts/run-scheduled", {})
            st.info(f"Processed {sched_res.get('published_count', 0)} scheduled post(s).")
            st.rerun()

        posts = _api_get("/posts").get("posts", [])
        if not posts:
            st.info("No posts staged yet. Ask Copilot Chat or create a draft in 'Create post'.")
        for post in posts:
            _render_post_approval_card(post, key_prefix="queue")

    # ------------------------------------------------------------------
    # 4. Comments & Prompt-Injection Guard
    # ------------------------------------------------------------------
    elif section == "Comments":
        st.subheader("Community manager queue (prompt-injection shielded)")
        if st.button("Fetch & triage comments", type="primary", icon=":material/forum:"):
            with st.spinner("Sanitizing comments and running hierarchical triage..."):
                res = _api_post("/comments/triage", {})
                triage = res.get("triage", {})
                st.success(
                    f"Triaged {len(triage.get('drafts', []))} comments | "
                    f"Flagged: {triage.get('flagged_count', 0)} | "
                    f"Injections blocked: {triage.get('injection_attempts_blocked', 0)}"
                )

        comments = _api_get("/comments").get("comments", [])
        if not comments:
            st.info("No comments triaged yet. Click 'Fetch & triage comments' above.")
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
        if st.button("Generate weekly report", type="primary", icon=":material/analytics:"):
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
