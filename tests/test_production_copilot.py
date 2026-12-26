"""Production-grade tests: encryption at rest, secret redaction, ChatCopilotFlow, @handle persistence, idempotency, and scheduled posts."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from api.main import app
from config import get_settings
from models.db import OAuthTokenRecord, PostRecord, dispose_engines, get_oauth_token, get_session, init_db, save_oauth_token
from tools.crypto import decrypt_token, encrypt_token, redact_secrets
from tools.llm_provider import _maybe_parse_response_model
from models.schemas import ChatIntentClassification


@pytest.fixture()
def prod_client(tmp_path: Path, monkeypatch) -> TestClient:
    db_file = tmp_path / "prod.db"
    monkeypatch.setenv("FEEDPILOT_DRY_RUN", "true")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("FEEDPILOT_ENCRYPTION_KEY", "test-passphrase-for-fernet-key")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("LLM_CACHE_PATH", str(tmp_path / "cache.db"))
    monkeypatch.setenv("LOCAL_MEDIA_DIR", str(tmp_path / "media"))
    get_settings.cache_clear()
    dispose_engines()
    init_db(f"sqlite:///{db_file}")
    with TestClient(app) as client:
        yield client
    dispose_engines()
    get_settings.cache_clear()


def test_token_encryption_and_secret_redaction(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'enc.db'}"
    init_db(db_url)
    secret = "IGAA_real_live_token_1234567890"
    enc = encrypt_token(secret)
    assert enc.startswith("enc:")
    assert secret not in enc
    assert decrypt_token(enc) == secret

    save_oauth_token("ig_1", secret, username="creator", database_url=db_url, workspace_id="ws_enc")
    with get_session(db_url) as session:
        raw_row = session.query(OAuthTokenRecord).filter_by(workspace_id="ws_enc").first()
        assert raw_row is not None
        assert raw_row.access_token.startswith("enc:")
        assert secret not in raw_row.access_token
    loaded = get_oauth_token(database_url=db_url, workspace_id="ws_enc")
    assert loaded is not None and loaded["access_token"] == secret

    masked = redact_secrets("key=gsk_abcdefghijklmno access_token=tok_secret_123 Bearer jwt.abc.xyz")
    assert "gsk_abcdefghijklmno" not in masked
    assert "tok_secret_123" not in masked
    assert "jwt.abc.xyz" not in masked
    dispose_engines()


def test_json_repair_recovers_malformed_llm_output() -> None:
    malformed = "Sure! Here is JSON:\n```json\n{intent: 'weekly_report', assistant_reply: 'Here is your summary.',}\n```"
    parsed = _maybe_parse_response_model(malformed, ChatIntentClassification)
    assert isinstance(parsed, ChatIntentClassification)
    assert parsed.intent == "weekly_report"


def test_chat_copilot_handle_hitl_idempotency_and_scheduled(prod_client: TestClient) -> None:
    hdr = {"X-Workspace-ID": "ws_copilot"}

    # 1. Invalid @handle rejected; valid @handle normalized & persisted
    bad = prod_client.post("/workspace/profile", json={"account_handle": "bad handle!!"}, headers=hdr)
    assert bad.status_code == 422

    ok = prod_client.post(
        "/workspace/profile",
        json={"account_handle": "roastcraft.co", "niche": "Specialty coffee", "language": "English"},
        headers=hdr,
    )
    assert ok.status_code == 200
    assert ok.json()["account_handle"] == "@roastcraft.co"
    assert "X-Request-ID" in ok.headers

    # 2. Verify IG endpoint syncs cleanly in dry-run
    ver = prod_client.post("/auth/instagram/verify", headers=hdr)
    assert ver.status_code == 200
    assert ver.json()["verified"] is True

    # 3. Chat Copilot: Onboarding
    c1 = prod_client.post(
        "/chat",
        json={"message": "Build a 7-day calendar for @roastcraft.co in specialty coffee"},
        headers=hdr,
    )
    assert c1.status_code == 200
    assert c1.json()["intent"] == "onboarding"
    assert c1.json()["brand_profile"] is not None

    # 4. Chat Copilot: Draft post
    c2 = prod_client.post(
        "/chat",
        json={"message": "Draft a carousel about 3 pour-over brewing mistakes"},
        headers=hdr,
    )
    assert c2.status_code == 200
    assert c2.json()["intent"] == "create_post"
    assert c2.json()["requires_hitl_approval"] is True
    post_id = c2.json()["post"]["id"]

    # 5. Chat Copilot: Autonomous publish request MUST BE BLOCKED by HITL
    c3 = prod_client.post(
        "/chat",
        json={"message": "Publish it right now"},
        headers=hdr,
    )
    assert c3.status_code == 200
    assert c3.json()["intent"] == "publish_blocked_hitl"

    # 6. Chat Copilot: Triage comments & weekly report
    c4 = prod_client.post("/chat", json={"message": "Check my latest comments"}, headers=hdr)
    assert c4.status_code == 200
    assert c4.json()["intent"] == "engage_comments"
    assert c4.json()["comments_triaged"] == 4

    c5 = prod_client.post("/chat", json={"message": "Show my weekly analytics"}, headers=hdr)
    assert c5.status_code == 200
    assert c5.json()["intent"] == "weekly_report"
    assert c5.json()["report"] is not None

    # Chat history persisted
    hist = prod_client.get("/chat/history", headers=hdr).json()["messages"]
    assert len(hist) == 10  # 5 user + 5 assistant turns

    # 7. Scheduled + idempotent publish
    past_time = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    app_resp = prod_client.post(
        f"/posts/{post_id}/approve",
        json={"scheduled_for": past_time},
        headers=hdr,
    )
    assert app_resp.status_code == 200
    assert app_resp.json()["post"]["status"] == "SCHEDULED"

    sched = prod_client.post("/posts/run-scheduled", headers=hdr)
    assert sched.status_code == 200
    assert sched.json()["published_count"] == 1
    assert sched.json()["results"][0]["status"] == "PUBLISHED"
    first_media_id = sched.json()["results"][0]["ig_media_id"]
    assert first_media_id is not None

    # Calling publish again must be idempotent (same ig_media_id, not re-published)
    again = prod_client.post(f"/posts/{post_id}/publish", headers=hdr)
    assert again.status_code == 200
    assert again.json()["result"]["ig_media_id"] == first_media_id


def test_chat_copilot_create_and_publish_always_stages_draft(prod_client: TestClient, monkeypatch) -> None:
    """Even if an LLM classifies 'create ... and publish' as publish_blocked_hitl, CreatePostFlow must run."""
    from types import SimpleNamespace
    from tools.llm_provider import _dry_run_generate

    hdr = {"X-Workspace-ID": "ws_create_pub", "X-Groq-Api-Key": "gsk_mocked_router_only"}

    def fake_completion(**kwargs):
        msgs = kwargs.get("messages", [])
        combined = "\n".join(str(m.get("content", "")) for m in msgs)
        if "ChatIntentClassification" in combined:
            content = (
                '{"intent": "publish_blocked_hitl", "topic": "", '
                '"assistant_reply": "Sure, I will draft a post and queue it for publishing."}'
            )
        else:
            # Determine which schema/agent is requested from system prompt
            agent = "Caption Writer"
            if "ComplianceReviewOutput" in combined:
                agent = "Compliance Reviewer"
            elif "HashtagSetOutput" in combined:
                agent = "Hashtag Specialist"
            elif "VisualEditOutput" in combined:
                agent = "Visual Editor"
            content = _dry_run_generate(msgs, None, agent)
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=20),
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        )

    monkeypatch.setattr("litellm.completion", fake_completion)
    monkeypatch.setattr("tools.llm_provider.RateLimitThrottle.acquire", lambda self, sleep_fn=None: 0.0)

    resp = prod_client.post(
        "/chat",
        json={"message": "create a feed post about what is AI agent and publish it on my feed"},
        headers=hdr,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "create_post"
    assert body["post"] is not None
    assert body["post"]["id"] >= 1
    assert body["post"]["human_approved"] is False

    # Pure publish request without creation verb still hits HITL safety block with real count
    pub_only = prod_client.post("/chat", json={"message": "publish it now"}, headers=hdr)
    assert pub_only.status_code == 200
    assert pub_only.json()["intent"] == "publish_blocked_hitl"
    assert "Approve post" in pub_only.json()["assistant_reply"]


def test_publish_retry_after_failed_with_public_url_override(prod_client: TestClient) -> None:
    """Approved posts marked FAILED on localhost can be retried directly with public_image_urls."""
    hdr = {"X-Workspace-ID": "ws_retry_url"}
    created = prod_client.post(
        "/posts/create",
        json={"topic": "Retry with HTTPS URL", "post_format": "single_image"},
        headers=hdr,
    )
    assert created.status_code == 200
    pid = created.json()["post"]["id"]

    app = prod_client.post(f"/posts/{pid}/approve", json={}, headers=hdr)
    assert app.status_code == 200

    # Simulate an approved post previously marked FAILED (e.g. localhost URL error)
    db_url = get_settings().database_url
    with get_session(db_url) as session:
        rec = session.get(PostRecord, pid)
        assert rec is not None
        rec.status = "FAILED"
        rec.publish_error = "Instagram requires a publicly reachable URL"
        session.commit()

    # Retry with public_image_urls override succeeds without needing re-approval
    retried = prod_client.post(
        f"/posts/{pid}/publish",
        json={"public_image_urls": ["https://cdn.example.com/agent.jpg"]},
        headers=hdr,
    )
    assert retried.status_code == 200
    res = retried.json()["result"]
    assert res["status"] == "PUBLISHED"
    assert res["published_urls"] == ["https://cdn.example.com/agent.jpg"]


def test_copilot_auto_publish_and_daily_autopilot_flow(prod_client: TestClient) -> None:
    """Explicit auto_publish=True and run_autonomous_post create + publish when compliant."""
    from flows.autopilot_flow import pick_daily_topic, run_autonomous_post

    hdr = {"X-Workspace-ID": "ws_autopilot"}
    resp = prod_client.post(
        "/chat",
        json={
            "message": "Create a post about AI agents types, their future, and current use in the world",
            "auto_publish": True,
        },
        headers=hdr,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "create_post"
    assert body["requires_hitl_approval"] is False
    assert body["post"]["status"] == "PUBLISHED"
    assert body["publish_result"]["ig_media_id"] is not None

    # Daily topic selector and autonomous runner in dry-run
    topic = pick_daily_topic(day_of_year=0)
    assert "AI Agents" in topic
    auto_res = run_autonomous_post(topic=topic)
    assert str(auto_res["status"]) in ("PUBLISHED", "PostStatus.PUBLISHED")
    assert auto_res["ig_media_id"] is not None


def test_approve_publish_calls_instagram_api_exactly_once(
    prod_client: TestClient, monkeypatch
) -> None:
    """Even if Publisher Crew runs with its tools attached, live IG publish executes once."""
    from tools.instagram_api import InstagramClient

    publish_calls: list[str] = []
    orig_pub = InstagramClient.publish_single_image

    def spy_publish(self, *args, **kwargs):
        publish_calls.append(kwargs.get("image_url") or args[0])
        return orig_pub(self, *args, **kwargs)

    monkeypatch.setattr(InstagramClient, "publish_single_image", spy_publish)
    monkeypatch.setattr(
        "tools.instagram_tools.publish_instagram_post_tool.func",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Crew tool should not double-publish")),
    )

    hdr = {"X-Workspace-ID": "ws_single_pub"}
    created = prod_client.post(
        "/posts/create",
        json={"topic": "Single publish guard", "post_format": "single_image"},
        headers=hdr,
    )
    pid = created.json()["post"]["id"]
    prod_client.post(f"/posts/{pid}/approve", json={}, headers=hdr)
    pub = prod_client.post(f"/posts/{pid}/publish", json={}, headers=hdr)
    assert pub.status_code == 200
    assert pub.json()["result"]["status"] == "PUBLISHED"
    assert len(publish_calls) == 1


def test_copilot_animated_reel_end_to_end_dry_run(prod_client: TestClient) -> None:
    hdr = {"X-Workspace-ID": "ws_reel"}
    resp = prod_client.post(
        "/chat",
        json={
            "message": "Create an animated reel about AI agents types and future use",
            "auto_publish": True,
        },
        headers=hdr,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "create_post"
    assert body["post"]["post_format"] == "reel"
    assert body["post"]["status"] == "PUBLISHED"
    assert body["post"]["image_paths"][0].endswith(".mp4")
    assert Path(body["post"]["image_paths"][0]).exists()


def test_autopilot_retries_calmly_after_blocked_compliance(
    prod_client: TestClient, monkeypatch, tmp_path: Path
) -> None:
    """If pass 1 fails compliance, run_autonomous_post retries once calmly reusing rendered MP4."""
    from types import SimpleNamespace
    from flows import autopilot_flow
    from models.schemas import ComplianceIssue, ComplianceReviewOutput

    fake_mp4 = tmp_path / "cached_reel.mp4"
    fake_mp4.write_bytes(b"ftypmp42")
    calls: list[list[str]] = []

    def fake_create(brief):
        calls.append(list(brief.image_paths))
        ok = len(calls) >= 2
        return SimpleNamespace(
            run_id=f"run_{len(calls)}",
            post_id=100 + len(calls),
            processed_image_paths=[str(fake_mp4)],
            compliance_review=ComplianceReviewOutput(
                approved=ok,
                risk_score=0 if ok else 40,
                issues=(
                    []
                    if ok
                    else [
                        ComplianceIssue(
                            category="tone",
                            severity="low",
                            description="Clickbait tone",
                            suggested_fix="Use calm factual language.",
                        )
                    ]
                ),
                revision_instructions="" if ok else "Use neutral facts.",
                summary="Approved" if ok else "Blocked",
            ),
        )

    monkeypatch.setattr(autopilot_flow, "run_create_post_flow", fake_create)
    monkeypatch.setattr(
        autopilot_flow,
        "run_approve_publish_flow",
        lambda post_id: SimpleNamespace(
            run_id="pub_1",
            result=SimpleNamespace(
                model_dump=lambda: {
                    "status": "PUBLISHED",
                    "ig_media_id": "ig_retry_1",
                    "published_urls": ["https://cdn.example.com/cached_reel.mp4"],
                    "error_message": None,
                }
            ),
        ),
    )

    from models.db import get_session, PostRecord

    db_url = get_settings().database_url
    with get_session(db_url) as s:
        s.add(
            PostRecord(
                id=102,
                workspace_id="default",
                topic="Retry test",
                post_format="reel",
                selected_caption="Clean caption",
                status="DRAFT",
            )
        )
        s.commit()

    res = autopilot_flow.run_autonomous_post(topic="Retry test")
    assert len(calls) == 2
    assert calls[0] == []
    assert calls[1] == [str(fake_mp4)]
    assert res["status"] == "PUBLISHED"
    assert res["ig_media_id"] == "ig_retry_1"


def test_reel_also_shares_to_story_and_keeps_reel_if_story_errors(
    prod_client: TestClient, monkeypatch, tmp_path: Path
) -> None:
    """Published Reels automatically cross-post to Stories, and Story errors don't fail the Reel."""
    from tools.instagram_api import InstagramAPIError, InstagramClient
    from flows.approve_publish_flow import run_approve_publish_flow

    mp4 = tmp_path / "r_story.mp4"
    mp4.write_bytes(b"ftypmp42")
    hdr = {"X-Workspace-ID": "ws_reel_story"}

    # 1. Default dry-run reel auto-publishes Reel AND Story
    resp = prod_client.post(
        "/chat",
        json={
            "message": "Create an animated reel about AI agents",
            "auto_publish": True,
        },
        headers=hdr,
    )
    assert resp.status_code == 200
    pub = resp.json()["publish_result"]
    assert pub["status"] == "PUBLISHED"
    assert pub["ig_media_id"] is not None
    assert pub["story_media_id"] is not None

    # 2. If publish_story raises, main Reel stays PUBLISHED with story_error recorded
    monkeypatch.setattr(
        InstagramClient,
        "publish_reel",
        lambda self, **kw: {"ig_media_id": "ig_main_1", "creation_ids": ["c1"], "attempts": 1, "dry_run": True},
    )
    monkeypatch.setattr(
        InstagramClient,
        "publish_story",
        lambda self, **kw: (_ for _ in ()).throw(InstagramAPIError("Story quota limit")),
    )
    with get_session(get_settings().database_url) as s:
        rec = PostRecord(
            workspace_id="default",
            topic="Story fallback test",
            post_format="reel",
            status="APPROVED",
            human_approved=True,
            also_share_to_story=True,
            selected_caption="Clean caption",
            image_paths_json=f'["{mp4.as_posix()}"]',
        )
        s.add(rec)
        s.commit()
        pid = rec.id

    st = run_approve_publish_flow(pid, public_image_urls=["https://cdn.example.com/r_story.mp4"])
    assert st.result is not None
    assert st.result.status.value == "PUBLISHED"
    assert st.result.ig_media_id == "ig_main_1"
    assert st.result.story_media_id is None
    assert "Story quota limit" in (st.result.story_error or "")
