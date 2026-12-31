"""Phase 5 tests: FastAPI REST endpoints and Streamlit app syntax/smoke check."""

from __future__ import annotations

import py_compile
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from api.main import app
from config import get_settings
from models.db import init_db


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch) -> TestClient:
    db_file = tmp_path / "api_test.db"
    monkeypatch.setenv("FEEDPILOT_DRY_RUN", "true")
    monkeypatch.setenv("FEEDPILOT_PASSCODE", "")
    monkeypatch.setenv("FEEDPILOT_PASSCODE_HASH", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("LLM_CACHE_PATH", str(tmp_path / "cache.db"))
    monkeypatch.setenv("LOCAL_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://demo.ngrok.io")
    get_settings.cache_clear()
    init_db(f"sqlite:///{db_file}")
    with TestClient(app) as client:
        yield client
    get_settings.cache_clear()


def test_fastapi_full_dry_run_lifecycle(api_client: TestClient) -> None:
    health = api_client.get("/health")
    assert health.status_code == 200
    assert health.json()["dry_run"] is True

    oauth = api_client.get("/auth/instagram/url")
    assert oauth.status_code == 200
    assert "graph.instagram.com" not in oauth.json()["authorize_url"]
    assert "www.instagram.com/oauth/authorize" in oauth.json()["authorize_url"]

    cb = api_client.get("/auth/instagram/callback?code=dry_code_123")
    assert cb.status_code == 200
    assert cb.json()["connected"] is True

    onboard = api_client.post(
        "/onboarding",
        json={
            "account_handle": "@api_tester",
            "niche": "AI Engineering",
            "target_audience": "Developers",
        },
    )
    assert onboard.status_code == 200
    assert onboard.json()["brand_profile"]["account_handle"] == "@api_tester"

    created = api_client.post(
        "/posts/create",
        json={"topic": "Testing FastAPI + CrewAI", "post_format": "single_image"},
    )
    assert created.status_code == 200
    post_id = created.json()["post"]["id"]
    assert created.json()["post"]["human_approved"] is False

    # Publishing before approval MUST return 403
    blocked = api_client.post(f"/posts/{post_id}/publish")
    assert blocked.status_code == 403

    # Approve and publish
    approved = api_client.post(
        f"/posts/{post_id}/approve",
        json={"selected_variant_index": 1, "human_notes": "Looks good!"},
    )
    assert approved.status_code == 200
    assert approved.json()["post"]["human_approved"] is True

    published = api_client.post(f"/posts/{post_id}/publish")
    assert published.status_code == 200
    assert published.json()["result"]["status"] == "PUBLISHED"

    # Comments triage + approve reply
    triage = api_client.post("/comments/triage", json={})
    assert triage.status_code == 200
    comments = api_client.get("/comments").json()["comments"]
    assert len(comments) == 4
    first_id = comments[0]["id"]
    sent = api_client.post(f"/comments/{first_id}/approve-reply", json={"reply_text": "Thanks!"})
    assert sent.status_code == 200
    assert sent.json()["sent"] is True

    # Weekly report & traces
    report = api_client.post("/reports/weekly", json={"period_label": "Sprint 1"})
    assert report.status_code == 200
    assert report.json()["report"]["data_source"] == "dry_run_fixture"

    traces = api_client.get("/traces")
    assert traces.status_code == 200
    assert traces.json()["total_tokens"] > 0


def test_streamlit_app_renders_cleanly(monkeypatch) -> None:
    py_compile.compile("ui/app.py", doraise=True)
    from types import SimpleNamespace
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("FEEDPILOT_PASSCODE", "")
    monkeypatch.setenv("FEEDPILOT_PASSCODE_HASH", "")

    class FakeHttpClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url: str, params=None, headers=None):
            if url.endswith("/health"):
                data = {
                    "status": "ok",
                    "workspace_id": "ws_test",
                    "account_handle": "@test",
                    "dry_run": True,
                    "groq_configured": False,
                    "groq_model": "groq/llama-3.3-70b-versatile",
                    "instagram_configured": False,
                    "media_host_backend": "local",
                    "language": "English",
                }
            elif url.endswith("/workspace/profile"):
                data = {
                    "workspace_id": "ws_test",
                    "account_handle": "@test",
                    "niche": "AI",
                    "language": "English",
                }
            elif url.endswith("/chat/history"):
                data = {"messages": []}
            else:
                data = {"posts": [], "comments": [], "reports": [], "runs": [], "steps": []}
            return SimpleNamespace(json=lambda: data, raise_for_status=lambda: None)

    monkeypatch.setattr("httpx.Client", FakeHttpClient)
    app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert at.title[0].value == "FeedPilot studio"


def test_streamlit_unified_entrypoint_inprocess_asgi(tmp_path: Path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "asgi_ui.db"
    monkeypatch.setenv("FEEDPILOT_DRY_RUN", "true")
    monkeypatch.setenv("FEEDPILOT_PASSCODE", "")
    monkeypatch.setenv("FEEDPILOT_PASSCODE_HASH", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("INSTAGRAM_ACCESS_TOKEN", "")
    monkeypatch.setenv("INSTAGRAM_USER_ID", "")
    monkeypatch.setenv("FEEDPILOT_DEFAULT_WORKSPACE_ID", "default")
    monkeypatch.setenv("FEEDPILOT_DEFAULT_HANDLE", "")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("LLM_CACHE_PATH", str(tmp_path / "cache.db"))
    monkeypatch.setenv("LOCAL_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("FEEDPILOT_INPROCESS_ASGI", "true")
    get_settings.cache_clear()

    entry_path = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    at = AppTest.from_file(str(entry_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert at.title[0].value == "FeedPilot studio"
    assert len(at.error) == 0

    # Simulate clicking Verify IG connection in dry-run with a handle in Instagram User ID:
    # dry-run keeps ig_user_id untouched so dry_ig_user_001 never pollutes Live IG settings
    uid_inputs = [w for w in at.text_input if w.label == "Instagram User ID"]
    assert uid_inputs
    uid_inputs[0].set_value("agenticai470").run()
    verify_btns = [b for b in at.button if b.label == "Verify IG connection"]
    assert verify_btns
    verify_btns[0].click().run()
    assert not at.exception
    uid_after = [w for w in at.text_input if w.label == "Instagram User ID"][0].value
    assert uid_after == "agenticai470"

    # Simulated live profile response populates numeric ID via _pending_ig_user_id safely
    monkeypatch.setattr(
        "tools.instagram_api.InstagramClient.get_profile",
        lambda self: {"user_id": "1784149999", "username": "agenticai470", "dry_run": False},
    )
    verify_btns = [b for b in at.button if b.label == "Verify IG connection"]
    verify_btns[0].click().run()
    assert not at.exception
    uid_live = [w for w in at.text_input if w.label == "Instagram User ID"][0].value
    assert uid_live == "1784149999"

    # Error helper surfaces FastAPI detail instead of generic HTTP 400
    from types import SimpleNamespace
    from ui.app import _raise_for_api_error

    fake_err_resp = SimpleNamespace(
        status_code=400,
        json=lambda: {"detail": "Instagram API error (HTTP 400): detailed reason"},
        raise_for_status=lambda: (_ for _ in ()).throw(AssertionError("should not fall back")),
    )
    with pytest.raises(RuntimeError, match="detailed reason"):
        _raise_for_api_error(fake_err_resp)

    get_settings.cache_clear()


def test_streamlit_owner_mode_auto_connects(tmp_path: Path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "owner_ui.db"
    monkeypatch.setenv("FEEDPILOT_DRY_RUN", "false")
    monkeypatch.setenv("FEEDPILOT_PASSCODE", "")
    monkeypatch.setenv("FEEDPILOT_PASSCODE_HASH", "")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_owner_secret_123")
    monkeypatch.setenv("INSTAGRAM_ACCESS_TOKEN", "EAA_owner_token_123")
    monkeypatch.setenv("INSTAGRAM_USER_ID", "17841427690381683")
    monkeypatch.setenv("FEEDPILOT_DEFAULT_WORKSPACE_ID", "agenticai470")
    monkeypatch.setenv("FEEDPILOT_DEFAULT_HANDLE", "@agenticai470")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("LLM_CACHE_PATH", str(tmp_path / "cache.db"))
    monkeypatch.setenv("LOCAL_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("FEEDPILOT_INPROCESS_ASGI", "true")
    get_settings.cache_clear()

    entry_path = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    at = AppTest.from_file(str(entry_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert any("Personal Agent active" in s.value for s in at.success)
    ws_val = [w for w in at.text_input if w.label == "Private workspace ID"][0].value
    assert ws_val == "agenticai470"
    uid_val = [w for w in at.text_input if w.label == "Instagram User ID"][0].value
    assert uid_val == "17841427690381683"
    get_settings.cache_clear()


def test_streamlit_passcode_gate_locks_and_unlocks(monkeypatch) -> None:
    from types import SimpleNamespace
    from streamlit.testing.v1 import AppTest

    class FakeHttpClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url: str, params=None, headers=None):
            if url.endswith("/health"):
                data = {
                    "status": "ok",
                    "workspace_id": "ws_test",
                    "account_handle": "@test",
                    "dry_run": True,
                    "groq_configured": False,
                    "groq_model": "groq/llama-3.3-70b-versatile",
                    "instagram_configured": False,
                    "media_host_backend": "local",
                    "language": "English",
                }
            elif url.endswith("/workspace/profile"):
                data = {
                    "workspace_id": "ws_test",
                    "account_handle": "@test",
                    "niche": "AI",
                    "language": "English",
                }
            elif url.endswith("/chat/history"):
                data = {"messages": []}
            else:
                data = {"posts": [], "comments": [], "reports": [], "runs": [], "steps": []}
            return SimpleNamespace(json=lambda: data, raise_for_status=lambda: None)

    monkeypatch.setattr("httpx.Client", FakeHttpClient)
    monkeypatch.setenv("FEEDPILOT_PASSCODE", "999111")
    monkeypatch.setenv("FEEDPILOT_PASSCODE_HASH", "")
    get_settings.cache_clear()

    app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert at.title[0].value == "FeedPilot — Locked"

    # Wrong passcode keeps the studio locked
    pass_inputs = [w for w in at.text_input if w.label == "Passcode"]
    assert pass_inputs
    pass_inputs[0].set_value("000000")
    unlock_btn = [b for b in at.button if b.label == "Unlock studio"][0]
    unlock_btn.click().run()
    assert not at.exception
    assert len(at.error) == 1
    assert "Incorrect passcode" in at.error[0].value
    assert at.title[0].value == "FeedPilot — Locked"

    # Correct passcode unlocks the studio
    pass_inputs = [w for w in at.text_input if w.label == "Passcode"]
    pass_inputs[0].set_value("999111")
    unlock_btn = [b for b in at.button if b.label == "Unlock studio"][0]
    unlock_btn.click().run()
    assert not at.exception
    assert len(at.title) == 1
    assert at.title[0].value == "FeedPilot studio"

    # Clicking Lock app in the sidebar locks the studio again
    lock_btns = [b for b in at.button if b.label == "Lock app"]
    assert lock_btns
    lock_btns[0].click().run()
    assert not at.exception
    assert len(at.title) == 1
    assert at.title[0].value == "FeedPilot — Locked"
    get_settings.cache_clear()
