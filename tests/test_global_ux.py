"""Global UX tests: multi-user workspace isolation, BYOK header overrides, quickstart tour, and DB migration."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from api.main import app
from config import get_settings
from models.db import dispose_engines, init_db
from tools.runtime_context import RuntimeConfig, reset_runtime_config, sanitize_workspace_id, set_runtime_config


@pytest.fixture()
def multi_client(tmp_path: Path, monkeypatch) -> TestClient:
    db_file = tmp_path / "global_ux.db"
    monkeypatch.setenv("FEEDPILOT_DRY_RUN", "true")
    monkeypatch.setenv("GROQ_API_KEY", "")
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


def test_workspace_isolation_and_quickstart_tour(multi_client: TestClient) -> None:
    hdr_a = {"X-Workspace-ID": "user_alice", "X-Output-Language": "Spanish"}
    hdr_b = {"X-Workspace-ID": "user_bob", "X-Output-Language": "English"}

    # Alice runs 1-click quickstart tour
    qs = multi_client.post("/demo/quickstart", json={"language": "Spanish"}, headers=hdr_a)
    assert qs.status_code == 200
    assert qs.json()["workspace_id"] == "user_alice"
    assert qs.json()["comments_triaged"] == 4

    # Alice sees her post, comments, brand profile, report, and traces
    assert len(multi_client.get("/posts", headers=hdr_a).json()["posts"]) == 1
    assert len(multi_client.get("/comments", headers=hdr_a).json()["comments"]) == 4
    assert multi_client.get("/brand-profile", headers=hdr_a).json()["brand_profile"] is not None
    assert len(multi_client.get("/reports", headers=hdr_a).json()["reports"]) == 1
    assert multi_client.get("/traces", headers=hdr_a).json()["total_tokens"] > 0

    # Bob's workspace is completely empty and isolated
    assert len(multi_client.get("/posts", headers=hdr_b).json()["posts"]) == 0
    assert len(multi_client.get("/comments", headers=hdr_b).json()["comments"]) == 0
    assert multi_client.get("/brand-profile", headers=hdr_b).json()["brand_profile"] is None
    assert len(multi_client.get("/reports", headers=hdr_b).json()["reports"]) == 0

    # Bob cannot approve or publish Alice's post
    alice_post_id = qs.json()["post_id"]
    assert (
        multi_client.post(f"/posts/{alice_post_id}/approve", json={}, headers=hdr_b).status_code
        == 404
    )

    # Bob runs his own onboarding; resetting Alice's workspace does NOT erase Bob's profile
    bob_onboard = multi_client.post(
        "/onboarding",
        json={"account_handle": "@bob", "niche": "Cooking", "target_audience": "Home cooks"},
        headers=hdr_b,
    )
    assert bob_onboard.status_code == 200
    multi_client.post("/workspace/reset", headers=hdr_a)
    assert len(multi_client.get("/posts", headers=hdr_a).json()["posts"]) == 0
    assert multi_client.get("/brand-profile", headers=hdr_b).json()["brand_profile"]["account_handle"] == "@bob"


def test_byok_headers_reported_safely_without_leaking_secrets(multi_client: TestClient) -> None:
    resp = multi_client.get(
        "/health",
        headers={
            "X-Workspace-ID": "ws/../hack!",
            "X-Groq-Api-Key": "gsk_super_secret_do_not_expose",
            "X-Groq-Model": "groq/llama-3.1-8b-instant",
            "X-Dry-Run": "false",
            "X-Output-Language": "Arabic",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["workspace_id"] == "wshack"
    assert body["groq_configured"] is True
    assert body["groq_model"] == "groq/llama-3.1-8b-instant"
    assert body["dry_run"] is False
    assert body["language"] == "Arabic"
    assert "gsk_super_secret" not in str(body)


def test_legacy_sqlite_migration_adds_workspace_id(tmp_path: Path) -> None:
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.execute(
        "CREATE TABLE brand_profiles (id INTEGER PRIMARY KEY, account_handle TEXT, niche TEXT, profile_json TEXT, created_at TEXT)"
    )
    conn.commit()
    conn.close()

    init_db(f"sqlite:///{legacy_db}")
    conn2 = sqlite3.connect(str(legacy_db))
    cols = {row[1] for row in conn2.execute("PRAGMA table_info(brand_profiles)").fetchall()}
    conn2.close()
    dispose_engines()
    assert "workspace_id" in cols
    assert sanitize_workspace_id("  @@ ") == "default"

    tok = set_runtime_config(RuntimeConfig(workspace_id="ws_1"))
    reset_runtime_config(tok)
