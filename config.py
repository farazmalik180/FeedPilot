"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env early so CrewAI/LiteLLM also see env vars like GROQ_API_KEY.
load_dotenv(override=False)
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


class Settings(BaseSettings):
    """Typed application settings for FeedPilot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    feedpilot_dry_run: bool = Field(default=True, alias="FEEDPILOT_DRY_RUN")

    # LLM / Groq settings
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model: str = Field(default="groq/openai/gpt-oss-120b", alias="GROQ_MODEL")
    groq_manager_model: str = Field(
        default="groq/openai/gpt-oss-120b", alias="GROQ_MANAGER_MODEL"
    )
    groq_rpm_limit: int = Field(default=20, ge=1, alias="GROQ_RPM_LIMIT")
    groq_max_retries: int = Field(default=4, ge=0, alias="GROQ_MAX_RETRIES")
    groq_cache_enabled: bool = Field(default=True, alias="GROQ_CACHE_ENABLED")

    # Storage paths
    database_url: str = Field(default="sqlite:///data/feedpilot.db", alias="DATABASE_URL")
    llm_cache_path: str = Field(default="data/llm_cache.db", alias="LLM_CACHE_PATH")

    # Official Instagram API with Business Login for Instagram
    instagram_app_id: str = Field(default="", alias="INSTAGRAM_APP_ID")
    instagram_app_secret: str = Field(default="", alias="INSTAGRAM_APP_SECRET")
    instagram_redirect_uri: str = Field(
        default="http://localhost:8000/auth/instagram/callback",
        alias="INSTAGRAM_REDIRECT_URI",
    )
    instagram_access_token: str = Field(default="", alias="INSTAGRAM_ACCESS_TOKEN")
    instagram_user_id: str = Field(default="", alias="INSTAGRAM_USER_ID")
    instagram_api_version: str = Field(default="v25.0", alias="INSTAGRAM_API_VERSION")

    # Media hosting
    media_host_backend: str = Field(default="local", alias="MEDIA_HOST_BACKEND")
    local_media_dir: str = Field(default="data/media", alias="LOCAL_MEDIA_DIR")
    public_base_url: str = Field(default="http://localhost:8000", alias="PUBLIC_BASE_URL")

    # S3-compatible media host
    s3_endpoint_url: str = Field(default="", alias="S3_ENDPOINT_URL")
    s3_bucket_name: str = Field(default="", alias="S3_BUCKET_NAME")
    s3_access_key_id: str = Field(default="", alias="S3_ACCESS_KEY_ID")
    s3_secret_access_key: str = Field(default="", alias="S3_SECRET_ACCESS_KEY")
    s3_region: str = Field(default="us-east-1", alias="S3_REGION")
    s3_public_base_url: str = Field(default="", alias="S3_PUBLIC_BASE_URL")

    # UI -> API URL
    api_base_url: str = Field(default="http://localhost:8000", alias="API_BASE_URL")

    # Optional Personal / Owner Mode defaults (keeps multi-user dry-run unchanged when unset)
    feedpilot_default_workspace_id: str = Field(
        default="default", alias="FEEDPILOT_DEFAULT_WORKSPACE_ID"
    )
    feedpilot_default_handle: str = Field(default="", alias="FEEDPILOT_DEFAULT_HANDLE")
    feedpilot_default_niche: str = Field(
        default="AI agents, automation & creator workflows",
        alias="FEEDPILOT_DEFAULT_NICHE",
    )

    # Optional Passcode Lock (empty = unlocked public studio)
    feedpilot_passcode: str = Field(default="", alias="FEEDPILOT_PASSCODE")
    feedpilot_passcode_hash: str = Field(default="", alias="FEEDPILOT_PASSCODE_HASH")

    def ensure_directories(self) -> None:
        """Create local runtime directories, falling back to temp dir if read-only."""
        try:
            Path(self.local_media_dir).mkdir(parents=True, exist_ok=True)
            Path(self.llm_cache_path).parent.mkdir(parents=True, exist_ok=True)
            if self.database_url.startswith("sqlite:///"):
                db_file = self.database_url.replace("sqlite:///", "", 1)
                Path(db_file).parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            fallback = Path(tempfile.gettempdir()) / "feedpilot_data"
            fallback.mkdir(parents=True, exist_ok=True)
            media_fb = fallback / "media"
            media_fb.mkdir(parents=True, exist_ok=True)
            self.local_media_dir = str(media_fb)
            self.llm_cache_path = str(fallback / "llm_cache.db")
            self.database_url = f"sqlite:///{fallback / 'feedpilot.db'}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance and ensure directories exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings
