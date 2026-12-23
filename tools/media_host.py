"""Public media hosting abstraction for Instagram Content Publishing.

Meta's Instagram Graph API requires images/videos to be accessible via a public HTTPS URL
when creating media containers (`image_url`). FeedPilot provides two backends:
1. LocalTunnelMediaHost: copies processed assets into LOCAL_MEDIA_DIR served by FastAPI
   at `/media/{filename}` and constructs URLs using PUBLIC_BASE_URL (e.g., an ngrok or
   cloudflared HTTPS tunnel in dev).
2. S3MediaHost: uploads processed assets to any S3-compatible bucket (AWS S3, Cloudflare R2,
   MinIO) using boto3 and returns the public URL.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Protocol
import boto3

from config import Settings, get_settings


class MediaHost(Protocol):
    """Protocol for publishing local images to publicly reachable URLs."""

    def publish_file(self, local_path: str) -> str:
        """Upload or expose `local_path` and return a public URL."""
        ...


class LocalTunnelMediaHost:
    """Serves files from a local folder exposed via FastAPI + ngrok/cloudflared tunnel."""

    def __init__(self, media_dir: str, public_base_url: str) -> None:
        self.media_dir = Path(media_dir)
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.public_base_url = public_base_url.rstrip("/")

    def publish_file(self, local_path: str) -> str:
        if local_path.startswith(("https://", "http://")):
            return local_path
        src = Path(local_path)
        if not src.exists():
            raise FileNotFoundError(f"Media file not found: {local_path}")
        dest_name = f"{src.stem}_{uuid.uuid4().hex[:8]}{src.suffix or '.jpg'}"
        dest = self.media_dir / dest_name
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        return f"{self.public_base_url}/media/{dest_name}"


class S3MediaHost:
    """Uploads files to an S3-compatible bucket and returns public object URLs."""

    def __init__(
        self,
        bucket_name: str,
        access_key_id: str,
        secret_access_key: str,
        region: str = "us-east-1",
        endpoint_url: str = "",
        public_base_url: str = "",
    ) -> None:
        if not bucket_name:
            raise ValueError("S3_BUCKET_NAME must be set when MEDIA_HOST_BACKEND=s3")
        self.bucket_name = bucket_name
        self.region = region
        self.public_base_url = public_base_url.rstrip("/")
        client_kwargs: dict[str, str] = {
            "region_name": region,
            "aws_access_key_id": access_key_id,
            "aws_secret_access_key": secret_access_key,
        }
        if endpoint_url:
            client_kwargs["endpoint_url"] = endpoint_url
        self._client = boto3.client("s3", **client_kwargs)

    def publish_file(self, local_path: str) -> str:
        if local_path.startswith(("https://", "http://")):
            return local_path
        src = Path(local_path)
        if not src.exists():
            raise FileNotFoundError(f"Media file not found: {local_path}")
        key = f"feedpilot/{uuid.uuid4().hex[:10]}_{src.name}"
        ext = src.suffix.lower()
        if ext == ".mp4":
            content_type = "video/mp4"
        elif ext == ".png":
            content_type = "image/png"
        else:
            content_type = "image/jpeg"
        self._client.upload_file(
            str(src),
            self.bucket_name,
            key,
            ExtraArgs={"ContentType": content_type},
        )
        if self.public_base_url:
            return f"{self.public_base_url}/{key}"
        return f"https://{self.bucket_name}.s3.{self.region}.amazonaws.com/{key}"


def get_media_host(settings: Settings | None = None) -> MediaHost:
    """Factory returning the configured MediaHost implementation."""
    cfg = settings or get_settings()
    if cfg.media_host_backend.lower() == "s3":
        return S3MediaHost(
            bucket_name=cfg.s3_bucket_name,
            access_key_id=cfg.s3_access_key_id,
            secret_access_key=cfg.s3_secret_access_key,
            region=cfg.s3_region,
            endpoint_url=cfg.s3_endpoint_url,
            public_base_url=cfg.s3_public_base_url,
        )
    return LocalTunnelMediaHost(
        media_dir=cfg.local_media_dir,
        public_base_url=cfg.public_base_url,
    )
