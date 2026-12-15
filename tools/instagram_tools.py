"""CrewAI tools for Instagram API publishing, comment retrieval, and insights."""

import json
from typing import Optional
from crewai.tools import tool

from config import get_settings
from tools.instagram_api import InstagramClient
from tools.media_host import get_media_host
from tools.security import sanitize_untrusted_comment


@tool("expose_media_public_url")
def expose_media_public_url_tool(local_path: str) -> str:
    """Expose a local edited image via the configured MediaHost (local tunnel or S3) and return its public URL."""
    host = get_media_host(get_settings())
    return host.publish_file(local_path)


@tool("publish_instagram_post")
def publish_instagram_post_tool(
    image_urls_json: str,
    caption: str,
    alt_texts_json: str = "[]",
    post_format: str = "single_image",
) -> str:
    """Publish a single image or carousel post via Official Instagram API with Business Login.

    image_urls_json: JSON list of public HTTPS image URLs.
    """
    urls = json.loads(image_urls_json)
    alt_texts = json.loads(alt_texts_json) if alt_texts_json else []
    client = InstagramClient(get_settings())
    if post_format == "carousel" or len(urls) > 1:
        res = client.publish_carousel(image_urls=urls, caption=caption, alt_texts=alt_texts)
    else:
        alt = alt_texts[0] if alt_texts else None
        res = client.publish_single_image(image_url=urls[0], caption=caption, alt_text=alt)
    return json.dumps(res)


@tool("fetch_sanitized_instagram_comments")
def fetch_sanitized_comments_tool(media_id: Optional[str] = None) -> str:
    """Fetch Instagram comments and wrap every comment in untrusted data envelopes to block prompt injection."""
    client = InstagramClient(get_settings())
    raw_comments = client.fetch_comments(media_id=media_id)
    wrapped = []
    for c in raw_comments:
        scan = sanitize_untrusted_comment(
            comment_id=c["ig_comment_id"],
            username=c["username"],
            text=c["text"],
        )
        wrapped.append(
            {
                "ig_comment_id": c["ig_comment_id"],
                "ig_media_id": c["ig_media_id"],
                "username": c["username"],
                "untrusted_envelope": scan.sanitized_data_block,
                "prompt_injection_detected": scan.prompt_injection_detected,
                "injection_reasons": scan.injection_reasons,
                "is_sensitive": scan.is_sensitive,
                "sensitivity_reasons": scan.sensitivity_reasons,
            }
        )
    return json.dumps(wrapped)


@tool("fetch_verified_instagram_insights")
def fetch_verified_insights_tool() -> str:
    """Fetch verified account and media insights from Instagram API (or dry-run fixture). Never fabricates data."""
    client = InstagramClient(get_settings())
    return json.dumps(client.fetch_weekly_insights())
