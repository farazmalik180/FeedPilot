"""Free AI image generation engine with graceful offline Pillow fallback.

Uses Pollinations.ai's free no-key Flux endpoint (`https://image.pollinations.ai/prompt/...`)
when running in Live mode so any user can generate custom visuals directly from chat
prompts without paid image API keys. In DRY-RUN mode or when network generation fails,
falls back cleanly to Pillow-generated studio cards.
"""

from __future__ import annotations

import hashlib
import io
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Optional
import httpx
from PIL import Image

from tools.visual_engine import create_sample_image

POLLINATIONS_PROMPT_BASE = "https://image.pollinations.ai/prompt"

ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "4:5": (1024, 1280),
    "9:16": (768, 1344),
}


def build_image_prompt(topic: str, niche: str = "", overlay_text: str = "") -> str:
    """Build a crisp editorial image prompt suitable for Instagram visuals."""
    base = (topic or "modern creator workspace").strip()
    if len(base) < 24 and niche:
        base = f"{base}, {niche}"
    if overlay_text:
        base = f"{base}, visual focus matching theme '{overlay_text}'"
    return (
        f"{base}, modern clean editorial illustration, vibrant studio lighting, "
        "high contrast composition, minimal background, no text watermark"
    )


def generate_free_ai_image(
    prompt: str,
    output_path: str,
    aspect_ratio: str = "4:5",
    dry_run: bool = False,
    seed: Optional[int] = None,
    http_get: Optional[Callable[..., Any]] = None,
    subtitle: str = "FeedPilot Studio Asset",
) -> tuple[str, str]:
    """Generate an image for `prompt` and return `(file_path, source_tag)`.

    Returns `(".../file.jpg", "dry_run_card")` in dry-run mode, `(".../file.jpg", "pollinations_free")`
    when live AI generation succeeds, or falls back to `(".../file.jpg", "pillow_fallback")`.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dry_run:
        saved = create_sample_image(
            str(dest),
            title=prompt[:34] or "FeedPilot Post",
            subtitle=subtitle,
        )
        return saved, "dry_run_card"

    width, height = ASPECT_DIMENSIONS.get(aspect_ratio, (1024, 1280))
    if seed is None:
        seed = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16) % 1_000_000
    encoded_prompt = urllib.parse.quote(prompt[:400], safe="")
    url = f"{POLLINATIONS_PROMPT_BASE}/{encoded_prompt}"
    fetcher = http_get or httpx.get

    try:
        resp = fetcher(
            url,
            params={
                "width": width,
                "height": height,
                "nologo": "true",
                "seed": seed,
            },
            timeout=35.0,
            follow_redirects=True,
        )
        if getattr(resp, "status_code", 500) == 200 and getattr(resp, "content", b""):
            with Image.open(io.BytesIO(resp.content)) as img:
                rgb = img.convert("RGB")
                rgb.save(dest, format="JPEG", quality=92, optimize=True)
            return str(dest), "pollinations_free"
    except Exception:
        pass

    saved = create_sample_image(
        str(dest),
        title=prompt[:34] or "FeedPilot Post",
        subtitle=subtitle,
    )
    return saved, "pillow_fallback"
