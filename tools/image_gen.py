"""Free AI image generation engine with multi-provider fallback and Pillow safety net.

Provider chain in Live mode:
1. `black-forest-labs-flux-1-schnell.hf.space` (free no-key FLUX.1-schnell Space, ~4s)
2. `image.pollinations.ai` (free no-key backup endpoint)
3. Pillow studio card (`create_sample_image`) when offline or in DRY-RUN mode.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Optional
import httpx
from PIL import Image

from tools.visual_engine import create_sample_image

FLUX_SPACE_BASE = "https://black-forest-labs-flux-1-schnell.hf.space"
POLLINATIONS_PROMPT_BASE = "https://image.pollinations.ai/prompt"

ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "4:5": (1024, 1280),
    "9:16": (896, 1600),
}


def build_image_prompt(topic: str, niche: str = "", overlay_text: str = "") -> str:
    """Build a crisp high-resolution editorial image prompt suitable for Instagram visuals."""
    base = (topic or "modern creator workspace").strip()
    if len(base) < 24 and niche:
        base = f"{base}, {niche}"
    if overlay_text:
        base = f"{base}, visual focus matching theme '{overlay_text}'"
    return (
        f"{base}, ultra-detailed 3D editorial visual, cinematic volumetric lighting, "
        "sharp focus, rich contrast, clean modern composition, no text watermark"
    )


def _save_image_bytes(raw_bytes: bytes, dest: Path) -> str:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        rgb.save(dest, format="JPEG", quality=96, optimize=True)
    return str(dest)


def _generate_via_hf_flux_space(
    prompt: str,
    width: int,
    height: int,
    seed: int,
    http_get: Callable[..., Any],
    http_post: Callable[..., Any],
) -> Optional[bytes]:
    """Generate image bytes using the free public FLUX.1-schnell Gradio Space API."""
    call_resp = None
    for attempt in range(2):
        call_resp = http_post(
            f"{FLUX_SPACE_BASE}/gradio_api/call/infer",
            json={"data": [prompt[:400], seed, True, width, height, 4]},
            timeout=20.0,
        )
        if getattr(call_resp, "status_code", 500) == 200:
            break
        if attempt == 0 and getattr(call_resp, "status_code", 500) in (429, 502, 503):
            import time

            time.sleep(2.0)
    if getattr(call_resp, "status_code", 500) != 200:
        return None
    event_id = (call_resp.json() or {}).get("event_id")
    if not event_id:
        return None

    sse_resp = http_get(f"{FLUX_SPACE_BASE}/gradio_api/call/infer/{event_id}", timeout=60.0)
    if getattr(sse_resp, "status_code", 500) != 200:
        return None
    text = getattr(sse_resp, "text", "") or ""
    matches = re.findall(r"^data:\s*(.+)$", text, flags=re.MULTILINE)
    if not matches:
        return None
    payload = json.loads(matches[-1])
    if not isinstance(payload, list) or not payload:
        return None
    first = payload[0]
    file_url = first.get("url") if isinstance(first, dict) else None
    if not file_url:
        return None
    img_resp = http_get(file_url, timeout=30.0, follow_redirects=True)
    if getattr(img_resp, "status_code", 500) == 200 and getattr(img_resp, "content", b""):
        return bytes(img_resp.content)
    return None


def generate_free_ai_image(
    prompt: str,
    output_path: str,
    aspect_ratio: str = "4:5",
    dry_run: bool = False,
    seed: Optional[int] = None,
    http_get: Optional[Callable[..., Any]] = None,
    http_post: Optional[Callable[..., Any]] = None,
    subtitle: str = "FeedPilot Studio Asset",
    background_only: bool = False,
) -> tuple[str, str]:
    """Generate an image for `prompt` and return `(file_path, source_tag)`.

    Returns `(".../file.jpg", "dry_run_card")` in dry-run mode, `(".../file.jpg", "hf_flux_schnell")`
    or `(".../file.jpg", "pollinations_free")` when live AI generation succeeds, or falls back cleanly
    to `(".../file.jpg", "pillow_fallback")`.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    target_size = ASPECT_DIMENSIONS.get(aspect_ratio, (1024, 1280))

    if dry_run:
        saved = create_sample_image(
            str(dest),
            title=prompt[:64] or "FeedPilot Post",
            subtitle=subtitle,
            size=target_size,
            background_only=background_only,
        )
        return saved, "dry_run_card"

    width, height = target_size
    if seed is None:
        seed = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16) % 1_000_000
    fetcher = http_get or httpx.get
    poster = http_post or httpx.post

    # 1. Primary: Free FLUX.1-schnell Hugging Face Space
    try:
        flux_bytes = _generate_via_hf_flux_space(prompt, width, height, seed, fetcher, poster)
        if flux_bytes:
            return _save_image_bytes(flux_bytes, dest), "hf_flux_schnell"
    except Exception:
        pass

    # 2. Secondary: Pollinations.ai free endpoint
    encoded_prompt = urllib.parse.quote(prompt[:400], safe="")
    url = f"{POLLINATIONS_PROMPT_BASE}/{encoded_prompt}"
    try:
        resp = fetcher(
            url,
            params={
                "width": width,
                "height": height,
                "nologo": "true",
                "seed": seed,
            },
            timeout=25.0,
            follow_redirects=True,
        )
        if getattr(resp, "status_code", 500) == 200 and getattr(resp, "content", b""):
            return _save_image_bytes(bytes(resp.content), dest), "pollinations_free"
    except Exception:
        pass

    saved = create_sample_image(
        str(dest),
        title=prompt[:64] or "FeedPilot Post",
        subtitle=subtitle,
        size=target_size,
        background_only=background_only,
    )
    return saved, "pillow_fallback"
