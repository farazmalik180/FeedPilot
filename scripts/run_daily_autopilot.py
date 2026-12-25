"""Headless entrypoint for scheduled daily autonomous posting (e.g. GitHub Actions cron)."""

from __future__ import annotations

import json
import os
import sys

from config import get_settings
from flows.autopilot_flow import run_autonomous_post
from models.schemas import AspectRatio


def main() -> int:
    cfg = get_settings()
    topic = os.getenv("AUTOPILOT_TOPIC", "").strip() or None
    ratio_raw = os.getenv("AUTOPILOT_ASPECT_RATIO", "9:16").strip()
    ratio = AspectRatio(ratio_raw) if ratio_raw in ("1:1", "4:5", "9:16") else AspectRatio.STORY_REEL
    language = os.getenv("AUTOPILOT_LANGUAGE", "English").strip() or "English"

    result = run_autonomous_post(
        topic=topic,
        aspect_ratio=ratio,
        watermark_text=cfg.feedpilot_default_handle or "@agenticai470",
        language=language,
    )
    print(json.dumps(result, indent=2, default=str))
    return 0 if str(result.get("status")) in ("PUBLISHED", "PostStatus.PUBLISHED") else 1


if __name__ == "__main__":
    sys.exit(main())
