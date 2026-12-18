"""Unified Streamlit / cloud entrypoint for FeedPilot.

Enables zero-socket in-process FastAPI ASGI routing when running standalone
(e.g. Streamlit Community Cloud) so there are no TCP port conflicts or cold-start
uvicorn connection timeouts, then executes `ui/app.py`.
"""

from __future__ import annotations

import os
import runpy
from pathlib import Path

configured_api = os.getenv("API_BASE_URL", "").strip()
is_external_api = bool(
    configured_api
    and "localhost" not in configured_api
    and "127.0.0.1" not in configured_api
)

if os.getenv("FEEDPILOT_EMBED_API", "true").lower() == "true" and not is_external_api:
    os.environ.setdefault("FEEDPILOT_INPROCESS_ASGI", "true")

ui_file = Path(__file__).resolve().parent / "ui" / "app.py"
runpy.run_path(str(ui_file), run_name="__main__")
