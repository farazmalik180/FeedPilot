"""Unified Streamlit Space / single-command entrypoint for FeedPilot.

Starts an embedded FastAPI backend on a fresh local port (preventing stale-process
collisions across hot reloads on cloud hosts) and executes `ui/app.py`.
"""

from __future__ import annotations

import os
import runpy
import socket
import threading
import time
from pathlib import Path
import streamlit as st
import uvicorn

APP_BACKEND_VERSION = "0.3.0"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((host, port)) == 0


@st.cache_resource
def _start_embedded_backend(version: str) -> str:
    """Start current FastAPI app in a daemon thread on a dedicated free local port."""
    _ = version  # Cache-bust key when backend routes/version change
    port = _find_free_port()

    def _serve() -> None:
        config = uvicorn.Config(
            "api.main:app", host="127.0.0.1", port=port, log_level="warning"
        )
        server = uvicorn.Server(config)
        server.run()

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    for _ in range(40):
        if _port_open("127.0.0.1", port):
            break
        time.sleep(0.2)
    return f"http://127.0.0.1:{port}"


configured_api = os.getenv("API_BASE_URL", "").strip()
is_external_api = bool(
    configured_api
    and "localhost" not in configured_api
    and "127.0.0.1" not in configured_api
)

if os.getenv("FEEDPILOT_EMBED_API", "true").lower() == "true" and not is_external_api:
    os.environ["API_BASE_URL"] = _start_embedded_backend(APP_BACKEND_VERSION)

ui_file = Path(__file__).resolve().parent / "ui" / "app.py"
runpy.run_path(str(ui_file), run_name="__main__")
