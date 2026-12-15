"""Unified Streamlit Space / single-command entrypoint for FeedPilot.

Ensures the FastAPI backend is running locally on 127.0.0.1:8000 (for single-container
deployments such as Hugging Face Spaces) and executes `ui/app.py`.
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


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((host, port)) == 0


@st.cache_resource
def _ensure_embedded_backend() -> bool:
    """Start FastAPI in a daemon thread if API_BASE_URL is local and not already listening."""
    api_url = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
    if "localhost" not in api_url and "127.0.0.1" not in api_url:
        return False
    if _port_open("127.0.0.1", 8000):
        return True

    os.environ.setdefault("API_BASE_URL", "http://127.0.0.1:8000")

    def _serve() -> None:
        config = uvicorn.Config("api.main:app", host="127.0.0.1", port=8000, log_level="warning")
        server = uvicorn.Server(config)
        server.run()

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    for _ in range(30):
        if _port_open("127.0.0.1", 8000):
            return True
        time.sleep(0.2)
    return False


if os.getenv("FEEDPILOT_EMBED_API", "true").lower() == "true":
    _ensure_embedded_backend()

ui_file = Path(__file__).resolve().parent / "ui" / "app.py"
runpy.run_path(str(ui_file), run_name="__main__")
