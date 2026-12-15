"""Local Web GUI (FastAPI + SSE) for FishHarness observability and control."""

from fish_harness.gui.server import (
    ALLOWED_SUPPORT_ASSETS,
    TraceEventBus,
    collect_config_secrets,
    create_gui_app,
    sanitize_secrets,
)

__all__ = [
    "ALLOWED_SUPPORT_ASSETS",
    "TraceEventBus",
    "collect_config_secrets",
    "create_gui_app",
    "sanitize_secrets",
]
