# flake8: noqa: E402
"""Owns the MCP server for the addon's lifetime.

The server runs on its own asyncio event loop in a background thread,
so it never blocks the GTK main loop. Tool handlers that touch the
document hop back to the main thread through the callback passed in
here.

The settings page restarts the endpoint through :func:`restart` when
the bind address or port changes.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import gi

gi.require_version("Gtk", "4.0")

from gi.repository import GLib, Gtk

from rayforge import __version__
from rayforge.core.addon_mgr.activation import ActivationContext

from .protocol import McpProtocol, ToolRegistry
from .server import McpHttpServer
from .settings import load_settings
from .tools import ToolContext

logger = logging.getLogger(__name__)

MAIN_THREAD_TIMEOUT = 60.0

_window: Any | None = None
_server: McpHttpServer | None = None


def set_window(window: Any) -> None:
    """Remember the main window the tools operate on."""
    global _window
    _window = window


def current_server() -> McpHttpServer | None:
    """The listening server, or None when it is not running."""
    return _server


def activate(context: ActivationContext) -> None:
    """Start the server when the addon becomes active."""
    if _server is not None:
        return
    error = _start()
    if error:
        logger.error("The MCP server could not start: %s", error)


def deactivate() -> None:
    """Stop the server when the addon is disabled or unloaded."""
    _stop()


def restart() -> str | None:
    """Restart the endpoint with the current settings.

    Returns:
        An error message when the server could not start, else None.
    """
    _stop()
    return _start()


def _run_on_main(func: Any, *args: Any) -> Any:
    """Run func on the GTK main thread and return its result."""
    done = threading.Event()
    box: dict[str, Any] = {}

    def run() -> bool:
        try:
            box["result"] = func(*args)
        except BaseException as error:  # noqa: BLE001 - re-raised below
            box["error"] = error
        finally:
            done.set()
        return GLib.SOURCE_REMOVE

    GLib.idle_add(run)
    if not done.wait(timeout=MAIN_THREAD_TIMEOUT):
        raise TimeoutError("The Rayforge main thread did not respond")
    if "error" in box:
        raise box["error"]
    return box.get("result")


def _find_window() -> Any | None:
    if _window is not None:
        return _window
    for widget in Gtk.Window.list_toplevels():
        if hasattr(widget, "doc_editor"):
            return widget
    return None


def _start() -> str | None:
    """Build and start the server from the current settings."""
    global _server
    window = _find_window()
    if window is None:
        return "The Rayforge window is not available"

    tool_context = ToolContext(window, _run_on_main)
    protocol = McpProtocol(
        ToolRegistry(tool_context.tools()),
        server_version=__version__ or "unknown",
    )
    settings = load_settings()
    server = McpHttpServer(
        protocol,
        host=settings.bind_address,
        port=settings.port,
    )
    try:
        server.start()
    except (OSError, RuntimeError) as error:
        return str(error)
    _server = server
    logger.info(
        "MCP server listening on http://%s:%s/mcp",
        server.host,
        server.port,
    )
    return None


def _stop() -> None:
    global _server
    if _server is not None:
        _server.stop()
        _server = None
