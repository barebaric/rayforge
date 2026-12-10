# flake8: noqa: E402
"""Frontend entry point for the built-in MCP server addon.

The addon runs the MCP endpoint for as long as it is enabled. The
window is captured in ``main_window_ready``; the activation callback
starts the server, and the unload callback stops it. Activation can
also happen when the user enables the addon at runtime, which is why
the window is looked up from the running application if startup has
already passed.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import gi

gi.require_version("Gtk", "4.0")

from gi.repository import GLib, Gtk

from rayforge import __version__
from rayforge.core.addon_mgr.activation import ActivationContext
from rayforge.core.hooks import hookimpl

from .protocol import McpProtocol, ToolRegistry
from .server import DEFAULT_PORT, McpHttpServer
from .tools import ToolContext

logger = logging.getLogger(__name__)

ADDON_NAME = "mcp"
MAIN_THREAD_TIMEOUT = 60.0

_window: Any | None = None
_server: McpHttpServer | None = None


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


def _configured_port() -> int:
    raw = os.environ.get("RAYFORGE_MCP_PORT")
    if not raw:
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError:
        logger.warning("Ignoring invalid RAYFORGE_MCP_PORT value %r", raw)
        return DEFAULT_PORT
    if not 1 <= port <= 65535:
        logger.warning("Ignoring out-of-range RAYFORGE_MCP_PORT value %r", raw)
        return DEFAULT_PORT
    return port


def _activate(context: ActivationContext) -> None:
    global _server
    if _server is not None:
        return
    window = _find_window()
    if window is None:
        logger.warning("The MCP addon has no window to attach to")
        return

    tool_context = ToolContext(window, _run_on_main)
    protocol = McpProtocol(
        ToolRegistry(tool_context.tools()),
        server_version=__version__ or "unknown",
    )
    server = McpHttpServer(protocol, port=_configured_port())
    try:
        server.start()
    except (OSError, RuntimeError) as error:
        logger.error(
            "The MCP server could not listen on %s:%s: %s",
            server.host,
            server.port,
            error,
        )
        return
    _server = server
    logger.info(
        "MCP server listening on http://%s:%s/mcp",
        server.host,
        server.port,
    )


def _deactivate() -> None:
    global _server
    if _server is not None:
        _server.stop()
        _server = None


@hookimpl
def main_window_ready(main_window: Any) -> None:
    global _window
    _window = main_window


@hookimpl
def register_activations(activation_registry) -> None:
    activation_registry.register(ADDON_NAME, _activate)


@hookimpl
def register_unloads(unload_registry) -> None:
    unload_registry.register(ADDON_NAME, _deactivate)
