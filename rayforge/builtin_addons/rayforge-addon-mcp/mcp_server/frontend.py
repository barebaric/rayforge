"""Frontend entry point for the built-in MCP server addon.

The addon runs the MCP endpoint for as long as it is enabled and
contributes its bind address and port settings to the Settings dialog.
The window is captured in ``main_window_ready``; the activation
callback starts the server, and the unload callback stops it.
Activation can also happen when the user enables the addon at runtime,
which is why the window is looked up from the running application if
startup has already passed.
"""

from __future__ import annotations

from rayforge.core.hooks import hookimpl

from .service import activate, deactivate, set_window
from .settings import ADDON_NAME
from .settings_page import McpSettingsPage


@hookimpl
def main_window_ready(main_window) -> None:
    set_window(main_window)


@hookimpl
def register_activations(activation_registry) -> None:
    activation_registry.register(ADDON_NAME, activate)


@hookimpl
def register_unloads(unload_registry) -> None:
    unload_registry.register(ADDON_NAME, deactivate)


@hookimpl
def register_settings_pages(settings_page_registry) -> None:
    """Contribute the server address settings to the Settings dialog."""
    settings_page_registry.register(McpSettingsPage, addon_name=ADDON_NAME)
