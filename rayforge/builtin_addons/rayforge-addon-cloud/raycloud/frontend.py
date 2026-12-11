"""Frontend entry point for the Rayforge Cloud addon.

The addon contributes a generic account settings page and lets each
hosted service register its own menu actions.
"""

from __future__ import annotations

from rayforge.core.hooks import hookimpl

from .services.assistant.frontend import (
    register_actions as register_assistant_actions,
)
from .services.assistant.frontend import (
    register_bottom_panel_items as register_assistant_panel,
)
from .services.depthmap.frontend import (
    register_actions as register_depth_actions,
)
from .services.issues.frontend import (
    register_actions as register_issue_actions,
)
from .settings import ADDON_NAME
from .settings_page import RayforgeCloudSettingsPage


@hookimpl
def register_settings_pages(settings_page_registry):
    """Contribute the Rayforge Cloud connection page to Settings."""
    settings_page_registry.register(
        RayforgeCloudSettingsPage, addon_name=ADDON_NAME
    )


@hookimpl
def register_bottom_panel_items(bottom_panel_registry):
    """Contribute the assistant panel to the bottom dock."""
    register_assistant_panel(bottom_panel_registry)


@hookimpl
def register_actions(action_registry):
    """Register the actions of every cloud service."""
    register_depth_actions(action_registry)
    register_assistant_actions(action_registry)
    register_issue_actions(action_registry)
