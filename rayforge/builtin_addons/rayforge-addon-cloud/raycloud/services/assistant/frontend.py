"""Bottom-panel and Tools-menu integration for the assistant."""

from __future__ import annotations

import logging
from gettext import gettext as _

from gi.repository import Gio

from rayforge.core.panel_registry import BottomPanelItem
from rayforge.ui_gtk.action_registry import MenuPlacement

from ...settings import ADDON_NAME
from .panel import AssistantPanel

logger = logging.getLogger(__name__)

ASK_ACTION = "raycloud-assistant"
PANEL_NAME = "assistant"


def register_bottom_panel_items(bottom_panel_registry):
    """Contribute the Ask Rayforge panel to the bottom dock."""
    bottom_panel_registry.register(
        BottomPanelItem(
            name=PANEL_NAME,
            label=_("Assistant"),
            icon_name="chat-symbolic",
            factory=AssistantPanel,
            buddy="controls",
        ),
        addon_name=ADDON_NAME,
    )


def register_actions(action_registry):
    """Register the action that reveals the assistant panel."""
    action = Gio.SimpleAction.new(ASK_ACTION, None)

    def on_ask(action, param) -> None:
        window = action_registry.window
        if not window.show_bottom_panel_item(PANEL_NAME):
            logger.warning("The assistant panel is not available")

    action.connect("activate", on_ask)
    action_registry.register(
        action_name=ASK_ACTION,
        action=action,
        addon_name=ADDON_NAME,
        label=_("Ask Rayforge..."),
        menu=MenuPlacement(menu_id="tools", priority=63),
    )
    logger.debug("Registered %s", ASK_ACTION)
