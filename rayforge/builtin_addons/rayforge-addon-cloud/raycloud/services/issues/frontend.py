"""Help-menu integration for issue reporting."""

from __future__ import annotations

import logging
from gettext import gettext as _

from gi.repository import Gio

from rayforge.ui_gtk.action_registry import MenuPlacement

from ...settings import ADDON_NAME
from .dialog import IssueDialog

logger = logging.getLogger(__name__)

ISSUE_ACTION = "raycloud-issues"


def register_actions(action_registry):
    """Register the action that opens the issue dialog."""
    action = Gio.SimpleAction.new(ISSUE_ACTION, None)

    def on_report(action, param) -> None:
        window = action_registry.window
        dialog = IssueDialog(
            window, editor=getattr(window, "doc_editor", None)
        )
        dialog.present()

    action.connect("activate", on_report)
    action_registry.register(
        action_name=ISSUE_ACTION,
        action=action,
        addon_name=ADDON_NAME,
        label=_("Report an Issue..."),
        menu=MenuPlacement(menu_id="help", priority=64),
    )
    logger.debug("Registered %s", ISSUE_ACTION)
