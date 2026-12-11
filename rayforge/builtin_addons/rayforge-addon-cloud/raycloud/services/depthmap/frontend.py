"""Tools menu entry for the depth map service."""

from __future__ import annotations

import logging
from gettext import gettext as _

from gi.repository import Gio

from rayforge.ui_gtk.action_registry import MenuPlacement

from ...settings import ADDON_NAME
from .dialog import DepthMapDialog

logger = logging.getLogger(__name__)

DEPTH_ACTION = "raycloud-generate-depth"


def _selected_part(action_manager):
    """The single selected part, or None when the action does not apply.

    The depth model works per image, so the action requires exactly one
    workpiece: a multi-selection would be ambiguous.
    """
    workpieces = action_manager.win.surface.get_selected_workpieces()
    if len(workpieces) != 1:
        return None
    return workpieces[0]


def _can_convert(action_manager) -> bool:
    part = _selected_part(action_manager)
    if part is None:
        return False
    # A part with no size yet would convert into a 1x1mm sliver; the
    # depth service cannot do anything useful with it either.
    width_mm, height_mm = part.size
    return width_mm > 1e-6 and height_mm > 1e-6


def register_actions(action_registry):
    """Register the depth conversion action in the Tools menu."""
    action = Gio.SimpleAction.new(DEPTH_ACTION, None)

    def on_activate(action, param) -> None:
        window = action_registry.window
        selection = window.surface.get_selected_workpieces()
        if len(selection) != 1:
            return
        workpiece = selection[0]

        dialog = DepthMapDialog(
            parent=window,
            editor=window.doc_editor,
            workpiece=workpiece,
        )
        dialog.present()

    action.connect("activate", on_activate)
    action_registry.register(
        action_name=DEPTH_ACTION,
        action=action,
        addon_name=ADDON_NAME,
        label=_("Generate Depth Map..."),
        menu=MenuPlacement(menu_id="tools", priority=62),
        enabled_when=_can_convert,
    )
    logger.debug("Registered %s", DEPTH_ACTION)
