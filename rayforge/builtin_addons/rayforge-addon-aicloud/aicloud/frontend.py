"""Frontend entry point for the AI Depth addon.

Adds one action to the Tools menu, enabled when a raster part is
selected, plus the addon's settings page and its activation step.
"""

from __future__ import annotations

import logging
from gettext import gettext as _
from typing import TYPE_CHECKING, cast

from gi.repository import Gio, GLib

from rayforge.addon_mgr.activation import ActivationReason
from rayforge.core.hooks import hookimpl
from rayforge.ui_gtk.action_registry import MenuPlacement, action_registry

from .settings import load_settings
from .widgets.depth_dialog import DepthMapDialog
from .widgets.settings_page import AICloudPage

if TYPE_CHECKING:
    from rayforge.ui_gtk.mainwindow import MainWindow

logger = logging.getLogger(__name__)

ADDON_NAME = "aicloud"
DEPTH_ACTION = "aicloud-generate-depth"


@hookimpl
def register_activations(activation_registry):
    """Ask to be told when the addon becomes effective."""
    activation_registry.register(ADDON_NAME, _on_activate)


def _on_activate(context) -> None:
    """Points a new user at the settings page.

    The addon is useless without an API key, and the menu action would
    otherwise fail with a message the user has to act on elsewhere. On
    startup the offer is deferred to idle so it does not stack a modal
    on top of the window still being constructed.

    Only the first run asks: someone who dismissed the dialog should not
    be asked again on every launch.
    """
    settings = load_settings()
    if settings.api_key:
        return

    if context.reason is ActivationReason.TIER_CHANGED:
        return

    if settings.activation_prompted:
        return

    GLib.idle_add(_offer_setup)


def _offer_setup() -> bool:
    """Opens the addon's settings page and marks the offer as made."""
    from .settings import save_settings

    settings = load_settings()
    settings.activation_prompted = True
    save_settings(settings)

    window = _main_window()
    if window is None:
        logger.debug("No window yet; skipping the AI Depth setup offer")
        return GLib.SOURCE_REMOVE

    window.present_addon_settings(ADDON_NAME)
    return GLib.SOURCE_REMOVE


def _main_window() -> MainWindow | None:
    """The main window, via the action registry that holds it."""
    return cast("MainWindow | None", action_registry.window)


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
    return _selected_part(action_manager) is not None


@hookimpl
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


@hookimpl
def register_settings_pages(settings_page_registry):
    """Contribute the AI Depth settings page."""
    settings_page_registry.register(AICloudPage, addon_name=ADDON_NAME)
