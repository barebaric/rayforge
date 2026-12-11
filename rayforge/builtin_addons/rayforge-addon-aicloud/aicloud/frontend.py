"""Frontend entry point for the AI Depth addon.

Adds one action to the Tools menu, enabled when a raster part is
selected, and contributes the Rayforge Cloud provider kind so the
service is configured in the AI settings like any other provider.
"""

from __future__ import annotations

import logging
from gettext import gettext as _
from typing import TYPE_CHECKING, cast

from gi.repository import Gio, GLib

from rayforge.context import get_context
from rayforge.core.ai import AIProviderConfig
from rayforge.core.hooks import hookimpl
from rayforge.ui_gtk.action_registry import MenuPlacement, action_registry

from .provider import (
    PROVIDER_KIND_ID,
    find_provider_config,
    provider_kind,
)
from .settings import DEFAULT_SERVER_URL, load_settings, save_settings
from .widgets.depth_dialog import DepthMapDialog

if TYPE_CHECKING:
    from rayforge.ui_gtk.mainwindow import MainWindow

logger = logging.getLogger(__name__)

ADDON_NAME = "aicloud"
DEPTH_ACTION = "aicloud-generate-depth"


@hookimpl
def register_activations(activation_registry):
    """Ask to be told when the addon becomes effective."""
    activation_registry.register(ADDON_NAME, _on_activate)


@hookimpl
def register_ai_provider_kinds(ai_provider_kind_registry):
    """Contribute the Rayforge Cloud kind to the AI settings page."""
    ai_provider_kind_registry.register(provider_kind())


def _on_activate(context) -> None:
    """Adopts a pre-provider configuration, then offers first-run setup.

    Older releases stored the server URL, API key and licence key in
    the addon's own settings file; one provider config is seeded from
    it so a user upgrading keeps working without re-entering anything.

    The addon is useless without a provider, and the menu action would
    otherwise fail with a message the user has to act on elsewhere. On
    startup the offer is deferred to idle so it does not stack a modal
    on top of the window still being constructed.

    Only the first run asks: someone who dismissed the dialog should
    not be asked again on every launch.
    """
    _migrate_legacy_settings()

    settings = load_settings()
    if settings.activation_prompted:
        return

    if find_provider_config() is not None:
        return

    settings.activation_prompted = True
    save_settings(settings)
    GLib.idle_add(_offer_setup)


def _migrate_legacy_settings() -> None:
    """Seeds one provider config from the addon's old settings file.

    The file is left in place: it still holds the conversion defaults
    the dialog persists, and deleting a user's data from an upgrade
    path is not ours to decide.
    """
    legacy = load_settings()
    if not (legacy.api_key or legacy.license_key):
        return

    if find_provider_config() is not None:
        return

    context = get_context()
    config = AIProviderConfig(
        id=PROVIDER_KIND_ID,
        name=_("Rayforge Cloud"),
        provider_type=PROVIDER_KIND_ID,
        api_key=legacy.api_key,
        base_url=legacy.server_url or DEFAULT_SERVER_URL,
        default_model="",
        options={
            "license_key": legacy.license_key,
            "license_product_id": legacy.license_product_id,
        },
    )
    context.ai_service.add_provider(config)
    logger.info("Adopted the addon settings file into an AI provider")


def _offer_setup() -> bool:
    """Opens the AI settings page and marks the offer as made."""
    window = _main_window()
    if window is None:
        logger.debug("No window yet; skipping the AI Depth setup offer")
        return GLib.SOURCE_REMOVE

    presenter = getattr(window, "open_app_settings", None)
    if presenter is None:
        logger.warning("No window can open the application settings")
        return GLib.SOURCE_REMOVE
    presenter("ai")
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
    part = _selected_part(action_manager)
    if part is None:
        return False
    # A part with no size yet would convert into a 1x1mm sliver; the
    # depth service cannot do anything useful with it either.
    width_mm, height_mm = part.size
    return width_mm > 1e-6 and height_mm > 1e-6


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
