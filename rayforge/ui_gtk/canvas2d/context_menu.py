from __future__ import annotations

import logging
from collections.abc import Callable
from gettext import gettext as _
from typing import TYPE_CHECKING, Optional

from gi.repository import Gdk, Gio, GLib, Gtk

from ...core.registration import RegistryEntry, register_registry
from ..shared.keyboard import PRIMARY_ACCEL

if TYPE_CHECKING:
    from ...core.item import DocItem
    from .surface import WorkSurface

logger = logging.getLogger(__name__)

ContextMenuHandler = Callable[
    ["WorkSurface", Optional["DocItem"], Gtk.Gesture, Gio.Menu], None
]


class ContextMenuExtensionRegistry:
    """
    Registry for context menu extension handlers.

    Handlers are called when a context menu is about to be shown,
    allowing addons to add custom menu items.
    """

    def __init__(self):
        self._handlers: list[ContextMenuHandler] = []
        self._addon_map: dict[str, str] = {}

    def register(self, handler: ContextMenuHandler, addon_name: str):
        """Register a context menu extension handler."""
        self._handlers.append(handler)
        if addon_name:
            self._addon_map[handler.__name__] = addon_name
        logger.debug(f"Registered context menu handler: {handler.__name__}")

    def unregister(self, handler: ContextMenuHandler) -> bool:
        """Unregister a context menu extension handler."""
        try:
            self._handlers.remove(handler)
            self._addon_map.pop(handler.__name__, None)
            return True
        except ValueError:
            return False

    def unregister_all_from_addon(self, addon_name: str) -> int:
        """
        Unregister all handlers registered by a specific addon.

        Args:
            addon_name: The name of the addon to clean up

        Returns:
            The number of handlers unregistered
        """
        to_remove = [
            h
            for h in self._handlers
            if self._addon_map.get(h.__name__) == addon_name
        ]
        for h in to_remove:
            self._handlers.remove(h)
            self._addon_map.pop(h.__name__, None)
        if to_remove:
            logger.debug(
                f"Unregistered {len(to_remove)} context menu handlers "
                f"from addon '{addon_name}'"
            )
        return len(to_remove)

    def invoke_all(
        self,
        surface: WorkSurface,
        item: DocItem | None,
        gesture: Gtk.Gesture,
        menu: Gio.Menu,
    ):
        """Invoke all registered handlers."""
        for handler in self._handlers:
            try:
                handler(surface, item, gesture, menu)
            except Exception:
                logger.exception(
                    f"Error in context menu handler {handler.__name__}"
                )


context_menu_extension_registry = ContextMenuExtensionRegistry()


def _populate_standard_items(menu: Gio.Menu):
    """
    Helper to append standard items to a menu using flat structure with
    separators.
    """
    menu.append_item(Gio.MenuItem.new(_("Group"), "win.group"))
    menu.append_item(Gio.MenuItem.new(_("Ungroup"), "win.ungroup"))

    # Separator
    menu.append_section(None, Gio.Menu.new())

    cleanup_menu = Gio.Menu.new()
    cleanup_menu.append_item(
        Gio.MenuItem.new(_("Break Apart"), "win.break-apart")
    )
    cleanup_menu.append_item(
        Gio.MenuItem.new(_("Close Paths…"), "win.close-paths")
    )
    cleanup_menu.append_item(
        Gio.MenuItem.new(_("Join Open Paths…"), "win.join-paths")
    )
    cleanup_menu.append_item(
        Gio.MenuItem.new(_("Delete Duplicates"), "win.delete-duplicates")
    )
    menu.append_submenu(_("Clean Up Paths"), cleanup_menu)

    # Separator
    menu.append_section(None, Gio.Menu.new())

    menu.append_item(
        Gio.MenuItem.new(_("Convert to Stock"), "win.convert-to-stock")
    )

    # Separator
    menu.append_section(None, Gio.Menu.new())

    menu.append_item(
        Gio.MenuItem.new(_("Reload from Disk"), "win.reload-source")
    )
    menu.append_item(
        Gio.MenuItem.new(_("Relink Source File\u2026"), "win.relink-source")
    )

    # Separator
    menu.append_section(None, Gio.Menu.new())

    menu.append_item(Gio.MenuItem.new(_("Remove"), "win.remove"))


def _create_item_context_menu() -> Gio.Menu:
    """Builds the standard context menu for DocItems."""
    menu = Gio.Menu.new()
    _populate_standard_items(menu)
    return menu


def _create_geometry_context_menu() -> Gio.Menu:
    """Builds the context menu for interacting with a workpiece's path."""
    menu = Gio.Menu.new()
    menu.append_item(Gio.MenuItem.new(_("Add Tab Here"), "win.tab-add"))
    return menu


def _create_tab_context_menu() -> Gio.Menu:
    """Builds the context menu for an existing tab handle."""
    menu = Gio.Menu.new()
    menu.append_item(Gio.MenuItem.new(_("Remove Tab"), "win.tab-remove"))
    return menu


# Pre-build and cache the menu models once when the module is loaded.
_MENU_MODELS = {
    "item": _create_item_context_menu(),
    "geometry": _create_geometry_context_menu(),
    "tab": _create_tab_context_menu(),
}


def _show_popover(
    surface: WorkSurface, x: float, y: float, menu_model: Gio.Menu
):
    """Helper to create and show a popover menu from a model."""
    popover = Gtk.PopoverMenu.new_from_model(menu_model)
    popover.set_parent(surface)
    popover.set_has_arrow(False)

    # Position usually defaults to bottom/right, rely on set_pointing_to for
    # exact placement.
    popover.set_position(Gtk.PositionType.RIGHT)

    # The gesture's bounding box cannot be used here: by release time
    # the only tracked point carries the release event, which
    # get_bounding_box() ignores and reports no position for.
    rect = Gdk.Rectangle()
    rect.x = int(x)
    rect.y = int(y)
    rect.width = 0
    rect.height = 0
    popover.set_pointing_to(rect)

    popover.connect("closed", _on_context_menu_closed, surface)
    popover.popup()


def _on_context_menu_closed(_popover: Gtk.Popover, surface: WorkSurface):
    """Drop the stored right-click position after the menu closes, so a
    later keyboard invocation of win.move-head-here cannot act on a
    stale point.

    GTK pops a popover menu down before activating the chosen item's
    action, so the clearing is deferred to an idle callback: a menu
    invocation consumes the position first, while closing the menu
    without a choice still clears it.
    """
    GLib.idle_add(_clear_click_position, surface)


def _clear_click_position(surface: WorkSurface) -> bool:
    surface.right_click_machine_pos = None
    return GLib.SOURCE_REMOVE


def show_item_context_menu(
    surface: WorkSurface,
    gesture: Gtk.Gesture,
    x: float,
    y: float,
    item: DocItem | None = None,
):
    """
    Displays the context menu for general items like WorkPieces or Groups.

    Emits the context_menu_requested signal and invokes registered extension
    handlers to allow addons to add custom menu items. The item parameter is
    passed to handlers so they can determine if the menu should be extended.
    """
    menu = Gio.Menu.new()
    _populate_standard_items(menu)

    # Invoke registered extension handlers
    context_menu_extension_registry.invoke_all(surface, item, gesture, menu)

    # Also emit signal for direct connections
    surface.context_menu_requested.send(
        surface, item=item, gesture=gesture, menu=menu
    )

    _show_popover(surface, x, y, menu)


def show_geometry_context_menu(
    surface: WorkSurface, gesture: Gtk.Gesture, x: float, y: float
):
    """Displays the context menu for adding a tab to a geometry path."""
    _show_popover(surface, x, y, _MENU_MODELS["geometry"])


def show_tab_context_menu(
    surface: WorkSurface, gesture: Gtk.Gesture, x: float, y: float
):
    """Displays the context menu for an existing tab."""
    _show_popover(surface, x, y, _MENU_MODELS["tab"])


def show_background_context_menu(
    surface: WorkSurface, gesture: Gtk.Gesture, x: float, y: float
):
    """Displays the context menu for empty canvas space."""
    menu = Gio.Menu.new()
    menu.append_item(Gio.MenuItem.new(_("New Sketch"), "win.new_sketch"))
    menu.append_item(Gio.MenuItem.new(_("New Stock"), "win.add-stock"))
    menu.append_section(None, Gio.Menu.new())
    menu.append_item(Gio.MenuItem.new(_("Import File\u2026"), "win.import"))
    menu.append_section(None, Gio.Menu.new())
    menu.append_item(Gio.MenuItem.new(_("Paste"), "win.paste"))
    menu.append_section(None, Gio.Menu.new())
    move_item = Gio.MenuItem.new(_("Move Head Here"), "win.move-head-here")
    move_item.set_attribute_value(
        "accel", GLib.Variant.new_string(f"{PRIMARY_ACCEL}m")
    )
    menu.append_item(move_item)
    _show_popover(surface, x, y, menu)


register_registry(
    RegistryEntry(
        None,
        "context_menu_extension_registry",
        context_menu_extension_registry,
        worker_ok=False,
        needs_window=False,
    )
)
