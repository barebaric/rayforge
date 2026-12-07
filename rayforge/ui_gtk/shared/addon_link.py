"""A clickable link that opens an addon's settings page.

Used where an addon needs to point at its own configuration without
shouting: a footer link in its dialog, or the hint under a revoked key.
It reuses the ``<a href>`` + ``activate-link`` pattern the addon detail
view already uses for repository links, so it looks like every other
link in the application.

The widget does not import the main window. It walks up to whatever
window it is embedded in and asks that window, which keeps it usable
from a dialog, a page, or a test harness that supplies its own parent.
"""

from __future__ import annotations

import logging
from gettext import gettext as _

from gi.repository import GLib, Gtk, Pango

logger = logging.getLogger(__name__)

_LINK_PREFIX = "addon-settings:"


class AddonSettingsLink(Gtk.Label):
    """A text link to an addon's settings page.

    Args:
        addon_name: The canonical addon name, as used when registering
            the settings page.
        text: Link text. Defaults to a generic "Open settings".
        parent_window: The window that should open Settings. When
            omitted, the widget's root window is used.
    """

    def __init__(
        self,
        addon_name: str,
        text: str | None = None,
        parent_window: Gtk.Window | None = None,
    ):
        super().__init__(
            use_markup=True,
            wrap=True,
            wrap_mode=Pango.WrapMode.WORD_CHAR,
            halign=Gtk.Align.START,
            xalign=0,
        )
        self.addon_name = addon_name
        self._parent_window = parent_window

        label_text = text or _("Settings")
        href = GLib.markup_escape_text(_LINK_PREFIX + addon_name)
        escaped = GLib.markup_escape_text(label_text)
        self.set_markup(f'<a href="{href}">{escaped}</a>')
        self.set_tooltip_text(_("Open this addon's settings to configure it"))
        self.connect("activate-link", self._on_activate_link)

    def _on_activate_link(self, _label, uri: str) -> bool:
        if not uri.startswith(_LINK_PREFIX):
            return False
        window = self._parent_window or self._root_window()
        presenter = getattr(window, "present_addon_settings", None)
        if presenter is None:
            logger.warning(
                "No window can open settings for addon %r", self.addon_name
            )
            return True
        presenter(self.addon_name)
        return True

    def _root_window(self) -> Gtk.Window | None:
        """The window this widget is inside, if any."""
        root = self.get_root()
        if isinstance(root, Gtk.Window):
            return root
        transient = getattr(root, "get_transient_for", None)
        if callable(transient):
            window = transient()
            if isinstance(window, Gtk.Window):
                return window
        return None
