"""Links that point an addon's dialog at Rayforge's own surfaces.

Two widgets, both reused rather than reimplemented per addon:

``AddonSettingsLink`` opens the addon's settings page. Used where an
addon needs to point at its configuration without shouting: a footer
link in its dialog, or the hint under a revoked key.

``AddonPurchaseButton`` offers the next paid tier. Rayforge decides
whether there is anything to offer, from the manifest, so an addon with
no ``purchase_url`` never shows a purchase affordance at all.

Neither widget imports the main window. They walk up to whatever window
they are embedded in and ask that window, which keeps them usable from a
dialog, a page, or a test harness that supplies its own parent.
"""

from __future__ import annotations

import logging
import webbrowser
from gettext import gettext as _

from gi.repository import GLib, Gtk, Pango

from ...context import get_context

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


def upgrade_tier_for(addon_name: str):
    """The tier Rayforge would offer for an addon, or None.

    Separated from the widget so an addon can ask the same question for
    its own layout without duplicating the rules.
    """
    manager = get_context().addon_mgr
    return manager.get_upgrade_tier(addon_name)


class AddonPurchaseButton(Gtk.Button):
    """A "Buy" button for an addon's next paid tier.

    Rayforge owns this: it decides from the manifest whether an upgrade
    exists and where to send the user. An addon that leaves
    ``purchase_url`` empty gets no button, which is the whole reason the
    URL lives in the manifest rather than in the addon's code.

    Args:
        addon_name: The canonical addon name.
        label: Button text. Defaults to offering the next tier by name.
    """

    def __init__(self, addon_name: str, label: str | None = None):
        super().__init__(
            valign=Gtk.Align.CENTER,
            halign=Gtk.Align.START,
        )
        self.addon_name = addon_name
        #: Where this button currently leads, empty when hidden.
        self.purchase_url = ""
        self.add_css_class("suggested-action")
        self.connect("clicked", self._on_clicked)
        self._apply_state(label)

    def _apply_state(self, label: str | None) -> None:
        tier = upgrade_tier_for(self.addon_name)
        if tier is None:
            self.set_visible(False)
            self.purchase_url = ""
            return
        self.set_visible(True)
        self.purchase_url = tier.purchase_url
        self.set_label(
            label or _("Buy %(tier)s") % {"tier": tier.display_name}
        )

    def _on_clicked(self, _button) -> None:
        if not self.purchase_url:
            return
        webbrowser.open(self.purchase_url)


def open_purchase_page(addon_name: str) -> bool:
    """Sends the user to the addon's upgrade page.

    Returns False when there is nothing to buy, so a caller can decide
    whether to show a message instead of doing nothing at all.
    """
    tier = upgrade_tier_for(addon_name)
    if tier is None:
        return False
    webbrowser.open(tier.purchase_url)
    return True
