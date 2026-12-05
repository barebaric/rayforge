"""The color picker row shared by the workflow and step settings.

Both dialogs need the same three things: a swatch, a way to clear the
color, and something honest to show while nothing is set. The swatch
falls back to the laser's color, because that is what the toolpath will
actually be drawn in when neither the step nor its workflow names one.

The clear button matches the recipe applicability page, so a user who has
cleared a step-type selection there finds the same affordance here.
"""

from __future__ import annotations

from collections.abc import Callable
from gettext import gettext as _

from gi.repository import Adw, Gdk, Gtk

from ...context import get_context
from ...core.color import COLOR_PALETTE
from ...ui_gtk.icons import get_icon


def laser_fallback_color() -> str:
    """The color a toolpath uses when nothing names one.

    A head's cut color is what the renderer falls back to, so showing it
    in an empty swatch tells a user what clearing the color will give
    them rather than leaving a meaningless swatch.
    """
    context = get_context()
    if context is None:
        return COLOR_PALETTE[0]
    machine = context.machine
    if machine is None:
        return COLOR_PALETTE[0]
    for head in machine.heads:
        color = getattr(head, "cut_color", None)
        if color:
            return color
    return COLOR_PALETTE[0]


class ColorRow(Adw.ActionRow):
    """A color swatch with a clear button.

    ``on_changed`` receives the new hex color, or None when cleared.
    ``current`` is the value the row shows, and ``fallback`` the color a
    toolpath uses while ``current`` is None.
    """

    def __init__(
        self,
        title: str,
        subtitle: str,
        current: str | None,
        on_changed: Callable[[str | None], object],
        fallback: Callable[[], str] = laser_fallback_color,
    ):
        super().__init__(title=title, subtitle=subtitle)
        self._on_changed = on_changed
        self._fallback = fallback
        self._current = current
        # Setting up the swatch emits ::rgba; that is the row describing
        # itself, not the user choosing a color, so it must not report.
        self._syncing = False
        self._shown = ""

        dialog = Gtk.ColorDialog()
        dialog.set_with_alpha(False)
        self._button = Gtk.ColorDialogButton(dialog=dialog)
        self._button.set_size_request(45, 45)
        self._button.set_valign(Gtk.Align.CENTER)
        self._button.set_tooltip_text(_("Choose a color"))
        self._button.connect("notify::rgba", self._on_rgba_changed)
        self.add_suffix(self._button)

        self._clear_button = Gtk.Button(child=get_icon("clear-symbolic"))
        self._clear_button.set_valign(Gtk.Align.CENTER)
        self._clear_button.set_tooltip_text(_("Clear Color"))
        self._clear_button.connect("clicked", self._on_clear)
        self.add_suffix(self._clear_button)

        self._sync()

    def _sync(self):
        """Points the swatch at the current color, or the fallback."""
        rgba = Gdk.RGBA()
        rgba.parse(self._current or self._fallback())
        self._shown = self._current or self._fallback()
        self._syncing = True
        try:
            self._button.set_rgba(rgba)
        finally:
            self._syncing = False
        # Clearing an already unset color would do nothing, so the
        # button only offers itself when there is something to clear.
        self._clear_button.set_sensitive(self._current is not None)

    def _on_rgba_changed(self, button, _pspec):
        if self._syncing:
            return
        rgba = button.get_rgba()
        color = (
            f"#{round(rgba.red * 255):02x}"
            f"{round(rgba.green * 255):02x}"
            f"{round(rgba.blue * 255):02x}"
        )
        if color == self._current:
            return
        self._current = color
        self._clear_button.set_sensitive(True)
        self._on_changed(color)

    def _on_clear(self, _button):
        if self._current is None:
            return
        self._current = None
        self._sync()
        self._on_changed(None)

    @property
    def color(self) -> str | None:
        """The color this row holds, or None when it holds none."""
        return self._current

    def set_color(self, color: str | None):
        """Shows *color* without reporting it back to the caller."""
        if self._current == color:
            return
        self._current = color
        self._sync()

    def choose_color(self, color: str):
        """Acts as if the user picked *color*.

        The same path a click takes, so a caller can exercise the row
        without reaching into its widgets.
        """
        rgba = Gdk.RGBA()
        rgba.parse(color)
        self._button.set_rgba(rgba)

    def clear(self):
        """Acts as if the user pressed the clear button."""
        self._clear_button.emit("clicked")

    def clear_button_is_sensitive(self) -> bool:
        """Whether clearing would do anything, as the button shows it."""
        return self._clear_button.get_sensitive()

    @property
    def shown_color(self) -> str:
        """The color the swatch displays, fallback included."""
        return self._shown
