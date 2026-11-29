"""Linked icon-and-label tabs for dialogs backed by a Gtk.Stack."""

from gi.repository import Gtk

from ..icons import get_icon


class DialogTabSwitcher(Gtk.Box):
    """A linked set of toggle buttons that selects a stack page."""

    def __init__(self, stack: Gtk.Stack):
        super().__init__(orientation=Gtk.Orientation.HORIZONTAL)
        self.add_css_class("linked")
        self._stack = stack
        self._buttons: dict[str, Gtk.ToggleButton] = {}

    def add_tab(
        self,
        name: str,
        title: str,
        icon_name: str,
        *,
        visible: bool = True,
    ) -> Gtk.ToggleButton:
        """Adds a tab button for a page already present in the stack."""
        group = next(iter(self._buttons.values()), None)
        button = (
            Gtk.ToggleButton(group=group)
            if group is not None
            else Gtk.ToggleButton()
        )
        content = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        content.append(get_icon(icon_name))
        content.append(Gtk.Label(label=title))
        button.set_child(content)
        button.set_visible(visible)
        button.connect("toggled", self._on_toggled, name)
        self.append(button)
        self._buttons[name] = button
        return button

    def button(self, name: str) -> Gtk.ToggleButton | None:
        """The toggle button for a page name."""
        return self._buttons.get(name)

    def set_active(self, name: str):
        """Shows the named page."""
        button = self._buttons.get(name)
        if button is not None:
            button.set_active(True)

    def _on_toggled(self, button: Gtk.ToggleButton, name: str):
        if button.get_active():
            self._stack.set_visible_child_name(name)
