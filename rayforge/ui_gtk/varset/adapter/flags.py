from typing import Any

from gi.repository import Adw, GObject, Gtk

from ....core.varset import FlagsVar, Var
from .base import RowAdapter, escape_title, register_adapter


@register_adapter(FlagsVar)
class FlagsAdapter(RowAdapter):
    """Render a :class:`FlagsVar` as a column of linked toggle buttons."""

    def __init__(
        self,
        row: Adw.ActionRow,
        var: FlagsVar,
        buttons: list[Gtk.ToggleButton],
    ) -> None:
        super().__init__()
        self._row = row
        self._var = var
        self._buttons = buttons
        self._updating = False
        for button, (_label, mask) in zip(buttons, var.choices):
            button.connect("toggled", self._on_toggled, int(mask))

    @classmethod
    def create(
        cls, var: Var, target_property: str
    ) -> tuple[Adw.PreferencesRow, "FlagsAdapter"]:
        assert isinstance(var, FlagsVar)
        row = Adw.ActionRow(title=escape_title(var.label))
        if var.description:
            row.set_subtitle(var.description)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        box.add_css_class("linked")
        box.add_css_class("vertical")
        box.set_valign(Gtk.Align.CENTER)
        box.set_halign(Gtk.Align.END)
        box.set_margin_top(6)
        box.set_margin_bottom(6)
        box.set_margin_start(6)
        box.set_margin_end(6)
        buttons = []
        for label, _mask in var.choices:
            button = Gtk.ToggleButton()
            content = Gtk.Box(
                orientation=Gtk.Orientation.HORIZONTAL, spacing=6
            )
            text = Gtk.Label(label=label, xalign=0.0)
            text.set_hexpand(True)
            text.set_halign(Gtk.Align.FILL)
            check = Gtk.Image(icon_name="object-select-symbolic")
            content.append(text)
            content.append(check)
            button.set_child(content)
            button.set_valign(Gtk.Align.CENTER)
            button.update_property([Gtk.AccessibleProperty.LABEL], [label])
            button.bind_property(
                "active",
                check,
                "opacity",
                GObject.BindingFlags.SYNC_CREATE,
                lambda _binding, active: 1.0 if active else 0.0,
            )
            box.append(button)
            buttons.append(button)
        row.add_suffix(box)

        adapter = cls(row, var, buttons)
        adapter.set_value(getattr(var, target_property))
        return row, adapter

    def _on_toggled(self, _button: Gtk.ToggleButton, _mask: int) -> None:
        if not self._updating:
            self.changed.send(self)

    def get_value(self) -> int:
        value = 0
        for button, (_label, mask) in zip(self._buttons, self._var.choices):
            if button.get_active():
                value |= int(mask)
        return value

    def set_value(self, value: Any) -> None:
        current = int(value or 0)
        self._updating = True
        try:
            for button, (_label, mask) in zip(
                self._buttons, self._var.choices
            ):
                button.set_active(bool(current & int(mask)))
        finally:
            self._updating = False

    def needs_rebuild(self, old_var: Var, new_var: Var) -> bool:
        if super().needs_rebuild(old_var, new_var):
            return True
        if isinstance(old_var, FlagsVar) and isinstance(new_var, FlagsVar):
            return old_var.choices != new_var.choices
        return False

    def update_from_var(self, var: Var):
        if not isinstance(var, FlagsVar):
            return
        if var.label:
            self._row.set_title(escape_title(var.label))
        if var.description:
            self._row.set_subtitle(var.description)
