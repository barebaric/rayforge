# flake8: noqa: E402
"""UI tests for the FlagsAdapter."""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

import pytest
from gi.repository import Adw, Gtk

from rayforge.core.varset import FlagsVar
from rayforge.ui_gtk.varset.adapter import create_row_for_var

pytestmark = pytest.mark.ui

OUTER = 1
INNER = 2
OPEN = 4
ALL = OUTER | INNER | OPEN


def _toggle_buttons(widget):
    result = []
    child = widget.get_first_child()
    while child is not None:
        if isinstance(child, Gtk.ToggleButton):
            result.append(child)
        result.extend(_toggle_buttons(child))
        child = child.get_next_sibling()
    return result


def _button_label(button):
    label = button.get_child().get_first_child()
    assert isinstance(label, Gtk.Label)
    return label.get_label()


def _button_check(button):
    check = button.get_child().get_last_child()
    assert isinstance(check, Gtk.Image)
    return check


def test_flags_var_renders_linked_toggle_buttons(ui_context_initializer):
    var = FlagsVar(
        key="operates_on",
        label="Operates on",
        choices=[("Outer", OUTER), ("Inner", INNER), ("Open", OPEN)],
        default=ALL,
    )
    row, adapter = create_row_for_var(var, "value")

    assert isinstance(row, Adw.ActionRow)
    assert adapter is not None
    buttons = _toggle_buttons(row)
    assert [_button_label(button) for button in buttons] == [
        "Outer",
        "Inner",
        "Open",
    ]
    assert all(button.get_active() for button in buttons)
    assert all(
        _button_check(button).get_opacity() == 1.0 for button in buttons
    )
    assert adapter.get_value() == ALL

    box = buttons[0].get_parent()
    assert isinstance(box, Gtk.Box)
    assert box.get_orientation() == Gtk.Orientation.VERTICAL


def test_flags_adapter_round_trips_combinations(ui_context_initializer):
    var = FlagsVar(
        key="operates_on",
        label="Operates on",
        choices=[("Outer", OUTER), ("Inner", INNER), ("Open", OPEN)],
        default=ALL,
    )
    _row, adapter = create_row_for_var(var, "value")
    assert adapter is not None

    adapter.set_value(OUTER | INNER)
    assert adapter.get_value() == OUTER | INNER


def test_flags_adapter_emits_changed_on_toggle(ui_context_initializer):
    var = FlagsVar(
        key="operates_on",
        label="Operates on",
        choices=[("Outer", OUTER), ("Inner", INNER), ("Open", OPEN)],
        default=ALL,
    )
    row, adapter = create_row_for_var(var, "value")
    assert adapter is not None
    changed = []

    def on_changed(_sender):
        changed.append(True)

    adapter.changed.connect(on_changed)

    buttons = _toggle_buttons(row)
    buttons[2].set_active(False)

    assert changed
    assert adapter.get_value() == OUTER | INNER
    assert _button_check(buttons[2]).get_opacity() == 0.0
