"""UI tests for the setup settings dialog."""

import pytest

from rayforge.core.setup import Setup
from rayforge.ui_gtk.doceditor.setup_settings_dialog import (
    SetupSettingsDialog,
)


def _make_dialog():
    setup = Setup("Setup")
    dialog = SetupSettingsDialog(setup=setup, transient_for=None, editor=None)
    return dialog, setup


@pytest.mark.ui
def test_shows_setup_settings(ui_context_initializer):
    dialog, setup = _make_dialog()

    assert dialog.name_row.get_text() == setup.name
    assert dialog.rotary_enabled_row.get_active() == setup.rotary_enabled
    assert dialog.delete_button.get_label() == "Delete"
    dialog.destroy()


@pytest.mark.ui
def test_edits_name_and_rotary(ui_context_initializer):
    dialog, setup = _make_dialog()

    dialog.name_row.set_text("Renamed")
    assert setup.name == "Renamed"

    dialog.rotary_enabled_row.set_active(True)
    assert setup.rotary_enabled is True
    dialog.destroy()
