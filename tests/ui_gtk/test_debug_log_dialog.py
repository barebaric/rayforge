"""
Tests for the debug log dialog's link to the session log folder.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from gi.repository import Gio, GLib, Gtk

from rayforge.ui_gtk.debug_log_dialog import (
    DebugLogDialog,
    _display_path,
)


@pytest.fixture
def dialog():
    parent = Gtk.Window()
    return DebugLogDialog(parent=parent, on_error=MagicMock())


@pytest.mark.ui
def test_log_folder_row_opens_folder(dialog):
    with patch(
        "rayforge.ui_gtk.debug_log_dialog.Gio.AppInfo.launch_default_for_uri"
    ) as launch:
        dialog._log_folder_row.emit("activated")

    launch.assert_called_once()
    uri = launch.call_args[0][0]
    assert uri.startswith("file://")


@pytest.mark.ui
def test_log_folder_row_reports_failure():
    on_error = MagicMock()
    parent = Gtk.Window()
    dialog = DebugLogDialog(parent=parent, on_error=on_error)
    error = GLib.Error.new_literal(
        Gio.io_error_quark(), "no app", Gio.IOErrorEnum.NOT_SUPPORTED
    )

    with patch(
        "rayforge.ui_gtk.debug_log_dialog.Gio.AppInfo.launch_default_for_uri",
        side_effect=error,
    ):
        dialog._log_folder_row.emit("activated")

    on_error.assert_called_once()
    assert "no app" in on_error.call_args[0][0]


def test_display_path_abbreviates_home():
    assert _display_path(Path("~/logs").expanduser()) == "~/logs"


def test_display_path_keeps_foreign_paths():
    assert _display_path(Path("/var/log")) == "/var/log"
