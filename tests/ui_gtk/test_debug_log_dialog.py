"""
Tests for the debug log dialog's link to the session log folder.
"""

from unittest.mock import MagicMock, patch

import pytest
from gi.repository import Gio, GLib, Gtk

from rayforge.config import LOG_DIR
from rayforge.ui_gtk.debug_log_dialog import DebugLogDialog

LAUNCH = "rayforge.ui_gtk.shared.gtk.Gio.AppInfo.launch_default_for_uri"


@pytest.fixture
def dialog():
    parent = Gtk.Window()
    return DebugLogDialog(parent=parent, on_error=MagicMock())


@pytest.mark.ui
def test_label_links_to_log_dir(dialog):
    markup = dialog._log_folder_label.get_label()
    assert LOG_DIR.resolve().as_uri() in markup


@pytest.mark.ui
def test_log_folder_link_opens_folder(dialog):
    uri = LOG_DIR.resolve().as_uri()

    with patch(LAUNCH) as launch:
        handled = dialog._on_open_log_folder(dialog._log_folder_label, uri)

    assert handled is True
    launch.assert_called_once()
    assert launch.call_args[0][0].startswith("file://")


@pytest.mark.ui
def test_log_folder_link_reports_failure():
    on_error = MagicMock()
    parent = Gtk.Window()
    dialog = DebugLogDialog(parent=parent, on_error=on_error)
    error = GLib.Error.new_literal(
        Gio.io_error_quark(), "no app", Gio.IOErrorEnum.NOT_SUPPORTED
    )

    with patch(LAUNCH, side_effect=error):
        dialog._log_folder_label.emit("activate-link", "file:///tmp")

    on_error.assert_called_once()
    assert "no app" in on_error.call_args[0][0]


@pytest.mark.ui
def test_label_names_the_current_session(dialog):
    text = dialog._log_folder_label.get_text()
    assert "session" in text.lower()
