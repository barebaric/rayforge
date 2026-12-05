"""
Tests for the about dialog's link to the session log folder.
"""

from unittest.mock import MagicMock, patch

import pytest
from gi.repository import Gio, GLib

from rayforge.config import LOG_DIR
from rayforge.ui_gtk.about import AboutDialog

LAUNCH = "rayforge.ui_gtk.shared.gtk.Gio.AppInfo.launch_default_for_uri"


def _action_rows(widget) -> list:
    """Collect every row widget in the widget tree of *widget*."""
    rows = []
    pending = [widget]
    while pending:
        current = pending.pop()
        if hasattr(current, "get_subtitle"):
            rows.append(current)
        child = current.get_first_child()
        while child is not None:
            pending.append(child)
            child = child.get_next_sibling()
    return rows


@pytest.mark.ui
def test_about_has_log_folder_row():
    dialog = AboutDialog()
    titles = [row.get_title() for row in _action_rows(dialog)]
    assert "Session Log Folder" in titles


@pytest.mark.ui
def test_about_log_folder_row_opens_folder():
    dialog = AboutDialog()

    with patch(LAUNCH) as launch:
        dialog._on_open_log_folder()

    launch.assert_called_once()
    assert launch.call_args[0][0] == LOG_DIR.resolve().as_uri()


@pytest.mark.ui
def test_about_log_folder_row_reports_failure():
    dialog = AboutDialog()
    error = GLib.Error.new_literal(
        Gio.io_error_quark(), "no app", Gio.IOErrorEnum.NOT_SUPPORTED
    )
    dialog.toast_overlay = MagicMock()

    with patch(LAUNCH, side_effect=error):
        dialog._on_open_log_folder()

    dialog.toast_overlay.add_toast.assert_called_once()
    toast = dialog.toast_overlay.add_toast.call_args[0][0]
    assert "no app" in toast.get_title()
