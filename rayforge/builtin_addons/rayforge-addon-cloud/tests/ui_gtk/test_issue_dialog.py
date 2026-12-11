# flake8: noqa: E402
"""UI defaults of the issue reporting dialog."""

from __future__ import annotations

import os
import sys

import pytest

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    pytest.skip(
        "DISPLAY not set on Linux, skipping UI tests. Run with xvfb-run.",
        allow_module_level=True,
    )

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk
from raycloud.services.issues.dialog import IssueDialog

pytestmark = pytest.mark.ui


def test_project_is_not_included_by_default():
    window = Gtk.Window()
    dialog = IssueDialog(window)
    assert dialog._include_project.get_active() is False
    dialog.destroy()
    window.destroy()
