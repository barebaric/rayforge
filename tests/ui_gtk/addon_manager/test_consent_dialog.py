"""Tests for the addon privacy-consent dialog."""

from unittest.mock import MagicMock

import pytest
from gi.repository import Gtk

from rayforge.ui_gtk.addon_manager.consent_dialog import (
    AddonConsentDialog,
)

pytestmark = pytest.mark.ui


def test_dialog_shows_the_notice_and_link():
    dialog = AddonConsentDialog(
        addon_name="Test Addon",
        text="This addon sends data.",
        url="https://example.com/privacy",
    )
    assert dialog.get_heading() == "Enable Test Addon?"
    assert dialog.get_body() == "This addon sends data."
    link = dialog.get_extra_child()
    assert isinstance(link, Gtk.Label)
    assert link.get_halign() == Gtk.Align.CENTER


def test_dialog_defaults_to_cancel():
    dialog = AddonConsentDialog(addon_name="Test Addon", text="Notice")
    assert dialog.get_default_response() == "cancel"
    assert dialog.get_close_response() == "cancel"


def test_agree_runs_the_enable_callback():
    on_enable = MagicMock()
    dialog = AddonConsentDialog(
        addon_name="Test Addon",
        text="Notice",
        on_enable=on_enable,
    )
    dialog._on_response(dialog, "agree")
    on_enable.assert_called_once()
