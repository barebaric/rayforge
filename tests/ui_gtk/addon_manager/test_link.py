# flake8: noqa: E402
"""Tests for the addon settings link.

The link is how an addon points at its own configuration without a
toast or a modal: a plain text link in a dialog footer. These cover the
markup, the dispatch, and the case where no window can handle it.
"""

import os
import sys

import pytest

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    pytest.skip(
        "DISPLAY not set, skipping UI tests. Run with xvfb-run.",
        allow_module_level=True,
    )

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw

from rayforge.core.addon_mgr.addon import AddonTier
from rayforge.ui_gtk.addon_manager import link as addon_link
from rayforge.ui_gtk.addon_manager.link import (
    _LINK_PREFIX,
    AddonPurchaseButton,
    AddonSettingsLink,
    open_purchase_page,
)

ADDON = "aicloud"


class FakeWindow(Adw.Window):
    """A window that records which addon was asked for."""

    def __init__(self):
        super().__init__()
        self.requested: list[str] = []

    def present_addon_settings(self, addon_name: str) -> bool:
        self.requested.append(addon_name)
        return True


def _parent() -> Adw.ApplicationWindow:
    return Adw.ApplicationWindow(application=None)


def test_the_link_renders_the_given_text():
    link = AddonSettingsLink(ADDON, text="Configure")
    label = link.get_label()
    assert "Configure" in label
    assert _LINK_PREFIX + ADDON in label


def test_the_link_defaults_to_a_generic_label():
    link = AddonSettingsLink(ADDON)
    assert link.get_label()


def test_clicking_asks_the_parent_to_open_settings():
    window = FakeWindow()
    link = AddonSettingsLink(ADDON, parent_window=window)

    handled = link._on_activate_link(link, _LINK_PREFIX + ADDON)

    assert handled is True
    assert window.requested == [ADDON]


def test_a_foreign_uri_is_not_swallowed():
    """Other links embedded near it must behave normally."""
    link = AddonSettingsLink(ADDON)
    assert link._on_activate_link(link, "https://example.com") is False


def test_a_window_without_the_presenter_is_reported_not_crashed():
    link = AddonSettingsLink(ADDON, parent_window=_parent())
    assert link._on_activate_link(link, _LINK_PREFIX + ADDON) is True


def test_the_addon_name_is_escaped_in_the_markup():
    """A name with markup characters must not break the label."""
    link = AddonSettingsLink("weird<&>name", text="Go")
    assert "weird<&>name" not in link.get_label()


def test_the_root_window_is_used_when_no_parent_is_given():
    window = FakeWindow()
    link = AddonSettingsLink(ADDON)
    window.set_child(link)
    assert link._root_window() is window


class TestAddonPurchaseButton:
    """Rayforge decides whether a purchase is offered at all."""

    def _button(self, monkeypatch, tier):
        monkeypatch.setattr(addon_link, "upgrade_tier_for", lambda _n: tier)
        return AddonPurchaseButton("my_addon")

    def test_a_purchasable_tier_shows_the_button(self, monkeypatch):
        tier = AddonTier(
            id="pro",
            name="Pro",
            purchase_url="https://example.com/buy",
        )
        button = self._button(monkeypatch, tier)
        assert button.get_visible() is True
        label = button.get_label()
        assert label is not None
        assert "Pro" in label
        assert button.purchase_url == "https://example.com/buy"

    def test_no_upgrade_means_no_button(self, monkeypatch):
        """The case purchase_url being empty exists to produce."""
        button = self._button(monkeypatch, None)
        assert button.get_visible() is False
        assert button.purchase_url == ""

    def test_clicking_opens_the_tier_url(self, monkeypatch):
        opened = []

        tier = AddonTier(id="pro", purchase_url="https://example.com/buy")
        monkeypatch.setattr(addon_link, "upgrade_tier_for", lambda _n: tier)
        monkeypatch.setattr(addon_link.webbrowser, "open", opened.append)

        button = AddonPurchaseButton("my_addon")
        button._on_clicked(button)
        assert opened == ["https://example.com/buy"]

    def test_clicking_without_a_url_does_nothing(self, monkeypatch):
        opened = []

        monkeypatch.setattr(addon_link, "upgrade_tier_for", lambda _n: None)
        monkeypatch.setattr(addon_link.webbrowser, "open", opened.append)

        button = AddonPurchaseButton("my_addon")
        button._on_clicked(button)
        assert opened == []


class TestOpenPurchasePage:
    def test_reports_when_there_is_nothing_to_buy(self, monkeypatch):
        monkeypatch.setattr(addon_link, "upgrade_tier_for", lambda _n: None)
        assert open_purchase_page("my_addon") is False

    def test_opens_the_url_when_there_is(self, monkeypatch):
        opened = []

        tier = AddonTier(id="pro", purchase_url="https://example.com/buy")
        monkeypatch.setattr(addon_link, "upgrade_tier_for", lambda _n: tier)
        monkeypatch.setattr(addon_link.webbrowser, "open", opened.append)

        assert open_purchase_page("my_addon") is True
        assert opened == ["https://example.com/buy"]
