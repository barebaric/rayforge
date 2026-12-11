"""Tests for the Rayforge Cloud addon frontend."""

from __future__ import annotations

from raycloud import frontend
from raycloud.settings_page import RayforgeCloudSettingsPage


class _FakeSettingsRegistry:
    def __init__(self):
        self.pages = []

    def register(self, page_class, addon_name=""):
        self.pages.append((page_class, addon_name))


class _FakeActionRegistry:
    window = None

    def __init__(self):
        self.registration = None

    def register(self, **kwargs):
        self.registration = kwargs


def test_the_settings_page_is_registered():
    registry = _FakeSettingsRegistry()

    frontend.register_settings_pages(registry)

    assert registry.pages == [(RayforgeCloudSettingsPage, "raycloud")]


def test_the_depth_action_is_registered():
    registry = _FakeActionRegistry()

    frontend.register_actions(registry)

    assert registry.registration is not None
    assert registry.registration["action_name"] == "raycloud-generate-depth"
    assert registry.registration["addon_name"] == "raycloud"
