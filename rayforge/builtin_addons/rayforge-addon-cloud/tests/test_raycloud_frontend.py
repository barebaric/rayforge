"""Tests for the Rayforge Cloud addon frontend."""

from __future__ import annotations

from raycloud import frontend
from raycloud.services.assistant.panel import AssistantPanel
from raycloud.settings_page import RayforgeCloudSettingsPage


class _FakeSettingsRegistry:
    def __init__(self):
        self.pages = []

    def register(self, page_class, addon_name=""):
        self.pages.append((page_class, addon_name))


class _FakeActionRegistry:
    window = None

    def __init__(self):
        self.registrations = []

    def register(self, **kwargs):
        self.registrations.append(kwargs)


class _FakePanelRegistry:
    def __init__(self):
        self.items = []

    def register(self, item, addon_name=""):
        self.items.append((item, addon_name))


def test_the_settings_page_is_registered():
    registry = _FakeSettingsRegistry()

    frontend.register_settings_pages(registry)

    assert registry.pages == [(RayforgeCloudSettingsPage, "raycloud")]


def test_the_service_actions_are_registered():
    registry = _FakeActionRegistry()

    frontend.register_actions(registry)

    actions = {
        registration["action_name"] for registration in registry.registrations
    }
    assert actions == {
        "raycloud-generate-depth",
        "raycloud-ask",
        "raycloud-report-issue",
    }
    assert all(
        registration["addon_name"] == "raycloud"
        for registration in registry.registrations
    )


def test_the_assistant_panel_is_registered():
    registry = _FakePanelRegistry()

    frontend.register_bottom_panel_items(registry)

    assert len(registry.items) == 1
    item, addon_name = registry.items[0]
    assert item.name == "assistant"
    assert item.factory is AssistantPanel
    assert addon_name == "raycloud"
