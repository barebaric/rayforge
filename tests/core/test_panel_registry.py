"""Tests for the bottom-panel item registry."""

from __future__ import annotations

from rayforge.core.panel_registry import (
    BottomPanelItem,
    BottomPanelRegistry,
)


def _item(name: str = "assistant") -> BottomPanelItem:
    return BottomPanelItem(
        name=name,
        label="Assistant",
        icon_name="chat-symbolic",
        factory=object,
    )


def test_items_keep_their_registration_order():
    registry = BottomPanelRegistry()
    registry.register(_item("first"), addon_name="a")
    registry.register(_item("second"), addon_name="b")

    assert [item.name for item in registry.get_items()] == [
        "first",
        "second",
    ]
    assert registry.get_registered_items() == [
        (_item("first"), "a"),
        (_item("second"), "b"),
    ]


def test_a_duplicate_name_is_ignored():
    registry = BottomPanelRegistry()
    registry.register(_item("assistant"), addon_name="a")
    registry.register(_item("assistant"), addon_name="b")

    assert registry.get_registered_items() == [(_item("assistant"), "a")]


def test_unregister_removes_only_the_addons_items():
    registry = BottomPanelRegistry()
    registry.register(_item("one"), addon_name="a")
    registry.register(_item("two"), addon_name="b")

    assert registry.unregister_all_from_addon("a") == 1
    assert [item.name for item in registry.get_items()] == ["two"]
    assert registry.unregister_all_from_addon("missing") == 0


def test_item_can_name_the_area_that_should_host_it():
    item = BottomPanelItem(
        name="assistant",
        label="Assistant",
        icon_name="chat-symbolic",
        factory=object,
        buddy="controls",
    )

    assert item.buddy == "controls"
