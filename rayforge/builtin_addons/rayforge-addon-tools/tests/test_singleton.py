"""
Tests for the get_tool_manager singleton accessor.
"""

import tool_library
from tool_library import get_tool_manager

from rayforge import config


def _isolate(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(tool_library, "_manager", None)
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config, "ADDON_DATA_DIR", tmp_path / "addon_data")


def test_singleton_is_cached(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    first = get_tool_manager()
    second = get_tool_manager()
    assert first is second


def test_singleton_reset_reconstructs(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    first = get_tool_manager()
    monkeypatch.setattr(tool_library, "_manager", None)
    second = get_tool_manager()
    assert first is not second


def test_tools_land_in_the_addon_folder(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    manager = get_tool_manager()

    assert manager.base_dir == (
        tmp_path / "addon_data" / "tool_library" / "tools"
    )
