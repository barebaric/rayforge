"""Tests for the addon's lifecycle wiring."""

from __future__ import annotations

from pathlib import Path

from mcp_server import frontend, service
from mcp_server.frontend import (
    ADDON_NAME,
    register_activations,
    register_settings_pages,
    register_unloads,
)
from mcp_server.settings import Settings, save_settings
from mcp_server.settings_page import McpSettingsPage

from rayforge import config
from rayforge.core.addon_mgr.activation import (
    ActivationReason,
    ActivationRegistry,
)
from rayforge.core.addon_mgr.addon import Addon
from rayforge.core.addon_mgr.unload import UnloadRegistry
from rayforge.shared.util.versioning import UnknownVersion
from rayforge.ui_gtk.settings.registry import SettingsPageRegistry


def _isolate_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ADDON_DATA_DIR", tmp_path / "addon_data")
    monkeypatch.delenv("RAYFORGE_MCP_HOST", raising=False)
    monkeypatch.delenv("RAYFORGE_MCP_PORT", raising=False)


def test_the_manifest_is_valid_and_points_at_the_entry_point():
    addon_dir = Path(__file__).resolve().parents[1]

    addon = Addon.load_from_directory(addon_dir, version=UnknownVersion)

    assert addon.validate() is True
    assert addon.metadata.name == ADDON_NAME
    assert addon.metadata.api_version == 27
    assert addon.metadata.default_state == "disabled"
    assert addon.metadata.provides.frontend == "mcp_server.frontend"


def test_activation_starts_and_stops_the_server(
    unused_tcp_port, monkeypatch, tmp_path
):
    _isolate_settings(monkeypatch, tmp_path)
    monkeypatch.setenv("RAYFORGE_MCP_PORT", str(unused_tcp_port))
    frontend.main_window_ready(object())
    try:
        activations = ActivationRegistry()
        register_activations(activations)
        activations.run(ADDON_NAME, ActivationReason.STARTUP)

        server = service.current_server()
        assert server is not None
        assert server.port == unused_tcp_port
    finally:
        service.deactivate()
        service.set_window(None)
    assert service.current_server() is None


def test_a_restart_uses_the_saved_settings(
    unused_tcp_port, monkeypatch, tmp_path
):
    _isolate_settings(monkeypatch, tmp_path)
    save_settings(Settings(port=unused_tcp_port))
    service.set_window(object())
    try:
        assert service.restart() is None
        server = service.current_server()
        assert server is not None
        assert server.port == unused_tcp_port
    finally:
        service.deactivate()
        service.set_window(None)


def test_the_addon_registers_activation_and_unload_callbacks():
    activations = ActivationRegistry()
    unloads = UnloadRegistry()

    register_activations(activations)
    register_unloads(unloads)

    assert activations.has(ADDON_NAME)
    assert unloads.has(ADDON_NAME)


def test_the_addon_registers_its_settings_page():
    registry = SettingsPageRegistry()

    register_settings_pages(registry)

    assert registry.get_pages() == [McpSettingsPage]
