"""Tests for the addon's lifecycle wiring."""

from __future__ import annotations

from pathlib import Path

from mcp_server import frontend
from mcp_server.frontend import (
    ADDON_NAME,
    _configured_port,
    register_activations,
    register_unloads,
)

from rayforge.core.addon_mgr.activation import (
    ActivationReason,
    ActivationRegistry,
)
from rayforge.core.addon_mgr.addon import Addon
from rayforge.core.addon_mgr.unload import UnloadRegistry
from rayforge.shared.util.versioning import UnknownVersion


def test_the_manifest_is_valid_and_points_at_the_entry_point():
    addon_dir = Path(__file__).resolve().parents[1]

    addon = Addon.load_from_directory(addon_dir, version=UnknownVersion)

    assert addon.validate() is True
    assert addon.metadata.name == ADDON_NAME
    assert addon.metadata.api_version == 27
    assert addon.metadata.default_state == "disabled"
    assert addon.metadata.provides.frontend == "mcp_server.frontend"


def test_activation_starts_and_stops_the_server(unused_tcp_port, monkeypatch):
    monkeypatch.setenv("RAYFORGE_MCP_PORT", str(unused_tcp_port))
    window = object()
    frontend.main_window_ready(window)
    try:
        frontend._activate(
            frontend.ActivationContext(ADDON_NAME, ActivationReason.STARTUP)
        )
        assert frontend._server is not None
        assert frontend._server.port == unused_tcp_port
    finally:
        frontend._deactivate()
        frontend._window = None
    assert frontend._server is None


def test_the_addon_registers_activation_and_unload_callbacks():
    activations = ActivationRegistry()
    unloads = UnloadRegistry()

    register_activations(activations)
    register_unloads(unloads)

    assert activations.has(ADDON_NAME)
    assert unloads.has(ADDON_NAME)


def test_an_invalid_port_falls_back_to_the_default(monkeypatch):
    monkeypatch.setenv("RAYFORGE_MCP_PORT", "not-a-port")

    assert _configured_port() == 9877


def test_an_out_of_range_port_falls_back_to_the_default(monkeypatch):
    monkeypatch.setenv("RAYFORGE_MCP_PORT", "70000")

    assert _configured_port() == 9877


def test_a_valid_port_is_used(monkeypatch):
    monkeypatch.setenv("RAYFORGE_MCP_PORT", "9999")

    assert _configured_port() == 9999
