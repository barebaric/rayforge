"""Tests for the addon's persisted server settings."""

from __future__ import annotations

from mcp_server.settings import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    Settings,
    load_settings,
    save_settings,
)

from rayforge import config
from rayforge.core.addon_settings import AddonSettings


def _isolate(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(config, "ADDON_DATA_DIR", tmp_path / "addon_data")
    monkeypatch.delenv("RAYFORGE_MCP_HOST", raising=False)
    monkeypatch.delenv("RAYFORGE_MCP_PORT", raising=False)


def test_the_defaults_listen_locally_only():
    settings = Settings()

    assert settings.bind_address == "127.0.0.1"
    assert settings.port == 9877


def test_settings_round_trip_through_the_store(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    save_settings(Settings(bind_address="0.0.0.0", port=1234))

    restored = load_settings()
    assert restored.bind_address == "0.0.0.0"
    assert restored.port == 1234


def test_no_saved_settings_uses_the_defaults(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    assert load_settings() == Settings()


def test_invalid_saved_values_fall_back(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    AddonSettings("mcp").update({"bind_address": "", "port": 70000})

    settings = load_settings()

    assert settings.bind_address == DEFAULT_HOST
    assert settings.port == DEFAULT_PORT


def test_the_environment_overrides_the_saved_values(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    save_settings(Settings(bind_address="192.168.0.10", port=1234))
    monkeypatch.setenv("RAYFORGE_MCP_HOST", "127.0.0.1")
    monkeypatch.setenv("RAYFORGE_MCP_PORT", "9999")

    settings = load_settings()

    assert settings.bind_address == "127.0.0.1"
    assert settings.port == 9999


def test_an_invalid_port_in_the_environment_is_ignored(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    save_settings(Settings(port=1234))
    monkeypatch.setenv("RAYFORGE_MCP_PORT", "not-a-port")

    assert load_settings().port == 1234


def test_a_wildcard_bind_shows_a_localhost_endpoint():
    assert Settings(bind_address="0.0.0.0", port=9999).url == (
        "http://127.0.0.1:9999/mcp"
    )


def test_an_ipv6_bind_address_is_bracketed_in_the_endpoint():
    assert Settings(bind_address="::1", port=9999).url == (
        "http://[::1]:9999/mcp"
    )
