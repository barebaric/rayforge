"""Tests for the addon settings serialization and persistence."""

from __future__ import annotations

import os

from raycloud.settings import Settings, load_settings, save_settings

from rayforge import config


def _isolate(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(config, "ADDON_DATA_DIR", tmp_path / "addon_data")
    monkeypatch.delenv("RAYFORGE_CLOUD_URL", raising=False)


def test_service_settings_round_trip_through_dict():
    settings = Settings(service_settings={"depthmap": {"process_res": 512}})

    restored = Settings.from_dict(settings.to_dict())

    assert restored.service_settings == {"depthmap": {"process_res": 512}}


def test_malformed_service_settings_becomes_empty():
    settings = Settings.from_dict({"service_settings": "invalid"})

    assert settings.service_settings == {}


def test_assistant_consent_date_round_trips():
    settings = Settings(assistant_consent_date="2026-12-11T20:00:00")

    restored = Settings.from_dict(settings.to_dict())

    assert restored.assistant_consent_date == "2026-12-11T20:00:00"


def test_settings_round_trip_through_the_addon_config(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    settings = Settings(
        server_url="https://example.test",
        api_key="key",
        license_key="licence",
        service_settings={"depthmap": {"process_res": 512}},
    )

    save_settings(settings)
    restored = load_settings()

    assert restored == settings
    path = config.get_addon_data_dir("raycloud") / "addon_config.yaml"
    assert path.exists()
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600


def test_the_environment_overrides_the_saved_server_url(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    save_settings(Settings(server_url="https://example.test"))
    monkeypatch.setenv("RAYFORGE_CLOUD_URL", "http://localhost:8000")

    assert load_settings().server_url == "http://localhost:8000"
