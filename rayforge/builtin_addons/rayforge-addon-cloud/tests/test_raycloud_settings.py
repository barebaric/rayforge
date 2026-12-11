"""Tests for the addon settings serialization."""

from __future__ import annotations

from raycloud.settings import Settings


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
