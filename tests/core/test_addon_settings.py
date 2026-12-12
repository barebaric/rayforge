"""Tests for the core-owned addon settings store."""

from __future__ import annotations

import os

import pytest
import yaml

from rayforge import config
from rayforge.core.addon_settings import AddonSettings, addon_config_path


def _isolate(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(config, "ADDON_DATA_DIR", tmp_path / "addon_data")


def test_declared_defaults_are_returned_before_anything_is_written(
    monkeypatch, tmp_path
):
    _isolate(monkeypatch, tmp_path)
    settings = AddonSettings("demo", {"enabled": True, "count": 2})

    assert settings.get("enabled") is True
    assert settings.get("count") == 2
    assert settings.get("unknown") is None
    assert settings.get("unknown", "fallback") == "fallback"


def test_values_written_through_update_are_read_back(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    AddonSettings("demo", {"enabled": True}).update(
        {"enabled": False, "port": 5}
    )
    restored = AddonSettings("demo", {"enabled": True})

    assert restored.get("enabled") is False
    assert restored.get("port") == 5
    assert addon_config_path("demo").exists()


def test_keys_without_a_declared_default_are_kept(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    AddonSettings("demo").set("future_key", "kept")

    assert AddonSettings("demo").get("future_key") == "kept"


def test_saving_keeps_the_previous_version_as_a_backup(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    settings = AddonSettings("demo")

    settings.update({"value": 1})
    settings.update({"value": 2})

    backup = addon_config_path("demo").with_name("addon_config.yaml.bak")
    assert yaml.safe_load(backup.read_text()) == {"value": 1}


def test_a_corrupt_file_is_recovered_from_the_backup(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    path = addon_config_path("demo")
    AddonSettings("demo").update({"value": 1})
    AddonSettings("demo").update({"value": 2})
    path.write_text("{not: valid: yaml")

    settings = AddonSettings("demo")

    assert settings.get("value") == 1
    assert not path.exists()
    assert path.with_name("addon_config.yaml.corrupt").exists()


def test_a_file_that_is_not_a_mapping_uses_the_defaults(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    addon_config_path("demo").write_text("- one\n- two\n")

    settings = AddonSettings("demo", {"enabled": True})

    assert settings.as_dict() == {"enabled": True}


def test_the_store_rejects_an_empty_addon_name():
    with pytest.raises(ValueError):
        AddonSettings("")


def test_a_private_store_writes_an_owner_only_file(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    settings = AddonSettings("demo", private=True)

    settings.update({"api_key": "secret"})

    assert settings.path.exists()
    if os.name == "posix":
        assert settings.path.stat().st_mode & 0o777 == 0o600
