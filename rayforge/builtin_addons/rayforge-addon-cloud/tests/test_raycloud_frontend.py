"""Tests for the Rayforge Cloud addon frontend.

The frontend seeds a provider configuration from the addon's older,
pre-provider settings file and registers the services' actions.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import raycloud.provider as provider_module
from raycloud import frontend
from raycloud.provider import (
    PROVIDER_KIND_ID,
    find_provider_config,
    provider_kind,
)

from rayforge.core.ai.ai_service import AIService


class _StubConfigManager:
    def save(self):
        pass


class _StubContext:
    def __init__(self):
        self.ai_service = AIService()
        self.ai_config_mgr = _StubConfigManager()


@pytest.fixture
def registered_kind():
    from rayforge.core.ai import ai_provider_kind_registry

    ai_provider_kind_registry.register(provider_kind())
    yield
    ai_provider_kind_registry.unregister_all_from_addon("raycloud")


@pytest.fixture
def stub_context(monkeypatch, registered_kind):
    context = _StubContext()
    monkeypatch.setattr(provider_module, "get_context", lambda: context)
    monkeypatch.setattr(frontend, "get_context", lambda: context)
    return context


@pytest.fixture
def addon_data_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "raycloud.settings.get_addon_data_dir",
        lambda _name: tmp_path,
    )
    return tmp_path


def _write_legacy(data_dir: Path, data: dict) -> None:
    import yaml

    (data_dir / "settings.yaml").write_text(yaml.safe_dump(data))


class TestLegacyMigration:
    def test_a_legacy_key_is_adopted(self, stub_context, addon_data_dir):
        _write_legacy(
            addon_data_dir,
            {
                "server_url": "https://legacy.example",
                "api_key": "legacy-key",
                "license_key": "lic-9",
                "license_product_id": "aicloud-pro",
            },
        )
        frontend._migrate_legacy_settings()

        config = find_provider_config()
        assert config is not None
        assert config.api_key == "legacy-key"
        assert config.base_url == "https://legacy.example"
        assert config.options["license_key"] == "lic-9"

    def test_migration_is_idempotent(self, stub_context, addon_data_dir):
        _write_legacy(
            addon_data_dir, {"server_url": "", "api_key": "legacy-key"}
        )
        frontend._migrate_legacy_settings()
        frontend._migrate_legacy_settings()
        configs = [
            c
            for c in stub_context.ai_service.providers.values()
            if c.provider_type == PROVIDER_KIND_ID
        ]
        assert len(configs) == 1

    def test_no_legacy_data_creates_nothing(
        self, stub_context, addon_data_dir
    ):
        frontend._migrate_legacy_settings()
        assert find_provider_config() is None
