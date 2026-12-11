"""Tests for the Rayforge Cloud provider kind.

The provider is the addon's interface to the rest of the application:
these cover the contract the AI layer relies on — the kind registers
and unregisters with the addon, the capability routing finds it, the
conversion options a caller passes reach the depth client, and an old
addon-settings file is adopted rather than orphaned.
"""

from __future__ import annotations

from pathlib import Path

import aicloud.provider as provider_module
import pluggy
import pytest
from aicloud import frontend
from aicloud.client import DepthResponse, DepthServiceError
from aicloud.provider import (
    PROVIDER_KIND_ID,
    RayforgeCloudProvider,
    ensure_provider_config,
    find_provider_config,
    provider_kind,
)
from aicloud.settings import (
    DEFAULT_SERVER_URL,
    MAX_PROCESS_RES,
    MIN_PROCESS_RES,
)

from rayforge.core.ai.ai_service import AIService
from rayforge.core.ai.provider import AICapability
from rayforge.core.hooks import RayforgeSpecs, hookimpl


class _StubConfigManager:
    def __init__(self):
        self.save_calls = 0

    def save(self):
        self.save_calls += 1


class _StubContext:
    def __init__(self):
        self.ai_service = AIService()
        self.ai_config_mgr = _StubConfigManager()


@pytest.fixture
def registered_kind():
    from rayforge.core.ai import ai_provider_kind_registry

    ai_provider_kind_registry.register(provider_kind())
    yield
    ai_provider_kind_registry.unregister_all_from_addon("aicloud")


@pytest.fixture
def stub_context(monkeypatch, registered_kind):
    context = _StubContext()
    monkeypatch.setattr(provider_module, "get_context", lambda: context)
    monkeypatch.setattr(frontend, "get_context", lambda: context)
    return context


def _provider(
    api_key="", license_key="", base_url=""
) -> RayforgeCloudProvider:
    from rayforge.core.ai import AIProviderConfig

    config = AIProviderConfig(
        id=PROVIDER_KIND_ID,
        name="Rayforge Cloud",
        provider_type=PROVIDER_KIND_ID,
        api_key=api_key,
        base_url=base_url,
        default_model="",
        options={"license_key": license_key},
    )
    return RayforgeCloudProvider(config)


class TestProviderKind:
    def test_declares_image_capability_only(self):
        kind = provider_kind()
        assert kind.id == PROVIDER_KIND_ID
        assert kind.capabilities == frozenset({AICapability.IMAGE_TO_IMAGE})
        assert kind.addon_name == "aicloud"

    def test_registers_through_the_hook(self):
        manager = pluggy.PluginManager("rayforge")
        manager.add_hookspecs(RayforgeSpecs)

        class HookImpl:
            @hookimpl
            def register_ai_provider_kinds(self, ai_provider_kind_registry):
                ai_provider_kind_registry.register(provider_kind())

        from rayforge.core.ai import ai_provider_kind_registry

        manager.register(HookImpl())
        manager.hook.register_ai_provider_kinds(
            ai_provider_kind_registry=ai_provider_kind_registry
        )

        try:
            assert ai_provider_kind_registry.get(PROVIDER_KIND_ID) is not None
        finally:
            ai_provider_kind_registry.unregister_all_from_addon("aicloud")

        assert ai_provider_kind_registry.get(PROVIDER_KIND_ID) is None


class TestSettingsFor:
    def test_defaults_come_from_the_configuration(self):
        provider = _provider(
            api_key="key-1", license_key="lic-1", base_url="https://x"
        )
        settings = provider.settings_for({})
        assert settings.server_url == "https://x"
        assert settings.api_key == "key-1"
        assert settings.license_key == "lic-1"

    def test_an_empty_url_falls_back_to_the_default(self):
        settings = _provider().settings_for({})
        assert settings.server_url == DEFAULT_SERVER_URL

    def test_params_override_the_conversion_options(self):
        settings = _provider().settings_for(
            {
                "process_res": 512,
                "enhance": False,
                "invert": True,
                "clip_limit": 3.5,
            }
        )
        assert settings.process_res == 512
        assert settings.enhance is False
        assert settings.invert is True
        assert settings.clip_limit == pytest.approx(3.5)

    def test_process_res_is_clamped_to_the_supported_range(self):
        low = _provider().settings_for({"process_res": 1})
        high = _provider().settings_for({"process_res": 99999})
        assert low.process_res == MIN_PROCESS_RES
        assert high.process_res == MAX_PROCESS_RES


class TestGenerate:
    @pytest.mark.asyncio
    async def test_params_reach_the_depth_request(self, monkeypatch):
        captured = {}

        class _FakeClient:
            def __init__(self, settings):
                captured["settings"] = settings

            async def generate(self, image, *, process_res=None):
                captured["image"] = image
                return DepthResponse(
                    png=b"depth-png",
                    width=1,
                    height=1,
                    model="m",
                    process_res=process_res or 0,
                    seconds=0.0,
                )

        monkeypatch.setattr(provider_module, "DepthClient", _FakeClient)
        provider = _provider(api_key="k")
        png = await provider.transform_image(
            b"input", params={"process_res": 768, "invert": True}
        )

        assert png == b"depth-png"
        assert captured["image"] == b"input"
        assert captured["settings"].process_res == 768
        assert captured["settings"].invert is True


class TestLicence:
    @pytest.mark.asyncio
    async def test_a_configured_licence_is_claimed_once(self, monkeypatch):
        provider = _provider(license_key="licence-key")
        calls = []

        async def claim():
            calls.append(1)
            return "pro"

        monkeypatch.setattr(provider, "claim_license", claim)
        await provider._ensure_license()
        await provider._ensure_license()
        assert calls == [1]

    @pytest.mark.asyncio
    async def test_no_licence_means_no_claim(self, monkeypatch):
        provider = _provider()
        calls = []

        async def claim():
            calls.append(1)
            return "pro"

        monkeypatch.setattr(provider, "claim_license", claim)
        await provider._ensure_license()
        assert calls == []


class TestContract:
    @pytest.mark.asyncio
    async def test_chat_is_refused_with_a_clear_message(self):
        provider = _provider()
        with pytest.raises(DepthServiceError):
            await provider.chat([])

    @pytest.mark.asyncio
    async def test_test_connection_reports_the_check(self, monkeypatch):
        provider = _provider(api_key="k")

        class _FakeClient:
            def __init__(self, settings):
                pass

            async def check(self):
                return "Connected. Plan: free."

        monkeypatch.setattr(provider_module, "DepthClient", _FakeClient)
        ok, message = await provider.test_connection()
        assert ok is True
        assert "free" in message

    @pytest.mark.asyncio
    async def test_test_connection_reports_failures(self, monkeypatch):
        provider = _provider(api_key="k")

        class _FakeClient:
            def __init__(self, settings):
                pass

            async def check(self):
                raise DepthServiceError("No API key configured.")

        monkeypatch.setattr(provider_module, "DepthClient", _FakeClient)
        ok, message = await provider.test_connection()
        assert ok is False
        assert message == "No API key configured."


class TestEnsureProviderConfig:
    def test_creates_one_config_with_the_default_server(self, stub_context):
        config = ensure_provider_config()
        assert config.provider_type == PROVIDER_KIND_ID
        assert config.base_url == DEFAULT_SERVER_URL
        assert stub_context.ai_config_mgr is not None

    def test_an_existing_config_is_returned(self, stub_context):
        first = ensure_provider_config()
        first.api_key = "adopted"
        second = ensure_provider_config()
        assert second is first
        assert second.api_key == "adopted"

    def test_finds_a_config_of_the_right_kind(self, stub_context):
        assert find_provider_config() is None
        created = ensure_provider_config()
        assert find_provider_config() is created


class TestLegacyMigration:
    @pytest.fixture
    def addon_data_dir(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            "aicloud.settings.get_addon_data_dir",
            lambda _name: tmp_path,
        )
        return tmp_path

    def _write_legacy(self, data_dir: Path, data: dict) -> None:
        import yaml

        (data_dir / "settings.yaml").write_text(yaml.safe_dump(data))

    @pytest.mark.asyncio
    async def test_a_legacy_key_is_adopted(self, stub_context, addon_data_dir):
        self._write_legacy(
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
        self._write_legacy(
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
