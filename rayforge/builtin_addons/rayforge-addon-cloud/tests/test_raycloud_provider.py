"""Tests for the Rayforge Cloud provider kind.

The provider is the addon's interface to the rest of the application:
these cover the contract the AI layer relies on — the kind registers
and unregisters with the addon, the capability routing finds it, and
the depth map service receives the options a caller passes.
"""

from __future__ import annotations

import pluggy
import pytest
import raycloud.provider as provider_module
from raycloud.client import CloudServiceError
from raycloud.provider import (
    PROVIDER_KIND_ID,
    RayforgeCloudProvider,
    ensure_provider_config,
    find_provider_config,
    provider_kind,
)
from raycloud.services.depthmap.client import DepthResponse
from raycloud.settings import DEFAULT_SERVER_URL

from rayforge.core.ai.ai_service import AIService
from rayforge.core.ai.provider import AICapability, ChatMessage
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
    ai_provider_kind_registry.unregister_all_from_addon("raycloud")


@pytest.fixture
def stub_context(monkeypatch, registered_kind):
    context = _StubContext()
    monkeypatch.setattr(provider_module, "get_context", lambda: context)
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
    def test_declares_the_image_capability(self):
        kind = provider_kind()
        assert kind.id == PROVIDER_KIND_ID
        assert kind.capabilities == frozenset({AICapability.IMAGE_TO_IMAGE})
        assert kind.addon_name == "raycloud"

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
            ai_provider_kind_registry.unregister_all_from_addon("raycloud")

        assert ai_provider_kind_registry.get(PROVIDER_KIND_ID) is None


class TestConnectionSettings:
    def test_defaults_come_from_the_configuration(self):
        provider = _provider(
            api_key="key-1", license_key="lic-1", base_url="https://x"
        )
        settings = provider.connection_settings()
        assert settings.server_url == "https://x"
        assert settings.api_key == "key-1"
        assert settings.license_key == "lic-1"

    def test_an_empty_url_falls_back_to_the_default(self):
        settings = _provider().connection_settings()
        assert settings.server_url == DEFAULT_SERVER_URL


class TestDepthMap:
    @pytest.mark.asyncio
    async def test_params_reach_the_depth_service(self, monkeypatch):
        captured = {}

        class _FakeService:
            def __init__(self, settings, depth_settings):
                captured["settings"] = settings
                captured["depth_settings"] = depth_settings

            async def generate(self, image):
                captured["image"] = image
                return DepthResponse(
                    png=b"depth-png",
                    width=1,
                    height=1,
                    model="m",
                    process_res=768,
                    seconds=0.0,
                )

        monkeypatch.setattr(provider_module, "DepthMapService", _FakeService)
        provider = _provider(api_key="k")
        png = await provider.transform_image(
            b"input", params={"process_res": 768, "invert": True}
        )

        assert png == b"depth-png"
        assert captured["image"] == b"input"
        assert captured["settings"].api_key == "k"
        assert captured["depth_settings"].process_res == 768
        assert captured["depth_settings"].invert is True


class TestPrepare:
    @pytest.mark.asyncio
    async def test_a_missing_key_is_issued(self, monkeypatch):
        provider = _provider()
        calls = []

        class _FakeClient:
            async def request_key(self, label=""):
                calls.append(label)
                return {"api_key": "issued"}

        monkeypatch.setattr(
            provider, "client", lambda settings=None: _FakeClient()
        )
        await provider.ensure_ready(label="Depth Map")

        assert calls == ["Depth Map"]
        assert provider.config.api_key == "issued"

    @pytest.mark.asyncio
    async def test_an_existing_key_is_kept(self, monkeypatch):
        provider = _provider(api_key="existing")

        class _FakeClient:
            async def request_key(self, label=""):
                raise AssertionError("the key must not be reissued")

        monkeypatch.setattr(
            provider, "client", lambda settings=None: _FakeClient()
        )
        await provider.ensure_ready()

        assert provider.config.api_key == "existing"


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
    async def test_chat_is_not_available_in_this_service(self):
        provider = _provider(api_key="k")
        with pytest.raises(CloudServiceError):
            await provider.chat([ChatMessage(role="user", content="Hello")])

    @pytest.mark.asyncio
    async def test_test_connection_reports_the_check(self, monkeypatch):
        provider = _provider(api_key="k")

        class _FakeClient:
            async def check(self):
                return "Connected. Plan: free."

        monkeypatch.setattr(
            provider, "client", lambda settings=None: _FakeClient()
        )
        ok, message = await provider.test_connection()
        assert ok is True
        assert "free" in message

    @pytest.mark.asyncio
    async def test_test_connection_reports_failures(self, monkeypatch):
        provider = _provider(api_key="k")

        class _FakeClient:
            async def check(self):
                raise CloudServiceError("No API key configured.")

        monkeypatch.setattr(
            provider, "client", lambda settings=None: _FakeClient()
        )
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
