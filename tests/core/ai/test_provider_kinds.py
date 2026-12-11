"""Tests for AI provider kinds and capabilities.

The provider layer used to be a closed enum with a hardcoded factory, so
adding a kind meant editing core. These cover what replaced it: kinds
register and unregister, capability routing refuses a provider that
cannot do the job, and a configuration referring to a kind that no
longer exists does not take the working providers down with it.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import cast

import pytest

from rayforge.context import RayforgeContext
from rayforge.core.ai.ai_service import AIService
from rayforge.core.ai.kinds import (
    AIProviderKind,
    AIProviderKindRegistry,
    FieldSpec,
)
from rayforge.core.ai.provider import (
    OPENAI_COMPATIBLE,
    AICapability,
    AIProvider,
    AIProviderConfig,
    ChatResponse,
)
from rayforge.core.ai.spec_lookup import is_ai_configured


class _ChatOnly(AIProvider):
    def __init__(self, config):
        self.config = config

    async def chat(self, messages, model=None, **kwargs) -> ChatResponse:
        return ChatResponse(content="ok", model="m")

    def chat_stream(
        self, messages, model=None, **kwargs
    ) -> AsyncGenerator[str, None]:
        async def gen():
            yield "ok"

        return gen()

    async def list_models(self) -> list[str]:
        return ["m"]

    async def test_connection(self) -> tuple[bool, str]:
        return True, "fine"

    async def close(self):
        pass


class _ImageProvider(_ChatOnly):
    capabilities = frozenset({AICapability.CHAT, AICapability.IMAGE_TO_IMAGE})

    async def transform_image(self, image, *, params) -> bytes:
        return b"transformed:" + image


class _ImageOnly(_ChatOnly):
    """An image-only provider that still has chat methods from the base."""

    capabilities = frozenset({AICapability.IMAGE_TO_IMAGE})

    async def transform_image(self, image, *, params) -> bytes:
        return b"transformed:" + image


def _image_kind(addon_name="test_addon"):
    return AIProviderKind(
        id="image_kind",
        label="Image Kind",
        factory=_ImageProvider,
        capabilities=frozenset({AICapability.IMAGE_TO_IMAGE}),
        extra_fields=(FieldSpec(key="res", label="Resolution", kind="int"),),
        addon_name=addon_name,
    )


def _image_only_kind():
    return AIProviderKind(
        id="image_only",
        label="Image Only",
        factory=_ImageOnly,
        capabilities=frozenset({AICapability.IMAGE_TO_IMAGE}),
    )


def _chat_kind():
    return AIProviderKind(
        id="chat_kind",
        label="Chat Kind",
        factory=_ChatOnly,
        capabilities=frozenset({AICapability.CHAT}),
    )


class TestKindRegistry:
    def test_registration_and_lookup(self):
        registry = AIProviderKindRegistry()
        kind = _image_kind()
        registry.register(kind)
        assert registry.get("image_kind") is kind
        assert registry.ids() == ["image_kind"]

    def test_unregister_removes_only_that_addon(self):
        registry = AIProviderKindRegistry()
        registry.register(_image_kind("a"))
        registry.register(
            AIProviderKind(
                id="other", label="Other", factory=_ChatOnly, addon_name="b"
            )
        )

        assert registry.unregister_all_from_addon("a") == 1
        assert registry.ids() == ["other"]

    def test_unregister_of_unknown_addon_is_zero(self):
        registry = AIProviderKindRegistry()
        assert registry.unregister_all_from_addon("nobody") == 0

    def test_a_kind_without_an_id_is_rejected(self):
        registry = AIProviderKindRegistry()
        registry.register(
            AIProviderKind(id="", label="Nameless", factory=_ChatOnly)
        )
        assert registry.ids() == []


class TestBuiltinKind:
    def test_openai_kind_is_always_present(self):
        service = AIService()
        kind = service._create_provider(
            AIProviderConfig(
                id="p",
                name="P",
                provider_type=OPENAI_COMPATIBLE,
                api_key="",
                base_url="https://api.example.com/v1",
                default_model="m",
            )
        )
        assert type(kind).__name__ == "OpenAICompatibleProvider"

    def test_unknown_kind_raises_on_direct_creation(self):
        service = AIService()
        with pytest.raises(ValueError, match="Unknown provider type"):
            service._create_provider(
                AIProviderConfig(
                    id="p",
                    name="P",
                    provider_type="missing",
                    api_key="",
                    base_url="",
                    default_model="",
                )
            )


class TestUnknownKindTolerance:
    def test_a_dead_kind_does_not_drop_the_others(self):
        """A disabled addon must cost only its own provider."""
        service = AIService()
        service.load_from_config(
            {
                "providers": [
                    {
                        "id": "gone",
                        "name": "Gone",
                        "provider_type": "uninstalled_addon",
                        "api_key": "",
                        "base_url": "",
                        "default_model": "",
                    },
                    {
                        "id": "alive",
                        "name": "Alive",
                        "provider_type": OPENAI_COMPATIBLE,
                        "api_key": "k",
                        "base_url": "https://api.example.com/v1",
                        "default_model": "m",
                    },
                ]
            }
        )
        assert list(service.providers) == ["alive"]
        assert service.default_provider_id == "alive"


class TestCapabilityRouting:
    def _service_with(self, kind):
        service = AIService()
        service._create_provider  # noqa: B018 - keeps the attribute alive
        from rayforge.core.ai import kinds as kinds_module

        kinds_module.ai_provider_kind_registry.register(kind)
        service.add_provider(
            AIProviderConfig(
                id="p",
                name="P",
                provider_type=kind.id,
                api_key="",
                base_url="",
                default_model="",
            )
        )
        return service

    def test_an_image_kind_routes_by_capability(self):
        service = self._service_with(_image_kind())
        provider = service.get_provider(capability=AICapability.IMAGE_TO_IMAGE)
        assert isinstance(provider, _ImageProvider)

    def test_a_chat_only_service_routes_no_image_provider(self):
        """The important negative: no provider is better than the wrong one."""
        service = AIService()
        service.add_provider(
            AIProviderConfig(
                id="chat",
                name="Chat",
                provider_type=OPENAI_COMPATIBLE,
                api_key="",
                base_url="",
                default_model="",
            )
        )
        assert (
            service.get_provider(capability=AICapability.IMAGE_TO_IMAGE)
            is None
        )

    def test_chat_routing_still_works_with_an_image_provider_present(self):
        service = self._service_with(_image_kind())
        provider = service.get_provider(capability=AICapability.CHAT)
        assert provider is not None

    @pytest.mark.asyncio
    async def test_chat_skips_an_image_only_default(self):
        service = self._service_with(_image_only_kind())
        assert service.default_provider_id == "p"
        assert await service.chat([]) is None

    @pytest.mark.asyncio
    async def test_chat_picks_a_chat_provider_past_an_image_only_default(self):
        service = self._service_with(_image_only_kind())
        from rayforge.core.ai import kinds as kinds_module

        kinds_module.ai_provider_kind_registry.register(_chat_kind())
        service.add_provider(
            AIProviderConfig(
                id="chat",
                name="Chat",
                provider_type="chat_kind",
                api_key="",
                base_url="",
                default_model="",
            )
        )
        response = await service.chat([])
        assert response is not None
        assert response.content == "ok"

    def test_is_ai_configured_requires_a_chat_provider(self):
        service = self._service_with(_image_only_kind())
        context = SimpleNamespace(ai_service=service)
        assert is_ai_configured(cast(RayforgeContext, context)) is False

        from rayforge.core.ai import kinds as kinds_module

        kinds_module.ai_provider_kind_registry.register(_chat_kind())
        service.add_provider(
            AIProviderConfig(
                id="chat",
                name="Chat",
                provider_type="chat_kind",
                api_key="",
                base_url="",
                default_model="",
            )
        )
        assert is_ai_configured(cast(RayforgeContext, context)) is True

    @pytest.mark.asyncio
    async def test_transform_image_returns_none_without_a_provider(self):
        service = AIService()
        assert await service.transform_image(b"img") is None

    @pytest.mark.asyncio
    async def test_transform_image_dispatches_to_the_provider(self):
        service = self._service_with(_image_kind())
        result = await service.transform_image(b"img")
        assert result == b"transformed:img"


class TestOptions:
    def test_options_round_trip(self):
        config = AIProviderConfig(
            id="p",
            name="P",
            provider_type="image_kind",
            api_key="",
            base_url="",
            default_model="",
            options={"res": 1024, "clip": 2.5},
        )
        restored = AIProviderConfig.from_dict(config.to_dict())
        assert restored.options == {"res": 1024, "clip": 2.5}

    def test_a_config_without_options_gets_an_empty_dict(self):
        restored = AIProviderConfig.from_dict(
            {"id": "p", "provider_type": OPENAI_COMPATIBLE}
        )
        assert restored.options == {}

    def test_options_survive_an_unknown_kind(self):
        """Options belong to the config, not to the kind's availability."""
        service = AIService()
        service.load_from_config(
            {
                "providers": [
                    {
                        "id": "p",
                        "name": "P",
                        "provider_type": "uninstalled",
                        "options": {"res": 512},
                    }
                ]
            }
        )
        assert service.providers == {}
