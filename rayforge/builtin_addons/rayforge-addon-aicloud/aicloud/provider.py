"""The Rayforge Cloud provider kind.

Depth estimation has no standard wire protocol to adopt, and the
service is ours, so the provider is a thin adapter: it translates the
capability contract — image bytes in, image bytes out — into the depth
service's request, and surfaces the licence key as an extra field that
the generic AI settings page renders like any other.

Registering the kind here rather than hardcoding it in core is the
whole point of ``register_ai_provider_kinds``: the service appears in
the same settings list as the built-in kind, is configured there, and
disappears from that list when the addon is disabled.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Mapping
from gettext import gettext as _
from typing import Any

from rayforge.context import get_context
from rayforge.core.ai import (
    AICapability,
    AIProviderConfig,
    AIProviderKind,
    FieldSpec,
)
from rayforge.core.ai.provider import AIProvider, ChatMessage, ChatResponse

from .client import DepthClient, DepthResponse, DepthServiceError
from .settings import (
    ADDON_NAME,
    DEFAULT_LICENSE_PRODUCT_ID,
    DEFAULT_SERVER_URL,
    MAX_PROCESS_RES,
    MIN_PROCESS_RES,
    Settings,
)

logger = logging.getLogger(__name__)

#: Stable identifier stored in the user's ``ai.yaml``. Never change it:
#: an existing configuration refers to it.
PROVIDER_KIND_ID = "rayforge_cloud"


class RayforgeCloudProvider(AIProvider):
    """Depth maps from the Rayforge Cloud service.

    The service has no chat endpoint, so the chat methods say so rather
    than pretending. Consumers route by capability and ask for
    ``IMAGE_TO_IMAGE``, which is the one thing this provider does.
    """

    capabilities = frozenset({AICapability.IMAGE_TO_IMAGE})

    def __init__(self, config: AIProviderConfig):
        self.config = config
        self._license_key = str(config.options.get("license_key", ""))
        self._license_product_id = str(
            config.options.get("license_product_id")
            or DEFAULT_LICENSE_PRODUCT_ID
        )
        self._license_claimed = False

    def settings_for(self, params: Mapping[str, Any]) -> Settings:
        """Connection settings plus one request's conversion options.

        The caller owns the conversion options — the depth dialog reads
        them from its controls — so they arrive as ``params`` rather
        than being stored here.
        """
        settings = Settings(
            server_url=self.config.base_url or DEFAULT_SERVER_URL,
            api_key=self.config.api_key,
            license_key=self._license_key,
            license_product_id=self._license_product_id,
        )
        if "process_res" in params:
            clamped = max(
                MIN_PROCESS_RES, min(MAX_PROCESS_RES, params["process_res"])
            )
            settings.process_res = int(clamped)
        if "enhance" in params:
            settings.enhance = bool(params["enhance"])
        if "invert" in params:
            settings.invert = bool(params["invert"])
        if "clip_limit" in params:
            settings.clip_limit = float(params["clip_limit"])
        return settings

    def client(self, settings: Settings | None = None) -> DepthClient:
        """A client carrying this provider's connection settings."""
        if settings is None:
            settings = self.settings_for({})
        return DepthClient(settings)

    async def _ensure_license(self) -> None:
        """Claims a configured licence once; never blocks free use."""
        if not self._license_key or self._license_claimed:
            return
        self._license_claimed = True
        try:
            await self.claim_license()
        except DepthServiceError:
            logger.warning(
                "Could not claim the Rayforge Cloud licence",
                exc_info=True,
            )

    async def generate(
        self, image: bytes, *, params: Mapping[str, Any] | None = None
    ) -> DepthResponse:
        """Like ``transform_image``, but returns the full response.

        The depth response carries metadata the generic contract has no
        place for — which model ran, and how long it took — and the
        dialog reports both, so it calls this instead of round-tripping
        through bytes.
        """
        await self._ensure_license()
        return await self.client(self.settings_for(params or {})).generate(
            image
        )

    async def transform_image(
        self, image: bytes, *, params: Mapping[str, Any]
    ) -> bytes:
        """Turns an image into its grayscale depth map."""
        response = await self.generate(image, params=params)
        return response.png

    async def check(self) -> str:
        """Key status as a short human-readable message."""
        await self._ensure_license()
        return await self.client().check()

    async def usage(self) -> tuple[str, int, int]:
        """The key's plan, today's count, and the daily limit."""
        await self._ensure_license()
        return await self.client().usage()

    async def claim_license(self) -> str:
        """Trades the configured licence key for a server tier."""
        return await self.client().claim_license(
            self._license_product_id, self._license_key
        )

    async def chat(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        **kwargs,
    ) -> ChatResponse:
        raise DepthServiceError(
            _("Rayforge Cloud does not provide chat completions.")
        )

    async def chat_stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        raise DepthServiceError(
            _("Rayforge Cloud does not provide chat completions.")
        )
        yield

    async def list_models(self) -> list[str]:
        """The depth service runs one model and reports it per request."""
        return []

    async def test_connection(self) -> tuple[bool, str]:
        """Checks the key against the service's ``/me`` endpoint."""
        try:
            return True, await self.client().check()
        except DepthServiceError as error:
            return False, str(error)

    async def close(self):
        """Nothing to close: every request opens its own session."""


def provider_kind() -> AIProviderKind:
    """The kind this addon contributes to the AI settings page."""
    return AIProviderKind(
        id=PROVIDER_KIND_ID,
        label=_("Rayforge Cloud"),
        factory=RayforgeCloudProvider,
        capabilities=frozenset({AICapability.IMAGE_TO_IMAGE}),
        extra_fields=(
            FieldSpec(
                key="license_key",
                label=_("Licence Key"),
                kind="password",
                subtitle=_(
                    "From your purchase confirmation. Claims the paid "
                    "tier on the next request."
                ),
            ),
        ),
        addon_name=ADDON_NAME,
    )


def find_provider_config() -> AIProviderConfig | None:
    """The configured Rayforge Cloud provider config, or None."""
    service = get_context().ai_service
    for config in service.providers.values():
        if config.provider_type == PROVIDER_KIND_ID:
            return config
    return None


def ensure_provider_config() -> AIProviderConfig:
    """Returns the Rayforge Cloud provider config, creating it if needed.

    A conversion needs somewhere to keep its API key, and asking the
    user to visit the settings first would defeat the point of issuing
    a key without input. One configuration with the default server URL
    is created on demand; the AI service persists it through its
    changed signal.
    """
    existing = find_provider_config()
    if existing is not None:
        return existing

    config = AIProviderConfig(
        id=PROVIDER_KIND_ID,
        name=_("Rayforge Cloud"),
        provider_type=PROVIDER_KIND_ID,
        api_key="",
        base_url=DEFAULT_SERVER_URL,
        default_model="",
    )
    get_context().ai_service.add_provider(config)
    logger.info("Created the Rayforge Cloud provider configuration")
    return config
