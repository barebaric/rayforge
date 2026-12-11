"""The Rayforge Cloud provider kind.

Rayforge Cloud is a generic connector to the services run by Rayforge.
Each service lives in its own package under ``services``; this module
registers the account and routes the core capability contract to the
matching service.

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

from .client import CloudClient, CloudServiceError
from .services.depthmap.service import DepthMapService
from .services.depthmap.settings import DepthMapSettings
from .settings import (
    ADDON_NAME,
    DEFAULT_LICENSE_PRODUCT_ID,
    DEFAULT_SERVER_URL,
    Settings,
)

logger = logging.getLogger(__name__)

#: Stable identifier stored in the user's ``ai.yaml``. This addon is
#: new under the Rayforge Cloud name; keep the id stable from here on.
PROVIDER_KIND_ID = "raycloud"


class RayforgeCloudProvider(AIProvider):
    """The Rayforge Cloud account and its hosted services.

    A service is selected by the capability a caller asks for; the
    provider itself only holds the account settings and the route.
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

    def connection_settings(self) -> Settings:
        """The account settings shared by every cloud service."""
        return Settings(
            server_url=self.config.base_url or DEFAULT_SERVER_URL,
            api_key=self.config.api_key,
            license_key=self._license_key,
            license_product_id=self._license_product_id,
        )

    def client(self, settings: Settings | None = None) -> CloudClient:
        """A shared-endpoint client carrying this provider's settings."""
        if settings is None:
            settings = self.connection_settings()
        return CloudClient(settings)

    def depthmap(
        self, params: Mapping[str, Any] | None = None
    ) -> DepthMapService:
        """The depth map service configured for one request."""
        return DepthMapService(
            self.connection_settings(),
            DepthMapSettings.from_params(dict(params or {})),
        )

    async def ensure_ready(self, label: str = "") -> None:
        """Makes the connection usable, issuing a key if needed.

        A free key is issued on first use so the user can run a service
        without visiting Settings first. The caller persists the config
        after the key arrives.
        """
        if not self.config.api_key:
            issued = await self.client().request_key(label=label)
            self.config.api_key = str(issued["api_key"])
        await self._ensure_license()

    async def _ensure_license(self) -> None:
        """Claims a configured licence once; never blocks free use."""
        if not self._license_key or self._license_claimed:
            return
        self._license_claimed = True
        try:
            await self.claim_license()
        except CloudServiceError:
            logger.warning(
                "Could not claim the Rayforge Cloud licence",
                exc_info=True,
            )

    async def transform_image(
        self, image: bytes, *, params: Mapping[str, Any]
    ) -> bytes:
        """Turns an image into its grayscale depth map."""
        await self.ensure_ready()
        response = await self.depthmap(params).generate(image)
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
        raise CloudServiceError(
            _("The Rayforge Cloud assistant is not available yet.")
        )

    async def chat_stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        raise CloudServiceError(
            _("The Rayforge Cloud assistant is not available yet.")
        )
        yield

    async def list_models(self) -> list[str]:
        """Cloud services report the model they used per request."""
        return []

    async def test_connection(self) -> tuple[bool, str]:
        """Checks the key against the service's ``/me`` endpoint."""
        try:
            return True, await self.client().check()
        except CloudServiceError as error:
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

    A service call needs somewhere to keep its API key, and asking the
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
