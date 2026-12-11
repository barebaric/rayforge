import asyncio
import logging
from gettext import gettext as _

from blinker import Signal

from .kinds import AIProviderKind, ai_provider_kind_registry
from .openai_provider import OpenAICompatibleProvider
from .provider import (
    OPENAI_COMPATIBLE,
    AICapability,
    AIProvider,
    AIProviderConfig,
    ChatResponse,
)

logger = logging.getLogger(__name__)

#: The kind every installation has without any addon.
BUILTIN_OPENAI_KIND = AIProviderKind(
    id=OPENAI_COMPATIBLE,
    label=_("OpenAI Compatible"),
    factory=OpenAICompatibleProvider,
    capabilities=frozenset({AICapability.CHAT}),
)


class AIService:
    """
    Central service for AI operations.

    Manages multiple AI providers and exposes a simple interface for addons.
    Addons should use this service rather than configuring providers directly.
    """

    def __init__(self):
        self._providers: dict[str, AIProvider] = {}
        self._configs: dict[str, AIProviderConfig] = {}
        self._default_provider_id: str | None = None
        self.changed = Signal()
        # The built-in kind is registered here rather than by a hook, so
        # it exists before any addon loads and cannot be unregistered.
        ai_provider_kind_registry.register(BUILTIN_OPENAI_KIND)

    @property
    def providers(self) -> dict[str, AIProviderConfig]:
        """Return a copy of provider configs."""
        return dict(self._configs)

    @property
    def default_provider_id(self) -> str | None:
        """Return the ID of the default provider."""
        return self._default_provider_id

    @default_provider_id.setter
    def default_provider_id(self, value: str | None):
        if value and value not in self._configs:
            raise ValueError(f"Unknown provider: {value}")
        self._default_provider_id = value
        self.changed.send(self)

    def add_provider(self, config: AIProviderConfig) -> AIProvider:
        """
        Register a new AI provider.

        Args:
            config: Provider configuration.

        Returns:
            The created provider instance.
        """
        if config.id in self._providers:
            raise ValueError(f"Provider already exists: {config.id}")

        provider = self._create_provider(config)
        self._providers[config.id] = provider
        self._configs[config.id] = config

        if self._default_provider_id is None:
            self._default_provider_id = config.id

        self.changed.send(self)
        logger.info(f"Added AI provider: {config.name} ({config.id})")
        return provider

    def update_provider(self, config: AIProviderConfig) -> AIProvider:
        """
        Update an existing provider's configuration.

        Args:
            config: New provider configuration.

        Returns:
            The recreated provider instance.
        """
        if config.id not in self._providers:
            raise ValueError(f"Provider not found: {config.id}")

        old_provider = self._providers[config.id]

        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.create_task(old_provider.close())
            else:
                loop.run_until_complete(old_provider.close())
        except Exception:
            logger.debug("Failed to close old AI provider", exc_info=True)

        provider = self._create_provider(config)
        self._providers[config.id] = provider
        self._configs[config.id] = config
        self.changed.send(self)
        logger.info(f"Updated AI provider: {config.name} ({config.id})")
        return provider

    def remove_provider(self, provider_id: str):
        """
        Remove a provider.

        Args:
            provider_id: ID of the provider to remove.
        """
        if provider_id not in self._providers:
            raise ValueError(f"Provider not found: {provider_id}")

        provider = self._providers[provider_id]
        import asyncio

        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.create_task(provider.close())
            else:
                loop.run_until_complete(provider.close())
        except Exception:
            logger.debug("Failed to close AI provider", exc_info=True)

        del self._providers[provider_id]
        del self._configs[provider_id]

        if self._default_provider_id == provider_id:
            remaining = list(self._configs.keys())
            self._default_provider_id = remaining[0] if remaining else None

        self.changed.send(self)
        logger.info(f"Removed AI provider: {provider_id}")

    def _create_provider(self, config: AIProviderConfig) -> AIProvider:
        """Builds the provider for a configuration.

        Raises ``ValueError`` for an unknown kind, which the caller
        turns into a skip rather than a crash: an addon that provided a
        kind can be disabled, and that must not take every other
        provider down with it.
        """
        kind = ai_provider_kind_registry.get(config.provider_type)
        if kind is None:
            raise ValueError(f"Unknown provider type: {config.provider_type}")
        return kind.factory(config)

    def create_transient(self, config: AIProviderConfig) -> AIProvider:
        """Builds a provider without registering it.

        Used to test a configuration the user is still editing. Goes
        through the same factory as a real provider, so the test
        exercises the kind that will actually be used.
        """
        return self._create_provider(config)

    def get_provider(
        self,
        provider_id: str | None = None,
        capability: AICapability | None = None,
    ) -> AIProvider | None:
        """
        Get a provider by ID, or the default provider.

        Args:
            provider_id: Specific provider ID, or None for default.
            capability: When given, only a provider declaring this
                capability is returned. The default provider is used if
                it qualifies, otherwise the first enabled one that does,
                so asking for an image provider never silently returns a
                chat-only endpoint.

        Returns:
            Provider instance if found and enabled, else None.
        """
        pid = provider_id or self._default_provider_id
        if pid and pid in self._providers:
            config = self._configs[pid]
            if config.enabled and self._supports(pid, capability):
                return self._providers[pid]

        if provider_id is None and capability is not None:
            for candidate_id in self._configs:
                if not self._configs[candidate_id].enabled:
                    continue
                if self._supports(candidate_id, capability):
                    return self._providers[candidate_id]
        return None

    def _supports(
        self, provider_id: str, capability: AICapability | None
    ) -> bool:
        """Whether a provider declares a capability, or any if None."""
        if capability is None:
            return True
        provider = self._providers.get(provider_id)
        if provider is None:
            return False
        return capability in provider.capabilities

    def get_config(self, provider_id: str) -> AIProviderConfig | None:
        """Get a provider configuration by ID."""
        return self._configs.get(provider_id)

    async def chat(
        self, messages: list, provider_id: str | None = None, **kwargs
    ) -> ChatResponse | None:
        """
        Send a chat request using the specified or default provider.

        Args:
            messages: List of ChatMessage objects.
            provider_id: Specific provider ID, or None for default.
            **kwargs: Additional arguments passed to the provider.

        Returns:
            ChatResponse if successful, None if no provider available.
        """
        provider = self.get_provider(provider_id, capability=AICapability.CHAT)
        if provider is None:
            return None
        return await provider.chat(messages, **kwargs)

    async def chat_stream(
        self, messages: list, provider_id: str | None = None, **kwargs
    ):
        """
        Stream a chat response using the specified or default provider.

        Args:
            messages: List of ChatMessage objects.
            provider_id: Specific provider ID, or None for default.
            **kwargs: Additional arguments passed to the provider.

        Yields:
            Content chunks as they arrive.
        """
        provider = self.get_provider(provider_id, capability=AICapability.CHAT)
        if provider is None:
            return
        async for chunk in provider.chat_stream(messages, **kwargs):
            yield chunk

    async def transform_image(
        self,
        image: bytes,
        *,
        params: dict | None = None,
        provider_id: str | None = None,
    ) -> bytes | None:
        """Runs an image-to-image request on a capable provider.

        Returns None when no provider declares the capability, which the
        caller should treat as "not configured" rather than an error.
        ``params`` defaults to the provider's own configured options, so
        a caller that just wants the user's settings can pass nothing.
        """
        provider = self.get_provider(
            provider_id, capability=AICapability.IMAGE_TO_IMAGE
        )
        if provider is None:
            return None

        pid = provider_id or self._default_provider_id
        if params is None:
            config = self._configs.get(pid) if pid else None
            params = dict(config.options) if config else {}
        return await provider.transform_image(image, params=params)

    def load_from_config(self, data: dict):
        """
        Load providers from persisted configuration.

        Args:
            data: Dictionary with "providers" list and "default_provider".
        """
        providers_data = data.get("providers", [])
        for provider_data in providers_data:
            try:
                config = AIProviderConfig.from_dict(provider_data)
                self.add_provider(config)
            except ValueError as e:
                # One unusable provider must not cost the others. This
                # is the path an addon-disabled provider takes, so the
                # message names the kind that is missing.
                logger.warning(
                    "Skipping AI provider %r: %s",
                    provider_data.get("id", "?"),
                    e,
                )

        default_id = data.get("default_provider")
        if default_id and default_id in self._configs:
            self._default_provider_id = default_id

    def to_dict(self) -> dict:
        """
        Serialize service state for persistence.

        Returns:
            Dictionary with providers and default_provider.
        """
        return {
            "providers": [cfg.to_dict() for cfg in self._configs.values()],
            "default_provider": self._default_provider_id,
        }

    async def close_all(self):
        """Close all provider connections."""
        for provider in self._providers.values():
            try:
                await provider.close()
            except (OSError, TimeoutError, ValueError) as e:
                logger.warning(f"Error closing provider: {e}")
