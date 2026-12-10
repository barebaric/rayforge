import json
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from gettext import gettext as _
from typing import Any, ClassVar


class AIServiceError(Exception):
    """Raised when AI service encounters an error."""


HTTP_STATUS_MESSAGES = {
    400: _("Bad request"),
    401: _("Authentication failed - please check your API key"),
    403: _("Access forbidden - please check your API key permissions"),
    404: _("API endpoint not found - please check the base URL"),
    429: _("Rate limited - please wait and try again"),
    500: _("Server error - please try again later"),
    502: _("Server error - please try again later"),
    503: _("Service unavailable - please try again later"),
}


def extract_api_error(body: str) -> str | None:
    """Extract a human-readable error from a JSON API response body."""
    try:
        data = json.loads(body)
        if isinstance(data, list):
            data = data[0] if data else {}
        error = data.get("error", data)
        if isinstance(error, dict):
            return error.get("message") or error.get("status")
        return str(error) if error else None
    except (json.JSONDecodeError, AttributeError):
        return None


def make_api_error_message(status: int, body: str) -> str:
    """Build a user-friendly error message from an HTTP status and body."""
    generic = HTTP_STATUS_MESSAGES.get(
        status,
        _("Server returned error {code}").format(code=status),
    )
    detail = extract_api_error(body) if body else None
    if detail:
        return f"{generic}: {detail}"
    return generic


class AICapability(Enum):
    """What a provider can do.

    A provider declares the capabilities it supports; the service asks
    for one when routing, so an image task never lands on a chat-only
    endpoint and a chat task never lands on a depth adapter.
    """

    CHAT = "chat"
    IMAGE_TO_IMAGE = "image_to_image"


#: The built-in kind. Addons register more through the kind registry.
OPENAI_COMPATIBLE = "openai_compatible"


@dataclass
class AIProviderConfig:
    """
    One configured provider.

    ``provider_type`` is the id of a registered provider kind, kept as a
    plain string so a kind an addon registered round-trips through
    ``ai.yaml`` unchanged. ``options`` holds whatever extra fields the
    kind declared, so a provider that needs more than the common fields
    does not grow this dataclass.
    """

    id: str
    name: str
    provider_type: str
    api_key: str
    base_url: str
    default_model: str
    enabled: bool = True
    options: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "provider_type": self.provider_type,
            "api_key": self.api_key,
            "base_url": self.base_url,
            "default_model": self.default_model,
            "enabled": self.enabled,
            "options": dict(self.options),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "AIProviderConfig":
        raw_options = data.get("options")
        options = dict(raw_options) if isinstance(raw_options, dict) else {}
        return cls(
            id=str(data.get("id", "")),
            name=str(data.get("name", "")),
            provider_type=str(data.get("provider_type", "")),
            api_key=str(data.get("api_key", "")),
            base_url=str(data.get("base_url", "")),
            default_model=str(data.get("default_model", "")),
            enabled=bool(data.get("enabled", True)),
            options=options,
        )


@dataclass
class ChatMessage:
    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class ChatResponse:
    content: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)


class AIProvider(ABC):
    """Base interface for AI providers.

    The chat methods are the original surface and every provider
    implements them; a provider that cannot chat is better modelled as
    something other than an AI provider.

    ``capabilities`` is what the service routes on. ``transform_image``
    is the only non-chat operation and is deliberately generic — "image
    in, image out" covers depth estimation, edge detection and style
    transfer alike, and none of them has a standard request format to
    conform to. A provider that does not declare ``IMAGE_TO_IMAGE``
    never sees a call to it.
    """

    capabilities: ClassVar[frozenset[AICapability]] = frozenset(
        {AICapability.CHAT}
    )

    @abstractmethod
    async def chat(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        **kwargs,
    ) -> ChatResponse:
        """Send a chat completion request."""

    @abstractmethod
    def chat_stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """
        Stream chat completion response.

        This is an async generator that yields content chunks.
        """

    @abstractmethod
    async def list_models(self) -> list[str]:
        """List available models."""

    async def transform_image(
        self, image: bytes, *, params: Mapping[str, Any]
    ) -> bytes:
        """Turns one image into another: image bytes in, image bytes out.

        Only meaningful for a provider declaring
        ``AICapability.IMAGE_TO_IMAGE``. ``params`` carries the
        provider-declared options from its configuration, so the caller
        does not need to know which provider it is talking to.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not transform images"
        )

    @abstractmethod
    async def test_connection(self) -> tuple[bool, str]:
        """
        Test if the provider is reachable and configured.

        Returns:
            Tuple of (success, message) where message describes the result.
        """

    @abstractmethod
    async def close(self):
        """Close any open connections."""
