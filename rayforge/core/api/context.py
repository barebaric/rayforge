"""The service container passed to every API operation."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .errors import ApiContextError


@dataclass(frozen=True)
class ApiContext:
    """Services an API operation may use.

    The layer does not interpret the keys. Each API documents the
    services it needs, and the caller that invokes the operation
    provides them. This keeps the API layer independent of the
    application, a user interface, or a transport.
    """

    services: Mapping[str, Any]

    def __init__(self, services: Mapping[str, Any] | None = None):
        object.__setattr__(
            self, "services", MappingProxyType(dict(services or {}))
        )

    def get(self, key: str, default: Any = None) -> Any:
        """Returns a service, or ``default`` when it is not provided."""
        return self.services.get(key, default)

    def has(self, key: str) -> bool:
        """Whether the caller provided the named service."""
        return key in self.services

    def require(self, key: str) -> Any:
        """Returns a service, raising when the caller omitted it."""
        try:
            return self.services[key]
        except KeyError as error:
            raise ApiContextError(
                f"The API context has no '{key}' service"
            ) from error
