"""One callable operation inside a versioned API."""

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .context import ApiContext

ApiHandler = Callable[[ApiContext, dict[str, Any]], Awaitable[Any]]

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class ApiOperation:
    """A protocol-neutral operation with a stable name and schema.

    ``required_context`` names the services the handler needs from the
    :class:`~rayforge.core.api.context.ApiContext`. The registry checks
    them before calling the handler, so a transport fails with a clear
    error instead of a missing-key exception.
    """

    name: str
    title: str
    description: str
    input_schema: dict[str, Any]
    handler: ApiHandler
    read_only: bool = False
    destructive: bool = False
    idempotent: bool = False
    required_context: frozenset[str] = frozenset()
    deprecated: bool = False

    def __post_init__(self) -> None:
        if not _NAME_RE.match(self.name):
            raise ValueError(
                f"Invalid API operation name {self.name!r}; use "
                "lowercase letters, digits and underscores"
            )
        if not isinstance(self.input_schema, dict):
            raise TypeError("input_schema must be a dictionary")

    def describe(self) -> dict[str, Any]:
        """Returns the operation metadata without its handler."""
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "input_schema": self.input_schema,
            "read_only": self.read_only,
            "destructive": self.destructive,
            "idempotent": self.idempotent,
            "required_context": sorted(self.required_context),
            "deprecated": self.deprecated,
        }
