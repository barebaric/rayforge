"""One callable operation inside a versioned API."""

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .context import ApiContext

ApiHandler = Callable[[ApiContext, Any], Awaitable[Any]]

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class ApiOperation:
    """A typed, protocol-neutral operation.

    ``params_type`` is the dataclass the handler expects, or ``None``
    when the operation takes no parameters. ``result_type`` describes
    the value the handler returns; it is metadata for consumers, not a
    serialization contract.

    ``required_context`` names the services the handler needs from the
    :class:`~rayforge.core.api.context.ApiContext`. The registry checks
    them before calling the handler, so a caller fails with a clear
    error instead of a missing-key exception.
    """

    name: str
    title: str
    description: str
    handler: ApiHandler
    params_type: type | None = None
    result_type: Any = None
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
        if self.params_type is not None and not isinstance(
            self.params_type, type
        ):
            raise TypeError("params_type must be a class or None")
