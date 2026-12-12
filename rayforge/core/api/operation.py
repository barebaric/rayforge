"""One callable operation inside a versioned API."""

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import GenericAlias
from typing import Generic, Protocol, TypeVar

from .context import ApiContext

ParamsT = TypeVar("ParamsT")
ResultT = TypeVar("ResultT")

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class ApiOperationLike(Protocol):
    """The metadata and callable every registered operation exposes."""

    @property
    def name(self) -> str: ...

    @property
    def title(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def params_type(self) -> type | None: ...

    @property
    def result_type(self) -> type | GenericAlias | None: ...

    @property
    def read_only(self) -> bool: ...

    @property
    def destructive(self) -> bool: ...

    @property
    def idempotent(self) -> bool: ...

    @property
    def required_context(self) -> frozenset[str]: ...

    @property
    def deprecated(self) -> bool: ...

    @property
    def handler(self) -> Callable[..., Awaitable[object]]: ...


@dataclass(frozen=True)
class ApiOperation(Generic[ParamsT, ResultT]):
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
    handler: Callable[[ApiContext, ParamsT], Awaitable[ResultT]]
    params_type: type[ParamsT] | None = None
    result_type: type | GenericAlias | None = None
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
        if self.result_type is not None and not isinstance(
            self.result_type, (type, GenericAlias)
        ):
            raise TypeError(
                "result_type must be a type, a generic alias, or None"
            )
