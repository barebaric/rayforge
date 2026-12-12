"""A named API at one version."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .operation import ApiOperation

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class Api:
    """One version of a named interface.

    Versions are independent per API: ``document`` v1 and ``document``
    v2 may both be registered, and consumers pin the version they use.
    """

    name: str
    version: int
    title: str
    description: str
    operations: Mapping[str, ApiOperation]
    deprecated: bool = False
    replaced_by: tuple[str, int] | None = None

    def __post_init__(self) -> None:
        if not _NAME_RE.match(self.name):
            raise ValueError(
                f"Invalid API name {self.name!r}; use lowercase letters, "
                "digits and underscores"
            )
        if not isinstance(self.version, int) or self.version < 1:
            raise ValueError("An API version must be an integer >= 1")
        operations = dict(self.operations)
        for key, operation in operations.items():
            if key != operation.name:
                raise ValueError(
                    f"Operation key {key!r} does not match its name "
                    f"{operation.name!r}"
                )
        if not operations:
            raise ValueError("An API needs at least one operation")
        object.__setattr__(self, "operations", MappingProxyType(operations))

    @property
    def qualified_name(self) -> str:
        """The name and version, for logs and documentation."""
        return f"{self.name}.v{self.version}"

    def get_operation(self, name: str) -> ApiOperation | None:
        """Returns one operation by name, or ``None``."""
        return self.operations.get(name)

    def describe(self) -> dict[str, Any]:
        """Returns JSON-friendly metadata for discovery."""
        replaced_by = (
            list(self.replaced_by) if self.replaced_by is not None else None
        )
        return {
            "name": self.name,
            "version": self.version,
            "title": self.title,
            "description": self.description,
            "deprecated": self.deprecated,
            "replaced_by": replaced_by,
            "operations": [
                operation.describe() for operation in self.operations.values()
            ],
        }
