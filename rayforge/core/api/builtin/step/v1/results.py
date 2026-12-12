"""Result values for the ``step`` v1 API."""

from dataclasses import dataclass
from typing import Any

from ...models import StepInfo

__all__ = [
    "RemovedStep",
    "StepDescription",
    "StepInfo",
    "StepTypeInfo",
]


@dataclass(frozen=True)
class StepDescription:
    """A step's settings plus the editable descriptors and pass support."""

    step: StepInfo
    settings: tuple[dict[str, Any], ...]
    passes_available: bool


@dataclass(frozen=True)
class StepTypeInfo:
    """One operation type a step can use."""

    type: str
    label: str
    hidden: bool
    needs_workpieces: bool


@dataclass(frozen=True)
class RemovedStep:
    """The step that was removed."""

    removed: StepInfo
