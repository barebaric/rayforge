"""Registry for concrete workflow structures.

Mirrors the step registry pattern: concrete workflow classes register
by class name, the serialized ``workflow_type`` discriminator.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workflow import Workflow


class WorkflowRegistry:
    """Maps serialized workflow type names to workflow classes."""

    def __init__(self):
        self._classes: dict[str, type[Workflow]] = {}

    def register(self, workflow_cls: type[Workflow]) -> None:
        self._classes[workflow_cls.__name__] = workflow_cls

    def get(self, workflow_type: str) -> type[Workflow] | None:
        """The registered class for a ``workflow_type`` class name."""
        return self._classes.get(workflow_type)

    def all(self) -> Iterable[type[Workflow]]:
        """All registered workflow classes, in registration order."""
        return self._classes.values()


workflow_registry = WorkflowRegistry()
