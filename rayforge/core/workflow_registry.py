"""Registry for concrete workflow structures.

Mirrors the step registry pattern: concrete workflow classes register
by class name, the serialized ``workflow_type`` discriminator.

The registry populates itself with the built-in structures on first
lookup. Registration used to happen only as a side effect of importing
``workflow_types``, so a caller that read the registry without that
import saw an empty registry — and the structure combo offered nothing.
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
        self._builtins_loaded = False

    def _load_builtins(self) -> None:
        """Registers the built-in structures once, on first lookup.

        The import is deferred because ``workflow_types`` imports this
        module; importing it at module scope would be circular. Each
        instance loads them, so a fresh registry (a test, or a second
        registry for an addon) is never empty either.
        """
        if self._builtins_loaded:
            return
        self._builtins_loaded = True
        from . import workflow_types

        for workflow_cls in workflow_types.BUILTIN_WORKFLOWS:
            self.register(workflow_cls)

    def register(self, workflow_cls: type[Workflow]) -> None:
        self._classes[workflow_cls.__name__] = workflow_cls

    def get(self, workflow_type: str) -> type[Workflow] | None:
        """The registered class for a ``workflow_type`` class name."""
        self._load_builtins()
        return self._classes.get(workflow_type)

    def all(self) -> Iterable[type[Workflow]]:
        """All registered workflow classes, in registration order."""
        self._load_builtins()
        return self._classes.values()


workflow_registry = WorkflowRegistry()
