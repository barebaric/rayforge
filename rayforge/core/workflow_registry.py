"""Registry for concrete workflow structures.

Mirrors the step registry pattern: concrete workflow classes register
by class name, the serialized ``workflow_type`` discriminator.

``workflow_types`` registers the built-in structures and names the
default one when it loads. The registry itself stays a plain map so it
does not have to import the module that imports it.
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
        self._default: type[Workflow] | None = None

    def register(
        self, workflow_cls: type[Workflow], is_default: bool = False
    ) -> None:
        """Registers *workflow_cls*, optionally as the default structure.

        The default answers deserialization for a ``workflow_type`` this
        build does not know, so a document from a newer version or a
        missing addon still loads as a usable structure.
        """
        self._classes[workflow_cls.__name__] = workflow_cls
        if is_default or self._default is None:
            self._default = workflow_cls

    def get(self, workflow_type: str) -> type[Workflow] | None:
        """The registered class for a ``workflow_type`` class name."""
        return self._classes.get(workflow_type)

    def default(self) -> type[Workflow] | None:
        """The structure an unknown ``workflow_type`` loads as."""
        return self._default

    def all(self) -> Iterable[type[Workflow]]:
        """All registered workflow classes, in registration order."""
        return self._classes.values()


workflow_registry = WorkflowRegistry()
