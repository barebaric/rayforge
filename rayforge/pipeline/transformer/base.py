from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from blinker import Signal

from ...core.workpiece import WorkPiece

if TYPE_CHECKING:
    from raygeo.geo import Geometry

    from ...machine.models.machine import Machine


class TransformerUnavailableError(ValueError):
    """A transformer cannot run in the current machine state."""


class OpsTransformer(ABC):
    """
    Transforms an Ops object in-place.
    Examples may include:

    - Applying travel path optimizations
    - Applying arc welding
    """

    POSITION_SENSITIVE: bool = False

    #: The raygeo transformer spec ``name()`` this transformer produces
    #: (e.g. ``"overscan"``), used to label batch progress details.
    SPEC_NAME: ClassVar[str] = ""

    #: Whether this transformer can be used as a workflow post processor
    #: (applied to a workflow's merged toolpath in machine space).
    #: Declared by addons; the workflow settings render every
    #: registered transformer with this flag, unconditionally.
    WORKFLOW_APPLICABLE: ClassVar[bool] = False

    def __init__(self, enabled: bool = True, **kwargs):
        self._enabled = enabled
        self.changed = Signal()
        self.extra: dict[str, Any] = {}

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool):
        """Sets the enabled state and signals a change."""
        if self._enabled != enabled:
            self._enabled = enabled
            self.changed.send(self)

    @enabled.setter
    def enabled(self, enabled: bool) -> None:
        """Convenience setter, delegates to set_enabled."""
        self.set_enabled(enabled)

    @property
    @abstractmethod
    def label(self) -> str:
        """A short label for the transformation, used in UI."""

    @property
    @abstractmethod
    def description(self) -> str:
        """A brief one-line description of the transformation."""

    @abstractmethod
    def to_spec(
        self,
        workpiece: WorkPiece | None,
        stock_geometries: list[Geometry] | None,
        machine: Machine | None,
        settings: dict[str, Any] | None = None,
    ) -> Any:
        """Return the typed Rust spec for this transformer.

        The transformer is self-sufficient: it queries whatever state
        it needs from *machine* (the resolved
        :class:`~rayforge.machine.models.machine.Machine`, or ``None``
        when unavailable). *settings* carries the values the step that
        owns this transformer offers through
        :meth:`~rayforge.core.step.Step.transformer_settings`; it is
        ``None`` for workflow-level post processors, which run after the
        steps have been merged. Transformers must treat every key as
        optional and fall back to their own configured default, because
        the step type they are attached to may not provide it.

        Implementations must not return ``None``: if the transformer
        cannot run, raise an exception describing the misconfiguration
        instead.
        """

    def to_dict(self) -> dict[str, Any]:
        """Serializes the transformer's configuration to a dictionary."""
        result = {
            "name": self.__class__.__name__,
            "enabled": self.enabled,
        }
        result.update(self.extra)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OpsTransformer:
        """
        Acts as a factory to create a transformer instance from a dictionary.
        This method should be called on the base class, e.g.,
        `OpsTransformer.from_dict(...)`.
        It determines the correct subclass to instantiate based on the 'name'
        field.
        """
        # If this is called on a subclass, it must be implemented there.
        # This factory logic is only for when called on the base class.
        if cls is not OpsTransformer:
            raise NotImplementedError(
                f"{cls.__name__} must implement its own from_dict classmethod."
            )

        from .placeholder import PlaceholderTransformer
        from .registry import transformer_registry

        name = data.get("name")
        if not name:
            raise ValueError("Transformer data is missing 'name' field.")

        target_cls = transformer_registry.get(name)
        if not target_cls:
            return PlaceholderTransformer.from_dict(data)

        # Dispatch to the specific class's from_dict method
        instance = target_cls.from_dict(data)

        # Extract unknown attributes for forward compatibility
        known_keys = {"name", "enabled"}
        extra = {k: v for k, v in data.items() if k not in known_keys}
        instance.extra = extra

        return instance
