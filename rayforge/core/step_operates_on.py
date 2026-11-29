from __future__ import annotations

from enum import IntFlag
from gettext import gettext as _
from typing import TYPE_CHECKING, Any, Protocol, cast

from typing_extensions import Self

if TYPE_CHECKING:
    from blinker import Signal


class _StepProtocol(Protocol):
    """The Step methods this mixin composes with.

    A mixin cannot name its host class, so this protocol describes the
    cooperative methods it reaches through ``super()``.
    """

    def to_dict(self) -> dict[str, Any]: ...

    def get_cache_params(self) -> dict[str, Any]: ...

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self: ...

    @classmethod
    def recipe_value(cls, key: str, value: Any) -> Any: ...

    @classmethod
    def _serialized_keys(cls) -> frozenset[str]: ...


class StepOperatesOn(IntFlag):
    """Contour classes a step processes.

    The flags combine: for example ``OUTERMOST | NESTED`` keeps outer
    solids and holes but skips open paths. ``ALL`` is the default and
    matches the historical behavior of every step.
    """

    NONE = 0
    OUTERMOST = 1
    NESTED = 2
    OPEN = 4
    ALL = OUTERMOST | NESTED | OPEN

    @classmethod
    def from_value(cls, value: int | StepOperatesOn) -> StepOperatesOn:
        """Build a selection, rejecting bits outside the known classes."""
        selection = cls(int(value))
        if int(selection) & ~int(cls.ALL):
            raise ValueError(f"unknown contour selection bits: {value}")
        return selection

    def label(self) -> str:
        """Return a short, translatable name for this selection."""
        if self == self.ALL:
            return _("All contours")
        if self == self.NONE:
            return _("No contours")
        parts = []
        if self & self.OUTERMOST:
            parts.append(_("outer"))
        if self & self.NESTED:
            parts.append(_("inner"))
        if self & self.OPEN:
            parts.append(_("open"))
        return " + ".join(parts)


class OperatesOnMixin:
    """Store and serialize the contour classes a step processes.

    Steps that build a raygeo ``ContourSpec`` mix this in to expose
    which contour classes they trace. It keeps the selection in the
    step cache token and in the project file, omitting the default so
    files written by steps that never change it stay unchanged.
    """

    operates_on: StepOperatesOn
    updated: Signal

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.operates_on = StepOperatesOn.ALL

    def set_operates_on(self, selection: StepOperatesOn | int):
        """Set the contour classes this step processes."""
        new_selection = StepOperatesOn.from_value(selection)
        if self.operates_on == new_selection:
            return
        self.operates_on = new_selection
        self.updated.send(self)

    @classmethod
    def recipe_value(cls, key: str, value: Any) -> Any:
        if key == "operates_on" and isinstance(value, StepOperatesOn):
            return int(value)
        return cast(_StepProtocol, super()).recipe_value(key, value)

    @classmethod
    def _serialized_keys(cls) -> frozenset[str]:
        parent = cast(_StepProtocol, super())
        return parent._serialized_keys() | frozenset({"operates_on"})

    def get_cache_params(self) -> dict[str, Any]:
        params = cast(_StepProtocol, super()).get_cache_params()
        params["operates_on"] = int(self.operates_on)
        return params

    def to_dict(self) -> dict[str, Any]:
        result = cast(_StepProtocol, super()).to_dict()
        if self.operates_on != StepOperatesOn.ALL:
            result["operates_on"] = int(self.operates_on)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        parent = cast(_StepProtocol, super())
        step = cast(Self, parent.from_dict(data))
        try:
            step.operates_on = StepOperatesOn.from_value(
                data.get("operates_on", int(StepOperatesOn.ALL))
            )
        except (TypeError, ValueError):
            step.operates_on = StepOperatesOn.ALL
        return step
