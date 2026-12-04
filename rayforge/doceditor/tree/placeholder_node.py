"""A dimmed hint shown when a section has no items."""

from dataclasses import dataclass

from .node import NodeRow
from .specs import NodeSpec


@dataclass(frozen=True)
class Placeholder:
    """What an empty section says, and the name it is identified by."""

    name: str
    hint: str


class PlaceholderNode(NodeRow):
    """A non-selectable row explaining that a section is empty."""

    SPEC_KIND = "placeholder"

    def __init__(self, placeholder, callbacks=None, context=None, depth=0):
        super().__init__(placeholder, callbacks, context, depth)
        self.set_activatable(False)
        self.set_selectable(False)

    def build_widgets(self, spec: NodeSpec) -> bool:
        self._build_placeholder_row(spec)
        return True

    @classmethod
    def build_spec(cls, placeholder, depth: int, context) -> NodeSpec:
        return cls.make_spec(
            uid=f"placeholder:{placeholder.name}",
            label=placeholder.hint,
            selectable=False,
        )
