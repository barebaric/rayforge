"""A dimmed hint shown when a section has no items."""

from .node import NodeRow
from .specs import NodeSpec


class PlaceholderNode(NodeRow):
    """A non-selectable row explaining that a section is empty."""

    def __init__(self, spec: NodeSpec, host):
        super().__init__(spec, host)
        self.set_activatable(False)
        self.set_selectable(False)

    def build_widgets(self, spec: NodeSpec) -> bool:
        self._build_placeholder_row(spec)
        return True
