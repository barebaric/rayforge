"""A dimmed hint shown when a section has no items."""

from .node import NodeRow
from .specs import NodeSpec


class PlaceholderNode(NodeRow):
    """A non-selectable row explaining that a section is empty."""

    def __init__(self, name: str, label: str, callbacks=None):
        spec = NodeSpec(
            kind="placeholder",
            uid=f"placeholder:{name}",
            label=label,
            selectable=False,
        )
        super().__init__(spec, callbacks)
        self.set_activatable(False)
        self.set_selectable(False)
