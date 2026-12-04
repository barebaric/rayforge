"""A collapsible section header in the document tree."""

from .node import NodeRow
from .specs import NodeSpec


class SectionNode(NodeRow):
    """A non-selectable header that folds the rows below it."""

    def __init__(self, spec: NodeSpec, host):
        super().__init__(spec, host)
        self.set_activatable(False)
        self.set_selectable(False)

    def build_widgets(self, spec: NodeSpec) -> bool:
        self._build_section_row(spec)
        return True
