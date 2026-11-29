"""A collapsible section header in the document tree."""

from .node import NodeRow
from .specs import NodeSpec


class SectionNode(NodeRow):
    """A non-selectable header that folds the rows below it."""

    def __init__(
        self,
        name: str,
        label: str,
        count: int,
        expanded: bool,
        callbacks=None,
    ):
        detail = f"{count}" if count else ""
        spec = NodeSpec(
            kind="section",
            uid=f"section:{name}",
            label=label,
            detail=detail,
            selectable=False,
            has_children=bool(count),
            expanded=expanded,
        )
        super().__init__(spec, callbacks)
        self.set_activatable(False)
        self.set_selectable(False)
