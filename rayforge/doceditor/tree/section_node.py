"""A collapsible section header in the document tree."""

from .node import NodeRow
from .specs import NodeSpec


class SectionNode(NodeRow):
    """A non-selectable header that folds the rows below it."""

    def __init__(
        self,
        name: str,
        label: str,
        subtitle: str,
        expanded: bool,
        add_tooltip: str,
        callbacks=None,
    ):
        spec = NodeSpec(
            kind="section",
            uid=f"section:{name}",
            section=name,
            label=label,
            subtitle=subtitle,
            selectable=False,
            has_children=True,
            expanded=expanded,
            add_tooltip=add_tooltip,
        )
        super().__init__(spec, callbacks)
        self.set_activatable(False)
        self.set_selectable(False)
