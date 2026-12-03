"""A non-selectable list header inside a simple workflow."""

from ...core.workflow import Workflow
from .node import NodeRow
from .specs import NodeSpec


class WorkflowListNode(NodeRow):
    """A small header separating a simple workflow's Parts and Steps."""

    def __init__(
        self,
        workflow: Workflow,
        name: str,
        label: str,
        depth: int,
        callbacks=None,
    ):
        spec = NodeSpec(
            kind="workflow_list",
            uid=f"{workflow.uid}:{name}",
            row_id=f"workflow-list:{workflow.uid}:{name}",
            depth=depth,
            label=label,
            selectable=False,
        )
        super().__init__(spec, callbacks)
        self.set_activatable(False)
        self.set_selectable(False)
        self.add_css_class("rf-feature")
