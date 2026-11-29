"""The row for one part as it appears beneath a workflow."""

from collections.abc import Set as AbstractSet

from ...core.workflow import Workflow
from ...core.workpiece import WorkPiece
from .node import NodeRow
from .specs import NodeSpec


class PartNode(NodeRow):
    """The row for one part under a workflow."""

    def __init__(
        self,
        workpiece: WorkPiece,
        workflow: Workflow,
        depth: int = 2,
        selected: AbstractSet[str] = frozenset(),
        callbacks=None,
    ):
        super().__init__(
            self.build_spec(workpiece, depth, selected),
            callbacks,
        )
        self.workflow = workflow

    @staticmethod
    def build_spec(
        workpiece: WorkPiece,
        depth: int = 2,
        selected: AbstractSet[str] = frozenset(),
    ) -> NodeSpec:
        return NodeSpec(
            kind="part",
            uid=workpiece.uid,
            depth=depth,
            label=workpiece.name,
            on=workpiece.visible,
            selected=workpiece.uid in selected,
        )
