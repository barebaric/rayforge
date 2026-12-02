"""The row for one part as it appears beneath a step."""

from collections.abc import Set as AbstractSet

from ...core.step import Step
from ...core.workflow import Workflow
from ...core.workpiece import WorkPiece
from .node import NodeRow
from .specs import NodeSpec

_PART_ICON = "model-symbolic"


class PartNode(NodeRow):
    """The row for one part under a step."""

    def __init__(
        self,
        workpiece: WorkPiece,
        workflow: Workflow,
        depth: int = 2,
        selected: AbstractSet[str] = frozenset(),
        callbacks=None,
        step: Step | None = None,
    ):
        super().__init__(
            self.build_spec(workpiece, depth, selected),
            callbacks,
        )
        self.workflow = workflow
        self.step = step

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
            icon=_PART_ICON,
            eye=True,
            on=workpiece.visible,
            multi_selectable=True,
            selected=workpiece.uid in selected,
        )
