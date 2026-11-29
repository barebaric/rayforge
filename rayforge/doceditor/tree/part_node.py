"""The rows for the parts beneath a step."""

from collections.abc import Set as AbstractSet
from gettext import gettext as _

from ...core.step import Step
from ...core.workflow import Workflow
from ...core.workpiece import WorkPiece
from .node import NodeRow
from .specs import NodeSpec

_PART_ICON = "model-symbolic"
_ALL_PARTS_ICON = "layers-symbolic"


class PartNode(NodeRow):
    """The row for one part under a step."""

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
            icon=_PART_ICON,
            on=workpiece.visible,
            selected=workpiece.uid in selected,
        )


class AllPartsNode(NodeRow):
    """The row standing in for every part a step applies to."""

    def __init__(
        self,
        step: Step,
        depth: int = 2,
        callbacks=None,
    ):
        super().__init__(self.build_spec(step, depth), callbacks)

    @staticmethod
    def build_spec(step: Step, depth: int = 2) -> NodeSpec:
        return NodeSpec(
            kind="all-parts",
            uid=f"{step.uid}/all-parts",
            depth=depth,
            label=_("All parts"),
            icon=_ALL_PARTS_ICON,
            selectable=False,
        )
