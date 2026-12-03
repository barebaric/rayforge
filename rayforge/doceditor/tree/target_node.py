"""The row for a Group or WorkPiece target inside a workflow."""

from collections.abc import Set as AbstractSet
from gettext import ngettext

from ...core.group import Group
from ...core.step import Step
from ...core.workflow import Workflow
from ...core.workpiece import WorkPiece
from .node import NodeRow
from .specs import NodeSpec

_GROUP_ICON = "layers-symbolic"
_PART_ICON = "model-symbolic"


def target_row(
    workflow: Workflow,
    uid: str,
    depth: int,
    selected: AbstractSet[str],
    callbacks,
    step: Step | None = None,
) -> NodeRow | None:
    """The row for one Group/WorkPiece target UID, or None.

    A WorkPiece target of a step becomes a :class:`PartNode` so it keeps
    its remove-from-step menu; Group targets and workflow-level targets
    become :class:`TargetNode` rows.
    """
    item = workflow.resolve_target(uid)
    if item is None:
        return None
    if isinstance(item, WorkPiece) and step is not None:
        from .part_node import PartNode

        return PartNode(item, workflow, depth, selected, callbacks, step=step)
    return TargetNode(workflow, item, depth, selected, callbacks, step=step)


class TargetNode(NodeRow):
    """A Group or WorkPiece used as a workflow target."""

    def __init__(
        self,
        workflow: Workflow,
        item: Group | WorkPiece,
        depth: int,
        selected: AbstractSet[str] = frozenset(),
        callbacks=None,
        step: Step | None = None,
    ):
        super().__init__(self.build_spec(item, depth, selected), callbacks)
        self.workflow = workflow
        self.item = item
        self.step = step

    @staticmethod
    def build_spec(
        item: Group | WorkPiece,
        depth: int,
        selected: AbstractSet[str] = frozenset(),
    ) -> NodeSpec:
        if isinstance(item, Group):
            count = len(item.all_workpieces)
            detail = ngettext("{n} part", "{n} parts", count).format(n=count)
            icon = _GROUP_ICON
        else:
            detail = ""
            icon = _PART_ICON
        return NodeSpec(
            kind="target",
            uid=item.uid,
            depth=depth,
            label=item.name,
            icon=icon,
            detail=detail,
            eye=True,
            on=item.visible,
            multi_selectable=True,
            selected=item.uid in selected,
        )
