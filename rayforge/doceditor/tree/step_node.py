"""The row for one step of a workflow, with the parts it operates on."""

from collections.abc import Set as AbstractSet

from gi.repository import Gtk

from ...core.step import Step
from ...core.workpiece import WorkPiece
from .node import NodeRow
from .specs import NodeSpec

_STEP_FALLBACK_ICON = "cut-symbolic"


def step_parts(step: Step) -> list[WorkPiece]:
    """The parts the step operates on individually.

    A step without a workpiece filter applies to all of its workflow's
    parts; the caller represents that with a single "All parts" row
    instead of listing them. Geometry-less steps operate on no parts.
    """
    workflow = step.workflow
    if workflow is None or not step.needs_workpieces:
        return []
    if not step.workpiece_uids:
        return []
    return step.selected_workpieces(workflow.workpieces)


def _has_parts(step: Step) -> bool:
    workflow = step.workflow
    if workflow is None or not step.needs_workpieces:
        return False
    if not step.workpiece_uids:
        return bool(workflow.workpieces)
    return bool(step_parts(step))


class StepNode(NodeRow):
    """The row for one step, shown beneath its workflow."""

    def __init__(
        self,
        step: Step,
        depth: int = 1,
        expanded: AbstractSet[str] = frozenset(),
        callbacks=None,
    ):
        super().__init__(self.build_spec(step, depth, expanded), callbacks)

    @staticmethod
    def build_spec(
        step: Step,
        depth: int = 1,
        expanded: AbstractSet[str] = frozenset(),
    ) -> NodeSpec:
        return NodeSpec(
            kind="step",
            uid=step.uid,
            depth=depth,
            label=step.name,
            icon=step.ICON or _STEP_FALLBACK_ICON,
            on=step.visible,
            has_children=_has_parts(step),
            expanded=step.uid in expanded,
        )

    @classmethod
    def build_rows(
        cls,
        step: Step,
        depth: int,
        expanded: AbstractSet[str],
        selected: AbstractSet[str],
        callbacks,
    ) -> list[Gtk.Widget]:
        from .part_node import AllPartsNode, PartNode

        rows: list[Gtk.Widget] = [cls(step, depth, expanded, callbacks)]
        if step.uid not in expanded or not step.needs_workpieces:
            return rows
        workflow = step.workflow
        if workflow is None:
            return rows
        if not step.workpiece_uids:
            if workflow.workpieces:
                rows.append(AllPartsNode(step, depth + 1, callbacks))
            return rows
        for workpiece in step_parts(step):
            rows.append(
                PartNode(
                    workpiece,
                    workflow,
                    depth + 1,
                    selected,
                    callbacks,
                )
            )
        return rows
