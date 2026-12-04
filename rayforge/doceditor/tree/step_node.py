"""The row for one step of a workflow, with the parts it operates on."""

from collections.abc import Set as AbstractSet
from functools import partial

from gi.repository import Gtk

from ...core.step import Step
from ...core.workpiece import WorkPiece
from .node import NodeRow, reused_row
from .part_node import PartNode
from .specs import NodeSpec

_STEP_FALLBACK_ICON = "cut-symbolic"


def step_parts(step: Step) -> list[WorkPiece]:
    """The parts the step operates on.

    A step without a workpiece list operates on no parts. Geometry-less
    steps operate on no parts either.
    """
    workflow = step.workflow
    if workflow is None or not step.needs_workpieces:
        return []
    return step.selected_workpieces(workflow.workpieces)


def _has_parts(step: Step) -> bool:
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
        self.step = step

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
            eye=True,
            on=step.visible,
            disabled=not step.enabled,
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
        reuse=None,
    ) -> list[Gtk.Widget]:
        spec = cls.build_spec(step, depth, expanded)
        rows: list[Gtk.Widget] = [
            reused_row(
                reuse,
                spec,
                cls,
                lambda: cls(step, depth, expanded, callbacks),
            )
        ]
        if step.uid not in expanded or not step.needs_workpieces:
            return rows
        workflow = step.workflow
        if workflow is None:
            return rows
        for workpiece in step_parts(step):
            part_spec = PartNode.build_spec(
                workpiece, depth + 1, selected, step
            )
            rows.append(
                reused_row(
                    reuse,
                    part_spec,
                    PartNode,
                    partial(
                        PartNode,
                        workpiece,
                        workflow,
                        depth + 1,
                        selected,
                        callbacks,
                        step=step,
                    ),
                )
            )
        return rows
