"""The row for one step of a workflow, with the targets it operates on."""

from collections.abc import Set as AbstractSet

from gi.repository import Gtk

from ...core.step import Step
from .node import NodeRow
from .specs import NodeSpec
from .target_node import target_row

_STEP_FALLBACK_ICON = "cut-symbolic"


class StepNode(NodeRow):
    """The row for one step, shown beneath its workflow."""

    def __init__(
        self,
        step: Step,
        depth: int = 1,
        expanded: AbstractSet[str] = frozenset(),
        callbacks=None,
        *,
        show_parts: bool = True,
    ):
        super().__init__(
            self.build_spec(step, depth, expanded, show_parts), callbacks
        )
        self.step = step

    @staticmethod
    def build_spec(
        step: Step,
        depth: int = 1,
        expanded: AbstractSet[str] = frozenset(),
        show_parts: bool = True,
    ) -> NodeSpec:
        """The step's row spec.

        *show_parts* is false where the step's parts are represented by
        a parent row already, as in partwise workflows where the step
        runs for exactly one target.
        """
        return NodeSpec(
            kind="step",
            uid=step.uid,
            depth=depth,
            label=step.name,
            icon=step.ICON or _STEP_FALLBACK_ICON,
            on=step.visible,
            has_children=(
                show_parts
                and step.needs_workpieces
                and bool(step.part_target_uids)
            ),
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
        rows: list[Gtk.Widget] = [cls(step, depth, expanded, callbacks)]
        has_parts = step.needs_workpieces and bool(step.part_target_uids)
        if step.uid not in expanded or not has_parts:
            return rows
        workflow = step.workflow
        if workflow is None:
            return rows
        for uid in step.part_target_uids:
            row = target_row(
                workflow, uid, depth + 1, selected, callbacks, step=step
            )
            if row is not None:
                rows.append(row)
        return rows
