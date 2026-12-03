"""The row for one step of a workflow, with the targets it operates on."""

from collections.abc import Set as AbstractSet

from ...core.step import Step
from .node import NodeRow
from .specs import NodeSpec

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
