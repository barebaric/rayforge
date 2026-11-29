"""The row for one workflow with the parts it operates on."""

from collections.abc import Set as AbstractSet
from gettext import gettext as _

from gi.repository import Gtk

from ...core.step import Step
from ...core.workflow import Workflow
from .node import NodeRow
from .specs import NodeSpec

_MAX_SUBTITLE_STEPS = 3


def _step_label(step: Step) -> str:
    """The step name plus its short operation mode, when it has one."""
    mode = step.get_operation_mode_short()
    if not mode:
        return step.name
    return _("{name} ({mode})").format(name=step.name, mode=mode)


def _steps_subtitle(workflow: Workflow) -> str:
    """A short summary of the workflow's visible steps."""
    if not workflow.steps:
        return _("No steps")
    steps = [step for step in workflow.steps if step.visible]
    if not steps:
        return _("No visible steps")
    labels = [_step_label(step) for step in steps]
    if len(labels) <= _MAX_SUBTITLE_STEPS:
        return ", ".join(labels)
    shown = ", ".join(labels[:_MAX_SUBTITLE_STEPS])
    return _("{steps}, … [{n} more]").format(
        steps=shown, n=len(labels) - _MAX_SUBTITLE_STEPS
    )


class WorkflowNode(NodeRow):
    """The row for one workflow, optionally followed by its steps."""

    def __init__(
        self,
        workflow: Workflow,
        depth: int = 1,
        expanded: AbstractSet[str] = frozenset(),
        selected: AbstractSet[str] = frozenset(),
        callbacks=None,
    ):
        super().__init__(
            self.build_spec(workflow, depth, expanded, selected), callbacks
        )

    @staticmethod
    def build_spec(
        workflow: Workflow,
        depth: int = 1,
        expanded: AbstractSet[str] = frozenset(),
        selected: AbstractSet[str] = frozenset(),
    ) -> NodeSpec:
        return NodeSpec(
            kind="workflow",
            uid=workflow.uid,
            depth=depth,
            label=workflow.name,
            color=workflow.color,
            subtitle=_steps_subtitle(workflow),
            eye=True,
            on=workflow.visible,
            disabled=not workflow.enabled,
            selected=workflow.uid in selected,
            has_children=bool(workflow.steps),
            expanded=workflow.uid in expanded,
        )

    @classmethod
    def build_rows(
        cls,
        workflow: Workflow,
        depth: int,
        expanded: AbstractSet[str],
        selected: AbstractSet[str],
        callbacks,
    ) -> list[Gtk.Widget]:
        from .step_node import StepNode

        rows: list[Gtk.Widget] = [
            cls(workflow, depth, expanded, selected, callbacks)
        ]
        if workflow.uid not in expanded:
            return rows
        for step in workflow.steps:
            rows.extend(
                StepNode.build_rows(
                    step,
                    depth + 1,
                    expanded,
                    selected,
                    callbacks,
                )
            )
        return rows
