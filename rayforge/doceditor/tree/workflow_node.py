"""The row for one workflow and its structure-specific children."""

from collections.abc import Set as AbstractSet
from gettext import gettext as _

from gi.repository import Gtk

from ...core.step import Step
from ...core.workflow import Workflow
from ...core.workflow_types import (
    PartwiseWorkflow,
    SimplePartwiseWorkflow,
    SimpleStepwiseWorkflow,
    StepwiseWorkflow,
)
from .node import NodeRow
from .specs import NodeSpec
from .step_node import StepNode
from .target_node import target_row
from .workflow_list_node import WorkflowListNode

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


def _target_rows(
    workflow: Workflow,
    uids: list[str],
    depth: int,
    selected: AbstractSet[str],
    callbacks,
    step: Step | None = None,
) -> list[Gtk.Widget]:
    """One row per target UID, skipping UIDs that no longer resolve."""
    rows: list[Gtk.Widget] = []
    for uid in uids:
        row = target_row(workflow, uid, depth, selected, callbacks, step=step)
        if row is not None:
            rows.append(row)
    return rows


class WorkflowNode(NodeRow):
    """The row for one workflow, followed by its structure's children."""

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
            icon=workflow.TYPE_ICON,
            icon_size=20,
            color=workflow.color,
            tag=workflow.TYPELABEL,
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
        """Stepwise default: steps, each followed by its targets."""
        rows: list[Gtk.Widget] = [
            cls(workflow, depth, expanded, selected, callbacks)
        ]
        if workflow.uid not in expanded:
            return rows
        for step in workflow.steps:
            rows.append(StepNode(step, depth + 1, expanded, callbacks))
            if step.uid not in expanded or not step.needs_workpieces:
                continue
            rows.extend(
                _target_rows(
                    workflow,
                    step.part_target_uids,
                    depth + 2,
                    selected,
                    callbacks,
                    step=step,
                )
            )
        return rows


class StepwiseWorkflowNode(WorkflowNode):
    """Stepwise structure: steps in order, each with its targets."""


class PartwiseWorkflowNode(WorkflowNode):
    """Partwise structure: targets in order, each with its steps."""

    @classmethod
    def build_rows(
        cls,
        workflow: PartwiseWorkflow,
        depth: int,
        expanded: AbstractSet[str],
        selected: AbstractSet[str],
        callbacks,
    ) -> list[Gtk.Widget]:
        rows: list[Gtk.Widget] = [
            cls(workflow, depth, expanded, selected, callbacks)
        ]
        if workflow.uid not in expanded:
            return rows
        for target_uid in workflow.target_uids:
            rows.extend(
                _target_rows(
                    workflow, [target_uid], depth + 1, selected, callbacks
                )
            )
            for step in workflow.steps_for_target(target_uid):
                rows.append(
                    StepNode(
                        step,
                        depth + 2,
                        expanded,
                        callbacks,
                        show_parts=False,
                    )
                )
        return rows


class SimpleStepwiseWorkflowNode(WorkflowNode):
    """Simple stepwise structure: shared steps, shared targets."""

    @classmethod
    def build_rows(
        cls,
        workflow: SimpleStepwiseWorkflow,
        depth: int,
        expanded: AbstractSet[str],
        selected: AbstractSet[str],
        callbacks,
    ) -> list[Gtk.Widget]:
        rows: list[Gtk.Widget] = [
            cls(workflow, depth, expanded, selected, callbacks)
        ]
        if workflow.uid not in expanded:
            return rows
        rows.append(
            WorkflowListNode(
                workflow, "steps", _("Steps"), depth + 1, callbacks
            )
        )
        for step in workflow.steps:
            rows.append(
                StepNode(
                    step,
                    depth + 2,
                    expanded,
                    callbacks,
                    show_parts=False,
                )
            )
        rows.append(
            WorkflowListNode(
                workflow, "parts", _("Parts"), depth + 1, callbacks
            )
        )
        rows.extend(
            _target_rows(
                workflow, workflow.target_uids, depth + 2, selected, callbacks
            )
        )
        return rows


class SimplePartwiseWorkflowNode(WorkflowNode):
    """Simple partwise structure: shared targets, shared steps."""

    @classmethod
    def build_rows(
        cls,
        workflow: SimplePartwiseWorkflow,
        depth: int,
        expanded: AbstractSet[str],
        selected: AbstractSet[str],
        callbacks,
    ) -> list[Gtk.Widget]:
        rows: list[Gtk.Widget] = [
            cls(workflow, depth, expanded, selected, callbacks)
        ]
        if workflow.uid not in expanded:
            return rows
        rows.append(
            WorkflowListNode(
                workflow, "parts", _("Parts"), depth + 1, callbacks
            )
        )
        rows.extend(
            _target_rows(
                workflow, workflow.target_uids, depth + 2, selected, callbacks
            )
        )
        rows.append(
            WorkflowListNode(
                workflow, "steps", _("Steps"), depth + 1, callbacks
            )
        )
        for step in workflow.steps:
            rows.append(
                StepNode(
                    step,
                    depth + 2,
                    expanded,
                    callbacks,
                    show_parts=False,
                )
            )
        return rows


_WORKFLOW_NODE_CLASSES = {
    StepwiseWorkflow: StepwiseWorkflowNode,
    PartwiseWorkflow: PartwiseWorkflowNode,
    SimpleStepwiseWorkflow: SimpleStepwiseWorkflowNode,
    SimplePartwiseWorkflow: SimplePartwiseWorkflowNode,
}


def workflow_node_for(workflow: Workflow) -> type[WorkflowNode]:
    """The node class that renders *workflow*'s structure."""
    return _WORKFLOW_NODE_CLASSES.get(type(workflow), WorkflowNode)
