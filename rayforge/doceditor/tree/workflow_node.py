"""The row for one workflow with the steps it operates on."""

from gettext import gettext as _

from ...core.step import Step
from ...core.workflow import Workflow
from .node import NodeRow
from .specs import NodeSpec
from .step_node import StepNode

_MAX_SUBTITLE_STEPS = 3


def _step_label(step: Step) -> str:
    """The step name plus its short operation mode, when it has one."""
    mode = step.get_operation_mode_short()
    if not mode:
        return step.name
    return _("{name} ({mode})").format(name=step.name, mode=mode)


def _steps_subtitle(workflow: Workflow) -> str:
    """A short summary of the workflow's enabled steps."""
    if not workflow.steps:
        return _("No steps")
    steps = [step for step in workflow.steps if step.enabled]
    if not steps:
        return _("No enabled steps")
    labels = [_step_label(step) for step in steps]
    if len(labels) <= _MAX_SUBTITLE_STEPS:
        return ", ".join(labels)
    shown = ", ".join(labels[:_MAX_SUBTITLE_STEPS])
    return _("{steps}, … [{n} more]").format(
        steps=shown, n=len(labels) - _MAX_SUBTITLE_STEPS
    )


class WorkflowNode(NodeRow):
    """The row for one workflow, optionally followed by its steps."""

    SPEC_KIND = "workflow"
    default_expanded = True
    css_class = "rf-workflow-row"

    @classmethod
    def build_spec(cls, workflow: Workflow, depth: int, context) -> NodeSpec:
        return cls.make_spec(
            uid=workflow.uid,
            depth=depth,
            label=workflow.name,
            color=workflow.color,
            subtitle=_steps_subtitle(workflow),
            eye=True,
            on=workflow.visible,
            disabled=not workflow.enabled,
            selected=workflow.uid in context.selected,
            has_children=bool(workflow.steps),
            expanded=context.is_expanded(cls, workflow.uid),
        )

    def install_drag(self, drag) -> None:
        drag.add_source(self, drag.MOVE)
        drag.add_workflow_target(self)
        drag.add_assignment_target(self)

    @classmethod
    def child_rows(cls, workflow: Workflow, depth: int, context):
        if not context.is_expanded(cls, workflow.uid):
            return []
        return context.extend(StepNode, workflow.steps, depth)

    @property
    def workflow(self) -> Workflow:
        return self.item

    @property
    def drag_payload(self) -> Workflow:
        """Dragging a workflow row carries the workflow."""
        return self.workflow

    def accept_workpiece(self, drag, workpiece) -> bool:
        """Adds *workpiece* to every step of this workflow."""
        targets = [
            step
            for step in self.item.steps
            if step.needs_workpieces
            and workpiece.uid not in step.workpiece_uids
        ]
        if not targets:
            return False
        drag.notify(
            "workpiece_assignment_requested",
            workflow=self.item,
            step=None,
            workpiece_uid=workpiece.uid,
        )
        return True

    def menu_items(self) -> list:
        host = self._callbacks
        workflow = self.item
        return [
            (
                _("Workflow Settings…"),
                lambda: host.workflow_settings_requested.send(
                    host, workflow=workflow
                ),
            ),
            (
                _("Disable Workflow")
                if workflow.enabled
                else _("Enable Workflow"),
                lambda: host.workflow_enabled_toggled.send(
                    host, workflow=workflow, enabled=not workflow.enabled
                ),
            ),
            (_("Rename"), self.start_rename),
            (
                _("Delete"),
                lambda: host.workflow_delete_requested.send(
                    host, workflow=workflow
                ),
            ),
        ]

    def on_activate(self, double: bool) -> None:
        self._callbacks.workflow_settings_requested.send(
            self._callbacks, workflow=self.item
        )
