"""The row for one step of a workflow, with the parts it operates on."""

from gettext import gettext as _

from ...core.step import Step
from ...core.workpiece import WorkPiece
from .node import NodeRow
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

    SPEC_KIND = "step"
    default_expanded = True

    @classmethod
    def build_spec(cls, step: Step, depth: int, context) -> NodeSpec:
        return cls.make_spec(
            uid=step.uid,
            depth=depth,
            label=step.name,
            icon=step.ICON or _STEP_FALLBACK_ICON,
            eye=True,
            on=step.visible,
            disabled=not step.enabled,
            has_children=_has_parts(step),
            expanded=context.is_expanded(cls, step.uid),
        )

    def install_drag(self, drag) -> None:
        drag.add_assignment_target(self)
        drag.add_part_move_target(self)

    @classmethod
    def child_rows(cls, step: Step, depth: int, context):
        from .part_node import PartNode

        if not context.is_expanded(cls, step.uid):
            return []
        if not step.needs_workpieces:
            return []
        return [
            context.make(PartNode, (step, workpiece), depth)
            for workpiece in step_parts(step)
        ]

    @property
    def step(self) -> Step:
        return self.item

    def accept_workpiece(self, drag, workpiece) -> bool:
        """Adds *workpiece* to this step, honouring the step's needs."""
        step = self.item
        workflow = step.workflow
        if workflow is None or not step.needs_workpieces:
            return False
        if workpiece.uid in step.workpiece_uids:
            return False
        drag.notify(
            "workpiece_assignment_requested",
            workflow=workflow,
            step=step,
            workpiece_uid=workpiece.uid,
        )
        return True

    def menu_items(self) -> list:
        host = self._callbacks
        step = self.item
        return [
            (
                _("Disable Step") if step.enabled else _("Enable Step"),
                lambda: host.step_enabled_toggled.send(
                    host, step=step, enabled=not step.enabled
                ),
            ),
            (
                _("Step Settings…"),
                lambda: host.step_settings_requested.send(host, step=step),
            ),
            (_("Rename"), self.start_rename),
            (
                _("Delete"),
                lambda: host.step_delete_requested.send(host, step=step),
            ),
        ]

    def on_activate(self, double: bool) -> None:
        self._callbacks.step_settings_requested.send(
            self._callbacks, step=self.item
        )
