"""The row for one step of a workflow, with the parts it operates on."""

from gettext import gettext as _

from .node import NodeRow


class StepNode(NodeRow):
    """The row for one step, shown beneath its workflow."""

    def menu_items(self):
        host = self._host
        step = host.find_step(self.spec.uid)
        if step is None:
            return []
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
        step = self._host.find_step(self.spec.uid)
        if step is not None:
            self._host.step_settings_requested.send(self._host, step=step)

    def install_drag(self, drag) -> None:
        drag.add_source(self, drag.MOVE)
        drag.add_step_target(self)
        drag.add_step_reorder_target(self)

    def accept_workpiece(self, drag, workpiece) -> bool:
        """Adds *workpiece* to this step, honouring the step's needs."""
        step = self._host.find_step(self.spec.uid)
        if step is None or not step.needs_workpieces or step.workflow is None:
            return False
        if workpiece.uid in step.workpiece_uids:
            return False
        drag.notify(
            "workpiece_assignment_requested",
            workflow=step.workflow,
            step=step,
            workpiece_uid=workpiece.uid,
        )
        return True
