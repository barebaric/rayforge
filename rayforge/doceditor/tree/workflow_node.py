"""The row for one workflow with the steps it operates on."""

from gettext import gettext as _

from .node import NodeRow


class WorkflowNode(NodeRow):
    """The row for one workflow, optionally followed by its steps."""

    css_class = "rf-workflow-row"

    def menu_items(self):
        host = self._host
        workflow = host.find_workflow(self.spec.uid)
        if workflow is None:
            return []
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
        workflow = self._host.find_workflow(self.spec.uid)
        if workflow is not None:
            self._host.workflow_settings_requested.send(
                self._host, workflow=workflow
            )

    def install_drag(self, drag) -> None:
        drag.add_source(self, drag.MOVE)
        drag.add_workflow_target(self)
        drag.add_assignment_target(self)

    def accept_workpiece(self, drag, workpiece) -> bool:
        """Adds *workpiece* to every step of this workflow that lacks it."""
        workflow = self._host.find_workflow(self.spec.uid)
        if workflow is None:
            return False
        targets = [
            step
            for step in workflow.steps
            if step.needs_workpieces
            and workpiece.uid not in step.workpiece_uids
        ]
        if not targets:
            return False
        drag.notify(
            "workpiece_assignment_requested",
            workflow=workflow,
            step=None,
            workpiece_uid=workpiece.uid,
        )
        return True
