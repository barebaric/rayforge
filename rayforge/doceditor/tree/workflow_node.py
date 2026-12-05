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

    def on_activate(self) -> None:
        workflow = self._host.find_workflow(self.spec.uid)
        if workflow is not None:
            self._host.workflow_settings_requested.send(
                self._host, workflow=workflow
            )

    draggable = True
    movable = "workflow"
    #: A workflow owns steps, not parts. A part joins the steps, which
    #: is what assignment_target is for; it must never be reparented
    #: under the workflow itself, because nothing renders that.
    holds = ("step",)

    def accepts(self, source: NodeRow) -> bool:
        """A workflow holds its steps, and targets through them.

        A step from this same workflow is a reorder, which its own row
        handles, so accepting it here would be ambiguous. A target needs
        a step to join, so a workflow without steps takes none.
        """
        if source.movable == "step":
            return source.owner_row() is not self
        if source.movable in ("part", "group"):
            return self.assignment_target() is not None
        return super().accepts(source)

    def assignment_target(self):
        """A target dropped here joins every step of this workflow.

        A workflow with no steps has nowhere to put a target, so it
        offers no target rather than accepting a drop it cannot carry
        out.
        """
        workflow = self._host.find_workflow(self.spec.uid)
        if workflow is None or not workflow.steps:
            return None
        return workflow, None

    def can_land(self, zone) -> bool:
        """A workflow only reorders among workflows.

        The end of the list is a position too, named by the row the
        line is drawn under. Only the last row of the tree is that end:
        an append resolved anywhere else is a position in the middle of
        another workflow's block, which a workflow cannot take.
        """
        before = zone.before
        if before is None:
            return zone.tail is not None and self._is_last_row(zone.tail)
        return (
            before.movable == self.movable and before.spec.uid != self.spec.uid
        )

    def _is_last_row(self, row) -> bool:
        rows = list(self._host.rows())
        return bool(rows) and rows[-1] is row

    def on_dropped(self, drag, zone) -> bool:
        """Reorders this workflow among the workflows."""
        host = drag.host
        before = zone.before
        if before is not None and before.movable != self.movable:
            # A workflow only reorders among workflows, so a gap named
            # by a step or a part is not a position it can take.
            return False
        before_uid = None if before is None else before.spec.uid
        if before_uid == self.spec.uid:
            return False
        if before_uid is None and self._is_last_workflow():
            # Appending a workflow that is already last changes no
            # order, so it is not worth an undo step.
            return False
        host.workflow_reorder_requested.send(
            host,
            source_uid=self.spec.uid,
            before_uid=before_uid,
        )
        return True

    def _is_last_workflow(self) -> bool:
        workflow = self._host.find_workflow(self.spec.uid)
        if workflow is None or self._host.doc is None:
            return False
        workflows = self._host.doc.workflows
        return bool(workflows) and workflows[-1] is workflow
