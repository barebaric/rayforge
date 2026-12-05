"""The row for one step of a workflow, with the targets it operates on."""

from gettext import gettext as _

from .node import NodeRow


class StepNode(NodeRow):
    """The row for one step, shown beneath its workflow."""

    draggable = True
    movable = "step"
    #: A step holds the targets it operates on, so it takes a part or a
    #: group of parts.
    holds = ("part", "group")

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

    def on_activate(self) -> None:
        step = self._host.find_step(self.spec.uid)
        if step is not None:
            self._host.step_settings_requested.send(self._host, step=step)

    def owner_row(self):
        """The workflow row this step sits in."""
        return self._host.find_row(self.spec.parent_uid or "")

    def accepts(self, source: NodeRow) -> bool:
        """A step holds targets, and only when it has a workflow to edit.

        A step dropped on a step belongs to the workflow around it, so
        that case goes to the owner rather than being accepted here.
        """
        if source.movable == "step":
            return False
        step = self._host.find_step(self.spec.uid)
        if step is None or step.workflow is None:
            return False
        return super().accepts(source)

    def assignment_target(self):
        """The workflow and step a part dropped here joins."""
        step = self._host.find_step(self.spec.uid)
        if step is None:
            return None
        return step.workflow, step

    def can_land(self, zone) -> bool:
        """A step goes into a workflow, so the zone must name one.

        A zone formed by another row's list is not a place a step can
        go, so no marker is drawn there.
        """
        return _workflow_for(self._host, zone) is not None

    def on_dropped(self, drag, zone) -> bool:
        """Reorders this step, or moves it into the workflow it named.

        The zone names the workflow directly when it holds the drop; at
        a position among steps it names the row to land before, and the
        workflow is the one that row belongs to. A position that names
        something other than a step has no step to land in front of, so
        the step is appended rather than refused: the marker showed the
        end of the list.
        """
        host = drag.host
        workflow = _workflow_for(host, zone)
        if workflow is None:
            return False
        before = zone.before
        before_uid = (
            before.spec.uid
            if before is not None and before.movable == "step"
            else None
        )
        host.step_move_requested.send(
            host,
            step_uid=self.spec.uid,
            target_workflow_uid=workflow.uid,
            before_step_uid=before_uid,
        )
        return True


def _workflow_for(host, zone):
    """The workflow a step drop joins.

    The zone either names a workflow to join or a step to land before;
    in both cases the answer is the workflow that row belongs to.
    """
    for row in (zone.before, zone.parent):
        if row is None:
            continue
        owner = row.owner_row()
        if (
            owner is not None
            and host.find_workflow(owner.spec.uid) is not None
        ):
            return host.find_workflow(owner.spec.uid)
        workflow = host.find_workflow(row.spec.uid)
        if workflow is not None:
            return workflow
    return None
