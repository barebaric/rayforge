"""The row for one workpiece, with the features detected in it."""

from .node import NodeRow


class WorkPieceNode(NodeRow):
    """The row for one part, optionally followed by its features."""

    draggable = True
    movable = "part"

    #: A part holds no rows, so it never takes a drop. Dropping one part
    #: on another is a reorder, which the zone alone expresses.

    def can_land(self, zone) -> bool:
        """Where a part can go: into a step's list, or among siblings.

        A position inside a group's child list is a move into that
        group, so the group is what has to accept it, not the part's
        current owner.
        """
        parent = zone.parent
        if zone.into:
            if parent is None:
                return False
            if parent.assignment_target() is not None:
                _workflow, step = parent.assignment_target()
                return not (
                    step is not None and self.spec.uid in step.workpiece_uids
                )
            return _reparents(parent)
        if zone.before is None:
            if _step_target(parent) is not None:
                return True
            return parent is not None and _reparents(parent)
        if _holds_parts(zone):
            return True
        return zone.before.list_key() == self.list_key()

    def on_dropped(self, drag, zone) -> bool:
        """Gives this part a position in a step, or moves it in a group.

        A step keeps an ordered list of uids rather than children, so a
        positioned drop into one is a change to that list, which is the
        request a part row under a step sends too. A group owns its
        children, so a drop into one is a reparent.
        """
        host = drag.host
        parent = zone.parent
        before = zone.before
        if zone.into and parent is not None:
            if parent.assignment_target() is not None:
                return self._assign(host, parent)
            if _reparents(parent):
                return self._reparent(host, parent, None)
            return False
        if before is None:
            step = _step_target(parent)
            if step is not None:
                return self._place_in_step(host, step, None)
            if parent is None or not _reparents(parent):
                return False
            return self._reparent(host, parent, None)
        if _holds_parts(zone):
            step = _step_target(before.owner_row())
            if step is not None:
                return self._place_in_step(host, step, before)
            return self._reparent(host, parent, before)
        return self._reorder(host, before)

    def _place_in_step(self, host, step, before) -> bool:
        """Puts this part at a position in *step*'s part list.

        A part that already runs in the step is a reorder of the same
        list, which the request expresses by naming the step as both
        ends; a part from anywhere else joins the list at that index.
        """
        source_uid = step.uid if self.spec.uid in step.workpiece_uids else None
        host.part_move_requested.send(
            host,
            workpiece_uid=self.spec.uid,
            source_step_uid=source_uid,
            target_step_uid=step.uid,
            before_workpiece_uid=(None if before is None else before.spec.uid),
        )
        return True

    def _assign(self, host, row) -> bool:
        """Gives this part to *row*, if it takes parts.

        A part already in the target step has nowhere to go, so the drop
        is refused rather than reported as done.
        """
        target = row.assignment_target()
        if target is None:
            return False
        workflow, step = target
        existing = step.workpiece_uids if step is not None else None
        if existing is not None and self.spec.uid in existing:
            return False
        host.workpiece_assignment_requested.send(
            host,
            workflow=workflow,
            step=step,
            workpiece_uid=self.spec.uid,
        )
        return True

    def _reorder(self, host, before) -> bool:
        """Moves this part in front of *before*, if they share a list."""
        if before.spec.uid == self.spec.uid:
            return False
        if before.list_key() != self.list_key():
            return False
        host.content_reorder_requested.send(
            host,
            source_uid=self.spec.uid,
            before_uid=before.spec.uid,
        )
        return True

    def _reparent(self, host, parent, before) -> bool:
        """Moves this part into *parent*, in front of *before* if given."""
        if parent.spec.uid == _owner_of(self):
            return False
        host.content_reorder_requested.send(
            host,
            source_uid=self.spec.uid,
            before_uid=None if before is None else before.spec.uid,
            parent_uid=parent.spec.uid,
        )
        return True


def _owner_of(row):
    """The uid of the row whose list holds *row*, if any row does."""
    parent = row.owner_row()
    return parent.spec.uid if parent is not None else None


def _reparents(row) -> bool:
    """Whether a part dropped into *row* becomes its child.

    Only a group holds parts as children. Everything else that takes a
    part stores it in a list of its own, or not at all, so reparenting
    there would put the part where nothing displays it.
    """
    return row.movable == "group"


def _holds_parts(zone) -> bool:
    """Whether the zone is a position inside a list that takes parts."""
    owner = zone.before.owner_row() if zone.before is not None else None
    return owner is not None and "part" in owner.holds


def _step_target(row):
    """The step a drop into *row* places a part in, if a step takes it.

    A step and a workflow both name an assignment target, but only a
    step keeps an ordered part list of its own. A workflow's target
    stands for its steps, which a positioned drop cannot address.
    """
    if row is None:
        return None
    target = row.assignment_target()
    if target is None:
        return None
    _workflow, step = target
    return step
