"""The row for one workpiece, with the features detected in it."""

from .node import NodeRow


class WorkPieceNode(NodeRow):
    """The row for one part, optionally followed by its features."""

    draggable = True
    movable = "part"

    #: A part holds no rows, so it never takes a drop. Dropping one part
    #: on another is a reorder, which the zone alone expresses.

    def can_land(self, zone) -> bool:
        """Where a part can go: into a container, or among siblings.

        A position inside a group's child list is a move into that
        group, so the group is what has to accept it, not the part's
        current owner.
        """
        if zone.into:
            parent = zone.parent
            if parent is None:
                return False
            if parent.assignment_target() is not None:
                _workflow, step = parent.assignment_target()
                return not (
                    step is not None and self.spec.uid in step.workpiece_uids
                )
            return _reparents(parent)
        if zone.before is None:
            return zone.parent is not None and _reparents(zone.parent)
        return _list_owner(zone) in (None, _owner_of(self)) or _holds_parts(
            zone
        )

    def on_dropped(self, drag, zone) -> bool:
        """Gives this part to a step, or moves it inside a group.

        A part is never reparented under anything but a group. A step
        takes it by assignment, which edits the step's list, and a
        workflow only through its steps.
        """
        host = drag.host
        parent = zone.parent
        if zone.into and parent is not None:
            if parent.assignment_target() is not None:
                return self._assign(host, parent)
            if _reparents(parent):
                return self._reparent(host, parent, None)
            return False
        if zone.before is None:
            if parent is None or not _reparents(parent):
                return False
            return self._reparent(host, parent, None)
        if _holds_parts(zone):
            return self._reparent(host, zone.parent, zone.before)
        return self._reorder(host, zone.before)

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
        if _owner_of(self) != _owner_of(before):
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


def _list_owner(zone):
    """The uid of the list a zone's position belongs to, if a row names it."""
    return _owner_of(zone.before) if zone.before is not None else None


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
