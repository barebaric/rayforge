"""The row for one group of parts."""

from gettext import gettext as _

from .node import NodeRow, lock_and_pin_menu_items


class GroupNode(NodeRow):
    """The row for one group, optionally followed by what is inside it."""

    draggable = True
    movable = "group"
    hover_reporting = True
    holds = ("part", "group")

    def menu_items(self):
        host = self._host
        item = host.find_item(self.spec.uid)
        if item is None:
            return [(_("Rename"), self.start_rename)]
        return [
            (_("Rename"), self.start_rename),
            *lock_and_pin_menu_items(host, item),
        ]

    def can_land(self, zone) -> bool:
        """A group moves within its list, into a group, or onto a step.

        A group never lands in itself or in one of its own descendants,
        because that would take it out of the document and hang it
        below itself. Between the children of a group the drop is a
        positioned move into that group, so the list is asked rather
        than compared against where the group already lives. A drop
        among a step's targets is an assignment at that position, and
        it lands wherever the step does not already target this group.
        """
        assigned = _assigning_row(zone)
        if assigned is not None:
            row, _before = assigned
            return self.spec.uid not in _assigned_uids(self, row)
        if zone.into:
            parent = zone.parent
            if parent is None or "group" not in parent.holds:
                return False
            return not self._is_own_subtree(parent)
        if zone.before is None:
            if zone.tail is None:
                return False
            return self._may_join(zone.tail, zone.parent)
        return self._may_join(zone.before, zone.parent)

    def _may_join(self, row: NodeRow, parent) -> bool:
        """Whether the list at *row*'s position can take this group.

        A position inside a group is a move into it, so that group has
        to accept the drop. The top level of the Parts section is the
        document's own list, which takes groups as well. A position
        among a step's targets is an assignment rather than a move, so
        it is not a place to insert a group.
        """
        kind = self.movable
        if kind is None or not row.holds_kind(kind):
            return False
        owner = row.list_owner()
        if owner is None:
            return True
        if owner.spec.section is not None:
            return True
        if _assigns_group(owner):
            return False
        return not self._is_own_subtree(owner)

    def on_dropped(self, drag, zone) -> bool:
        """Moves this group inside another group, or assigns it to a step.

        A drop onto a step or a workflow is an assignment rather than a
        move, so the group keeps its place in the Parts section and the
        target joins what the drop named. A drop among a step's targets
        names the position it joins at, so the group is inserted there
        rather than appended.
        """
        assigned = _assigning_row(zone)
        if assigned is not None:
            row, before = assigned
            return self._assign(drag, row, before)
        return self._move(drag, zone)

    def _assign(self, drag, row, before: str | None = None) -> bool:
        """Adds this group to the step or workflow *row* names.

        ``before`` is the target the group joins in front of, or None
        to append. Only a step can honour it: a workflow hands the
        target to every step, each of which has its own list.
        """
        host = drag.host
        if row.spec.kind == "workflow":
            workflow = host.find_workflow(row.spec.uid)
            step = None
        else:
            step = host.find_step(row.spec.uid)
            workflow = step.workflow if step is not None else None
        if workflow is None:
            return False
        uids = (
            step.target_uids
            if step is not None
            else [uid for s in workflow.steps for uid in s.target_uids]
        )
        if self.spec.uid in uids:
            return False
        host.target_assignment_requested.send(
            host,
            workflow=workflow,
            step=step,
            target_uid=self.spec.uid,
            before_target_uid=before if step is not None else None,
        )
        return True

    def _move(self, drag, zone) -> bool:
        """Moves this group to the position the zone names."""
        host = drag.host
        parent = zone.parent
        if zone.into and parent is not None:
            if self._is_own_subtree(parent):
                return False
            if parent.spec.uid == _owner_uid(self):
                return False
            host.content_reorder_requested.send(
                host,
                source_uid=self.spec.uid,
                before_uid=None,
                parent_uid=parent.spec.uid,
            )
            return True
        before = zone.before
        if before is not None and before.spec.uid == self.spec.uid:
            return False
        if before is not None and not self._may_join(before, parent):
            return False
        target_parent = self._target_parent(zone, before)
        if target_parent is not None and self._is_own_subtree(target_parent):
            return False
        if (
            target_parent is None
            and before is None
            and self._is_own_list(zone)
        ):
            # Nothing is named to land in front of, so the drop appends;
            # a group already last in this list would not move.
            return False
        payload = {
            "source_uid": self.spec.uid,
            "before_uid": None if before is None else before.spec.uid,
        }
        parent_uid = self._parent_uid(target_parent)
        if parent_uid is not None:
            # Omitted rather than sent as None: a reorder that changes
            # no parent says nothing about one.
            payload["parent_uid"] = parent_uid
        host.content_reorder_requested.send(host, **payload)
        return True

    def _parent_uid(self, target_parent: NodeRow | None) -> str | None:
        """The parent a request names, or None when it changes nothing.

        A move inside the group it already sits in is a plain reorder,
        so no parent is named. Leaving for the top level is named by the
        section, because no row stands for the document.
        """
        if target_parent is not None:
            if target_parent.spec.uid == _owner_uid(self):
                # Already in this list, so only the position changes.
                return None
            return target_parent.spec.uid
        if _owner_uid(self) is None:
            # Already at the top level, so only the position changes.
            return None
        section = self.section_row()
        return section.spec.uid if section is not None else None

    def _is_own_list(self, zone) -> bool:
        """Whether the zone's list is the one this group already lives in."""
        anchor = zone.tail
        if anchor is None:
            return False
        owner = anchor.list_owner()
        if owner is None:
            return _owner_uid(self) is None
        return owner.spec.uid == _owner_uid(self)

    def _target_parent(self, zone, before) -> NodeRow | None:
        """The row whose list accepts this group, or None for the root.

        The zone's parent is the group the position belongs to, and it
        is what a positioned move into that group edits. Only at the top
        level of a section is there no parent row, which is the root.
        """
        owner = zone.parent
        if owner is not None:
            return owner
        anchor = before if before is not None else zone.tail
        if anchor is None:
            return None
        resolved = anchor.list_owner()
        if resolved is None or resolved.spec.section is not None:
            return None
        return resolved

    def _is_own_subtree(self, row: NodeRow) -> bool:
        """Whether *row* is this group, or a group nested inside it."""
        group = self._host.find_item(self.spec.uid)
        target = self._host.find_item(row.spec.uid)
        if group is None or target is None:
            return True
        ancestor = target
        while ancestor is not None:
            if ancestor is group:
                return True
            ancestor = ancestor.parent
        return False


def _owner_uid(row):
    """The uid of the row whose list holds *row*, if any row does."""
    parent = row.owner_row()
    return parent.spec.uid if parent is not None else None


def _assigns_group(row) -> bool:
    """Whether dropping a group into *row* assigns it as a target.

    A step and a workflow take a group as one assignment: the step
    gains the group as a target of its own, and the workflow hands it
    to every step. A group dropped into another group is a reparent,
    which moves the item itself rather than naming it as a target.
    """
    return row is not None and row.spec.kind in ("step", "workflow")


def _assigning_row(zone) -> tuple[NodeRow, str | None] | None:
    """The row a group drop assigns to and the target it lands before.

    A step holds uids rather than children, so it has no list a group
    could be moved into: every position inside one is an assignment at
    that position, which is why this looks through the zone rather than
    only at a drop onto the row itself. A workflow holds its steps, so
    a group dropped *onto* it is an assignment, while a position among
    its steps says nothing about the group and carries no anchor.
    """
    if zone.into:
        if _assigns_group(zone.parent):
            return zone.parent, None
        return None
    anchor = zone.before if zone.before is not None else zone.tail
    if anchor is None:
        return None
    owner = anchor.list_owner()
    if owner is None or not _assigns_group(owner):
        return None
    if owner.spec.kind != "step":
        return None
    before = zone.before.spec.uid if zone.before is not None else None
    return owner, before


def _assigned_uids(row, target_row) -> list[str]:
    """The target uids the step or workflow *target_row* names."""
    host = row._host
    if target_row.spec.kind == "workflow":
        workflow = host.find_workflow(target_row.spec.uid)
        if workflow is None:
            return []
        return list(workflow.target_uids)
    step = host.find_step(target_row.spec.uid)
    return list(step.target_uids) if step is not None else []
