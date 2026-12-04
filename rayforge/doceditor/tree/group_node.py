"""The row for one group of parts."""

from .node import NodeRow


class GroupNode(NodeRow):
    """The row for one group, optionally followed by what is inside it."""

    draggable = True
    movable = "group"
    hover_reporting = True
    holds = ("part", "group")

    def can_land(self, zone) -> bool:
        """A group moves within its list, or into another group.

        A group never lands in itself or in one of its own descendants,
        because that would take it out of the document and hang it
        below itself. Between the children of a group the drop is a
        positioned move into that group, so the list is asked rather
        than compared against where the group already lives.
        """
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
        document's own list, which takes groups as well.
        """
        kind = self.movable
        if kind is None or not row.holds_kind(kind):
            return False
        owner = row.list_owner()
        if owner is None:
            return True
        if owner.spec.kind == "section":
            return True
        return not self._is_own_subtree(owner)

    def on_dropped(self, drag, zone) -> bool:
        """Moves this group inside another group, or beside its siblings."""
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
        if resolved is None or resolved.spec.kind == "section":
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
