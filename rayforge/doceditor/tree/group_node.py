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
        below itself.
        """
        if zone.into:
            parent = zone.parent
            if parent is None or "group" not in parent.holds:
                return False
            return not self._is_own_subtree(parent)
        if zone.before is None:
            return False
        return _owner_uid(zone.before) == _owner_uid(self)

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
        if before is None or before.spec.uid == self.spec.uid:
            return False
        if _owner_uid(before) != _owner_uid(self):
            return False
        host.content_reorder_requested.send(
            host,
            source_uid=self.spec.uid,
            before_uid=before.spec.uid,
        )
        return True

    def _is_own_subtree(self, row) -> bool:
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
