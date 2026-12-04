"""The row for one group of parts."""

from .node import NodeRow


class GroupNode(NodeRow):
    """The row for one group, optionally followed by what is inside it."""

    draggable = True
    movable = "group"
    hover_reporting = True
    holds = ("part", "group")

    def can_land(self, zone) -> bool:
        """A group moves within its list, or into another group."""
        if zone.into:
            return zone.parent is not None and "group" in zone.parent.holds
        if zone.before is None:
            return False
        return _owner_uid(zone.before) == _owner_uid(self)

    def on_dropped(self, drag, zone) -> bool:
        """Moves this group inside another group, or beside its siblings."""
        host = drag.host
        parent = zone.parent
        if zone.into and parent is not None:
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


def _owner_uid(row):
    """The uid of the row whose list holds *row*, if any row does."""
    parent = row.owner_row()
    return parent.spec.uid if parent is not None else None
