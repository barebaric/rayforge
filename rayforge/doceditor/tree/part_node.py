"""The row for one part as it appears beneath a step."""

from gettext import gettext as _

from .node import NodeRow


class PartNode(NodeRow):
    """The row for one part under a step."""

    draggable = True
    movable = "part"

    def menu_items(self):
        host = self._host
        step = host.find_step(self.spec.parent_uid or "")
        workpiece = host.find_workpiece(self.spec.uid)
        if step is None or workpiece is None:
            return []
        remaining = [
            uid for uid in step.workpiece_uids if uid != workpiece.uid
        ]
        return [
            (_("Rename"), self.start_rename),
            (
                _("Remove from Step"),
                lambda: host.step_parts_changed.send(
                    host, step=step, workpiece_uids=remaining
                ),
            ),
            (
                _("Delete"),
                lambda: host.part_delete_requested.send(
                    host, workpiece=workpiece
                ),
            ),
        ]

    def can_land(self, zone) -> bool:
        """A part goes to a step, so the zone must name one."""
        return zone.parent is not None and _step_of(zone.parent) is not None

    def on_dropped(self, drag, zone) -> bool:
        """Moves this part into the step, and before the part, it named.

        The zone's parent is the step when the drop landed among its
        parts. A drop at the top level of the section names no step, so
        there is nothing to move the part into.
        """
        host = drag.host
        step = host.find_step(self.spec.parent_uid or "")
        if zone.parent is None or step is None:
            return False
        target = host.find_step(zone.parent.spec.uid)
        if target is None:
            return False
        before = zone.before.spec.uid if zone.before is not None else None
        if target is step and _is_no_move(step, self.spec.uid, before):
            return False
        host.part_move_requested.send(
            host,
            workpiece_uid=self.spec.uid,
            source_step_uid=step.uid,
            target_step_uid=target.uid,
            before_workpiece_uid=before,
        )
        return True


def _is_no_move(step, workpiece_uid: str, before: str | None) -> bool:
    """Whether moving *workpiece_uid* before *before* changes nothing.

    Landing in front of itself is the same position, and so is landing
    at the end when the part is already last.
    """
    order = list(step.workpiece_uids)
    if workpiece_uid not in order:
        return False
    if before == workpiece_uid:
        return True
    rest = [uid for uid in order if uid != workpiece_uid]
    if before is None:
        index = len(rest)
    elif before in rest:
        index = rest.index(before)
    else:
        return False
    return order.index(workpiece_uid) == index


def _step_of(row):
    """The step row *row* belongs to, if any."""
    if row.spec.kind == "step":
        return row
    return row.owner_row()
