"""The row for one target as it appears beneath a step."""

from gettext import gettext as _

from .node import NodeRow, lock_and_pin_menu_items


class TargetNode(NodeRow):
    """The row for one part or group under a step."""

    draggable = True
    movable = "part"
    hover_reporting = True

    def menu_items(self):
        host = self._host
        step = host.find_step(self.spec.parent_uid or "")
        target = host.find_item(self.spec.uid)
        if step is None or target is None:
            return []
        remaining = [uid for uid in step.target_uids if uid != target.uid]
        return [
            (_("Rename"), self.start_rename),
            *lock_and_pin_menu_items(host, target),
            (
                _("Remove from Step"),
                lambda: host.step_targets_changed.send(
                    host, step=step, target_uids=remaining
                ),
            ),
            (
                _("Delete"),
                lambda: host.target_delete_requested.send(host, target=target),
            ),
        ]

    def can_land(self, zone) -> bool:
        """A target goes to a step, so the zone must name one."""
        return zone.parent is not None and _step_of(zone.parent) is not None

    def on_dropped(self, drag, zone) -> bool:
        """Moves this target into the step, and before the target, it named.

        The zone's parent is the step when the drop landed among its
        targets. A drop at the top level of the section names no step,
        so there is nothing to move the target into.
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
        host.target_move_requested.send(
            host,
            target_uid=self.spec.uid,
            source_step_uid=step.uid,
            target_step_uid=target.uid,
            before_target_uid=before,
        )
        return True


def _is_no_move(step, target_uid: str, before: str | None) -> bool:
    """Whether moving *target_uid* before *before* changes nothing.

    Landing in front of itself is the same position, and so is landing
    at the end when the target is already last.
    """
    order = list(step.target_uids)
    if target_uid not in order:
        return False
    if before == target_uid:
        return True
    rest = [uid for uid in order if uid != target_uid]
    if before is None:
        index = len(rest)
    elif before in rest:
        index = rest.index(before)
    else:
        return False
    return order.index(target_uid) == index


def _step_of(row):
    """The step row *row* belongs to, if any."""
    if row.spec.kind == "step":
        return row
    return row.owner_row()
