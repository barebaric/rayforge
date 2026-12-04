"""The row for one part as it appears beneath a step."""

from gettext import gettext as _

from .node import NodeRow


class PartNode(NodeRow):
    """The row for one part under a step."""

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

    def install_drag(self, drag) -> None:
        drag.add_source(self, drag.MOVE)
        drag.add_part_reorder_target(self)
