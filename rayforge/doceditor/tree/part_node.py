"""The row for one part as it appears beneath a step."""

from gettext import gettext as _

from ...core.step import Step
from ...core.workflow import Workflow
from ...core.workpiece import WorkPiece
from .node import NodeRow
from .specs import NodeSpec

_PART_ICON = "model-symbolic"


class PartNode(NodeRow):
    """The row for one part under a step."""

    SPEC_KIND = "part"
    multi_selectable = True

    def __init__(self, part, callbacks=None, context=None, depth=0):
        super().__init__(part, callbacks, context, depth)

    @property
    def step(self) -> Step:
        return self.item[0]

    @property
    def workpiece(self) -> WorkPiece:
        return self.item[1]

    @property
    def visible_item(self) -> WorkPiece:
        """The eye on a part row hides the workpiece, not its step."""
        return self.workpiece

    @property
    def drag_payload(self) -> WorkPiece:
        """Dragging a part row carries the workpiece."""
        return self.workpiece

    @property
    def workflow(self) -> Workflow | None:
        """The workflow this row is nested under."""
        return self.step.workflow

    @classmethod
    def build_spec(cls, item, depth: int, context) -> NodeSpec:
        step, workpiece = item
        return cls.make_spec(
            uid=workpiece.uid,
            # A workpiece appears once under Parts and once under every
            # step that targets it, so this row's identity has to
            # include the step it hangs off. Without it, removing a part
            # from one step could act on another step's row.
            parent_uid=step.uid,
            depth=depth,
            label=workpiece.name,
            icon=_PART_ICON,
            eye=True,
            on=workpiece.visible,
            multi_selectable=True,
            selected=workpiece.uid in context.selected,
        )

    def install_drag(self, drag) -> None:
        drag.add_source(self, drag.MOVE)
        drag.add_part_reorder_target(self)

    def menu_items(self) -> list:
        host = self._callbacks
        step: Step = self.step
        workpiece: WorkPiece = self.workpiece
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
