"""Drag-and-drop for the document tree.

Three kinds of drag exist, each with its own drop target and marker:

- a part row dragged onto another part row reorders it within its step
- a part row dragged onto another step moves it there
- a workpiece row dragged onto a workflow or step assigns it

The marked row is tracked instead of being rediscovered: motion events
fire many times per second, and clearing a drop marker used to walk
every row in the tree each time. Only the previously marked row and the
newly marked one are touched per event now.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gi.repository import Gdk, Gtk

from .node import NodeRow

if TYPE_CHECKING:
    from .document_tree import DocumentTree

_DROP_ABOVE = "drop-above"
_DROP_BELOW = "drop-below"
_DROP_INTO = "drop-into"

# Distance from the top or bottom edge at which a drag starts scrolling,
# and how far one motion event scrolls. Both are in pixels.
_AUTOSCROLL_MARGIN = 28
_AUTOSCROLL_STEP = 12


class DragController:
    """Attaches drag sources and drop targets to freshly built rows."""

    #: Drag actions a row can ask for, so row classes do not import Gdk.
    COPY = Gdk.DragAction.COPY
    MOVE = Gdk.DragAction.MOVE

    def __init__(self, host: DocumentTree):
        self._host = host
        self._marked: Gtk.Widget | None = None

    # ── Installation ──────────────────────────────────────────────

    def install(self, rows: list[NodeRow]) -> None:
        """Adds the controllers each row asks for."""
        for row in rows:
            row.install_drag(self)

    def add_source(self, row: Gtk.Widget, action: Gdk.DragAction) -> None:
        source = Gtk.DragSource(actions=action)
        source.connect("prepare", self._on_prepare, row)
        source.connect("drag-end", self._on_drag_end)
        row.add_controller(source)

    def add_workflow_target(self, row: Gtk.Widget) -> None:
        target = Gtk.DropTarget.new(type(row), Gdk.DragAction.MOVE)
        target.connect("motion", self.on_reorder_motion, row)
        target.connect("leave", self.on_leave)
        target.connect("drop", self.on_workflow_drop, row)
        row.add_controller(target)

    def add_assignment_target(self, row: Gtk.Widget) -> None:
        target = Gtk.DropTarget.new(NodeRow, Gdk.DragAction.COPY)
        target.connect("motion", self.on_assign_motion, row)
        target.connect("leave", self.on_leave)
        target.connect("drop", self.on_assignment_drop, row)
        row.add_controller(target)

    def add_part_reorder_target(self, row: Gtk.Widget) -> None:
        target = Gtk.DropTarget.new(type(row), Gdk.DragAction.MOVE)
        target.connect("motion", self.on_reorder_motion, row)
        target.connect("leave", self.on_leave)
        target.connect("drop", self.on_part_drop, row)
        row.add_controller(target)

    def add_part_move_target(self, row: Gtk.Widget) -> None:
        target = Gtk.DropTarget.new(NodeRow, Gdk.DragAction.MOVE)
        target.connect("motion", self.on_assign_motion, row)
        target.connect("leave", self.on_leave)
        target.connect("drop", self.on_part_step_drop, row)
        row.add_controller(target)

    # ── Drop markers ──────────────────────────────────────────────

    def clear_markers(self) -> None:
        """Removes every drop marker, touching at most one row."""
        if self._marked is not None:
            for name in (_DROP_ABOVE, _DROP_BELOW, _DROP_INTO):
                self._marked.remove_css_class(name)
            self._marked = None

    def _mark(self, row: Gtk.Widget, css_class: str) -> None:
        if self._marked is row:
            return
        self.clear_markers()
        row.add_css_class(css_class)
        self._marked = row

    def _mark_edge(self, row: Gtk.Widget, y: float) -> None:
        self._mark(row, _DROP_BELOW if self.below(row, y) else _DROP_ABOVE)

    # ── Drag events ───────────────────────────────────────────────

    def _on_prepare(self, source, x, y, row):
        return Gdk.ContentProvider.new_for_value(row)

    def _on_drag_end(self, source, drag, delete_data):
        self.clear_markers()

    def _on_leave(self, target, row):
        self.clear_markers()

    def _on_reorder_motion(self, target, x, y, row):
        self._mark_edge(row, y)
        self._autoscroll(row, y)
        return Gdk.DragAction.MOVE

    def _on_assign_motion(self, target, x, y, row):
        self._mark(row, _DROP_INTO)
        self._autoscroll(row, y)
        return Gdk.DragAction.COPY

    def _autoscroll(self, row, y) -> None:
        """Scrolls the tree while a drag approaches its top or bottom."""
        tree = self._host.tree_widget
        _x, tree_y = row.translate_coordinates(tree, 0, y)
        adjustment = tree.get_vadjustment()
        if adjustment is None:
            return
        height = tree.get_height()
        value = adjustment.get_value()
        lower = adjustment.get_lower()
        upper = adjustment.get_upper() - adjustment.get_page_size()
        if tree_y < _AUTOSCROLL_MARGIN:
            adjustment.set_value(max(lower, value - _AUTOSCROLL_STEP))
        elif tree_y > height - _AUTOSCROLL_MARGIN:
            adjustment.set_value(min(upper, value + _AUTOSCROLL_STEP))

    # ── Drops ─────────────────────────────────────────────────────

    def below(self, row: Gtk.Widget, y: float) -> bool:
        """Whether the pointer is past the row's midpoint.

        Before a row is allocated its height is 0, which would make
        every y look like the bottom half. Treat such a row as the top
        half so a drop lands before it rather than after it.
        """
        height = row.get_height()
        return height > 0 and y >= height / 2

    def host(self):
        """The tree this controller serves, for row classes to ask."""
        return self._host

    def notify(self, signal_name: str, **kwargs) -> None:
        """Sends one of the tree's request signals."""
        getattr(self._host, signal_name).send(self._host, **kwargs)

    # ── The handlers rows connect ─────────────────────────────────

    def on_reorder_motion(self, target, x, y, row):
        self._mark_edge(row, y)
        self._autoscroll(row, y)
        return Gdk.DragAction.MOVE

    def on_assign_motion(self, target, x, y, row):
        self._mark(row, _DROP_INTO)
        self._autoscroll(row, y)
        return Gdk.DragAction.COPY

    def on_leave(self, target, row):
        self.clear_markers()

    def on_workflow_drop(self, target, value, x, y, row) -> bool:
        """Reorders a dragged workflow relative to the drop row."""
        self.clear_markers()
        doc = self._host.doc
        if doc is None:
            return False
        source = value.drag_payload
        destination = row.workflow
        if source is None or destination is None:
            return False
        order = list(doc.workflows)
        if source not in order:
            return False
        order.remove(source)
        index = order.index(destination)
        if self.below(row, y):
            index += 1
        order.insert(index, source)
        self.notify("workflow_reorder_requested", workflows=order)
        return True

    def on_part_drop(self, target, value, x, y, row) -> bool:
        """Reorders a part within its step, or moves it between steps."""
        self.clear_markers()
        source_step = value.step
        target_step = row.step
        if source_step is None or target_step is None:
            return False
        if source_step is target_step:
            return self._reorder_within_step(row, value, y)
        return self._move_between_steps(row, value, target_step, y)

    def on_part_step_drop(self, target, value, x, y, row) -> bool:
        """Moves a part onto a step row, appending it to that step."""
        self.clear_markers()
        source_step = value.step
        step = row.step
        if source_step is None or step is None or source_step is step:
            return False
        if not step.needs_workpieces:
            return False
        if value.spec.uid in step.workpiece_uids:
            return False
        self.notify(
            "step_part_moved",
            source_step=source_step,
            target_step=step,
            workpiece_uid=value.spec.uid,
            target_index=len(step.workpiece_uids),
        )
        return True

    def on_assignment_drop(self, target, value, x, y, row) -> bool:
        """Assigns a dragged workpiece to the workflow or step row."""
        self.clear_markers()
        workpiece = value.drag_payload
        if workpiece is None:
            return False
        return row.accept_workpiece(self, workpiece)

    def _reorder_within_step(self, row, value, y: float) -> bool:
        step = row.step
        uids = list(step.workpiece_uids)
        source_uid = value.spec.uid
        target_uid = row.spec.uid
        if source_uid == target_uid or source_uid not in uids:
            return False
        uids.remove(source_uid)
        index = uids.index(target_uid)
        if self.below(row, y):
            index += 1
        uids.insert(index, source_uid)
        self.notify("step_parts_changed", step=step, workpiece_uids=uids)
        return True

    def _move_between_steps(self, row, value, destination, y: float) -> bool:
        if not destination.needs_workpieces:
            return False
        source_uid = value.spec.uid
        uids = list(destination.workpiece_uids)
        if source_uid in uids:
            return False
        index = uids.index(row.spec.uid)
        if self.below(row, y):
            index += 1
        self.notify(
            "step_part_moved",
            source_step=value.step,
            target_step=destination,
            workpiece_uid=source_uid,
            target_index=index,
        )
        return True
