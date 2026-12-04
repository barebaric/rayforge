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
from .part_node import PartNode
from .step_node import StepNode
from .workflow_node import WorkflowNode
from .workpiece_node import WorkPieceNode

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

    def add_source(self, row: NodeRow, action: Gdk.DragAction) -> None:
        """Makes *row* draggable, carrying the row itself as the value.

        The provider advertises the row's own type and ``NodeRow``, so a
        target can be keyed on either. Without the base type a target
        could only match the exact class that happened to be dragged,
        which is what made part and step drops unreachable.
        """
        source = Gtk.DragSource(actions=action)
        source.connect("prepare", self._on_prepare, row)
        source.connect("drag-end", self._on_drag_end)
        row.add_controller(source)

    def add_workflow_target(self, row: Gtk.Widget) -> None:
        """Accepts a dragged workflow or step row.

        A workflow row is reordered against its siblings; a step row
        dropped on it moves into that workflow. The two are separate
        targets because GTK matches on the dragged value's type.
        """
        target = Gtk.DropTarget.new(WorkflowNode, Gdk.DragAction.MOVE)
        target.connect("motion", self.on_reorder_motion, row)
        target.connect("leave", self.on_leave)
        target.connect("drop", self.on_workflow_drop, row)
        row.add_controller(target)

        step_target = Gtk.DropTarget.new(StepNode, Gdk.DragAction.MOVE)
        step_target.connect("motion", self.on_assign_motion, row)
        step_target.connect("leave", self.on_leave)
        step_target.connect("drop", self.on_step_into_workflow_drop, row)
        row.add_controller(step_target)

    def on_step_into_workflow_drop(self, target, value, x, y, row) -> bool:
        """Appends a dragged step to the workflow it was dropped on."""
        self.clear_markers()
        if value.spec.parent_uid == row.spec.uid:
            return False
        self.notify(
            "step_move_requested",
            step_uid=value.spec.uid,
            target_workflow_uid=row.spec.uid,
        )
        return True

    def add_step_reorder_target(self, row: Gtk.Widget) -> None:
        """Accepts a dragged step, to move or reorder it here."""
        target = Gtk.DropTarget.new(StepNode, Gdk.DragAction.MOVE)
        target.connect("motion", self.on_reorder_motion, row)
        target.connect("leave", self.on_leave)
        target.connect("drop", self.on_step_reorder_drop, row)
        row.add_controller(target)

    def on_step_reorder_drop(self, target, value, x, y, row) -> bool:
        """Moves the dragged step next to the step it was dropped on."""
        self.clear_markers()
        if value.spec.uid == row.spec.uid:
            return False
        self.notify(
            "step_move_requested",
            step_uid=value.spec.uid,
            before_step_uid=row.spec.uid,
            after=bool(self.below(row, y)),
        )
        return True

    def add_assignment_target(self, row: Gtk.Widget) -> None:
        """Accepts a dragged part row, to assign it here.

        GTK matches a drop target against the dragged value's own type,
        so this has to name the type that is actually dragged. A target
        keyed on a base class does not receive a subclass value.
        """
        target = Gtk.DropTarget.new(WorkPieceNode, Gdk.DragAction.COPY)
        target.connect("motion", self.on_assign_motion, row)
        target.connect("leave", self.on_leave)
        target.connect("drop", self.on_assignment_drop, row)
        row.add_controller(target)

    def add_part_reorder_target(self, row: Gtk.Widget) -> None:
        """Accepts a dragged part row, to reorder or move it."""
        target = Gtk.DropTarget.new(PartNode, Gdk.DragAction.MOVE)
        target.connect("motion", self.on_reorder_motion, row)
        target.connect("leave", self.on_leave)
        target.connect("drop", self.on_part_drop, row)
        row.add_controller(target)

    def add_content_reorder_target(self, row: Gtk.Widget) -> None:
        """Accepts a dragged part, to reorder it in the Parts list."""
        target = Gtk.DropTarget.new(WorkPieceNode, Gdk.DragAction.MOVE)
        target.connect("motion", self.on_reorder_motion, row)
        target.connect("leave", self.on_leave)
        target.connect("drop", self.on_content_drop, row)
        row.add_controller(target)

    def on_content_drop(self, target, value, x, y, row) -> bool:
        """Reorders a part relative to the part row it was dropped on."""
        self.clear_markers()
        if value.spec.uid == row.spec.uid:
            return False
        self.notify(
            "content_reorder_requested",
            source_uid=value.spec.uid,
            before_uid=None if self.below(row, y) else row.spec.uid,
        )
        return True

    def add_step_target(self, row: Gtk.Widget) -> None:
        """Accepts a dragged row on a step.

        A step offers two different drops at different places: a part
        dropped on the step's own header joins the step, while a part
        dropped among the step's children is placed there. Two targets on
        one widget cannot express that — GTK resolves the first that
        matches and the second is unreachable — so one target decides
        from the pointer's position.
        """
        target = Gtk.DropTarget.new(PartNode, Gdk.DragAction.MOVE)
        target.connect("motion", self.on_step_motion, row)
        target.connect("leave", self.on_leave)
        target.connect("drop", self.on_step_drop, row)
        row.add_controller(target)

    # ── Drop markers ──────────────────────────────────────────────

    def clear_markers(self) -> None:
        """Removes every drop marker, touching at most one row."""
        if self._marked is not None:
            for name in (_DROP_ABOVE, _DROP_BELOW, _DROP_INTO):
                self._marked.remove_css_class(name)
            self._marked = None

    def _mark(self, row: Gtk.Widget, css_class: str) -> None:
        """Marks *row* with *css_class*, replacing any other marker.

        Moving within one row swaps the edge, so the class has to be
        applied even when the row is already the marked one; only the
        clearing of the other markers can be skipped.
        """
        if row.has_css_class(css_class):
            return
        self.clear_markers()
        row.add_css_class(css_class)
        self._marked = row

    def _mark_edge(self, row: Gtk.Widget, y: float) -> None:
        self._mark(row, _DROP_BELOW if self.below(row, y) else _DROP_ABOVE)

    def _last_row_for(self, row: NodeRow) -> NodeRow:
        """The last row that belongs to *row*'s block.

        An unfolded workflow is followed by its steps and their parts, and
        an unfolded step by its parts. Dropping "after" such a row means
        after everything it contains, so the marker belongs under the last
        row of the block rather than under the header.
        """
        rows = list(self._host.rows())
        try:
            index = rows.index(row)
        except ValueError:
            return row
        last = row
        for candidate in rows[index + 1 :]:
            if candidate.spec.depth <= row.spec.depth:
                break
            last = candidate
        return last

    # ── Drag events ───────────────────────────────────────────────

    def _on_prepare(self, source, x, y, row):
        return Gdk.ContentProvider.new_for_value(row)

    def _on_drag_end(self, source, drag, delete_data):
        self.clear_markers()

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

    def notify(self, signal_name: str, **kwargs) -> None:
        """Sends one of the tree's request signals."""
        getattr(self._host, signal_name).send(self._host, **kwargs)

    # ── The handlers rows connect ─────────────────────────────────

    def on_reorder_motion(self, target, x, y, row):
        if self.below(row, y):
            self._mark(self._last_row_for(row), _DROP_BELOW)
        else:
            self._mark(row, _DROP_ABOVE)
        self._autoscroll(row, y)
        return Gdk.DragAction.MOVE

    def on_assign_motion(self, target, x, y, row):
        self._mark(row, _DROP_INTO)
        self._autoscroll(row, y)
        return Gdk.DragAction.COPY

    def on_step_motion(self, target, x, y, row):
        """Highlights where the dragged part would land in this step.

        Dropping on the step's own header appends to its part list, so it
        highlights the whole row. Dropping on one of its part rows places
        the part at that row's edge, so the marker goes above or below.
        """
        if row.spec.kind == "step":
            self._mark(row, _DROP_INTO)
            return Gdk.DragAction.MOVE
        self._mark_edge(row, y)
        return Gdk.DragAction.MOVE

    def on_step_drop(self, target, value, x, y, row) -> bool:
        """Appends the part to the step, or places it at the row's edge."""
        if row.spec.kind == "step":
            return self.on_part_step_drop(target, value, x, y, row)
        return self.on_part_drop(target, value, x, y, row)

    def on_leave(self, target):
        """Clears the marker when the pointer leaves a drop target.

        ``GtkDropTarget``'s "leave" signal passes only the target, so this
        handler must not expect the row; a bound extra argument made it
        raise, which GTK swallows, leaving the marker stuck on screen.
        """
        self.clear_markers()

    def on_workflow_drop(self, target, value, x, y, row) -> bool:
        """Reorders a dragged workflow relative to the drop row."""
        self.clear_markers()
        doc = self._host.doc
        if doc is None:
            return False
        source = self._host.find_workflow(value.spec.uid)
        destination = self._host.find_workflow(row.spec.uid)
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
        source_step = self._host.find_step(value.spec.parent_uid or "")
        target_step = self._host.find_step(row.spec.parent_uid or "")
        if source_step is None or target_step is None:
            return False
        if source_step is target_step:
            return self._reorder_within_step(row, value, y)
        return self._move_between_steps(row, value, target_step, y)

    def on_part_step_drop(self, target, value, x, y, row) -> bool:
        """Moves a part onto a step row, appending it to that step."""
        self.clear_markers()
        source_step = self._host.find_step(value.spec.parent_uid or "")
        step = self._host.find_step(row.spec.uid)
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
        workpiece = self._host.find_workpiece(value.spec.uid)
        if workpiece is None:
            return False
        return row.accept_workpiece(self, workpiece)

    def _reorder_within_step(self, row, value, y: float) -> bool:
        step = self._host.find_step(row.spec.parent_uid or "")
        if step is None:
            return False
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
            source_step=self._host.find_step(value.spec.parent_uid or ""),
            target_step=destination,
            workpiece_uid=source_uid,
            target_index=index,
        )
        return True
