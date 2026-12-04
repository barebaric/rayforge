"""Drag-and-drop for the document tree.

Rows are drag sources; the list is the one drop target. A drop is
resolved from the pointer position to a :class:`DropZone`: the row that
will hold the moved item, and the item it will land before. Both axes
matter — y says which gap the pointer is in, x says how deep that gap
is, so a drop at the left margin of an indented row means "beside its
parent", not "before this row".

Which zones accept a drag is the dragged row's business; the controller
only reports where the pointer is pointing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from gi.repository import Gdk, Gtk

from .node import NodeRow

if TYPE_CHECKING:
    from .document_tree import DocumentTree

_DROP_ABOVE = "drop-above"
_DROP_BELOW = "drop-below"
_DROP_INTO = "drop-into"

#: Joins the parts of a drag payload. A uid never contains it, so a uid
#: can never be mistaken for the kind or the parent.
_SEPARATOR = "\x1f"

# Distance from the top or bottom edge at which a drag starts scrolling,
# and how far one motion event scrolls. Both are in pixels.
_AUTOSCROLL_MARGIN = 28
_AUTOSCROLL_STEP = 12

#: The value a drag carries. It is the dragged row's key as a string
#: rather than the row itself: GTK matches a drop target against the exact
#: type a provider advertises, and a provider built from a Python object
#: advertises that object's concrete class. One target for the whole list
#: must accept every row kind, so both sides speak ``str``.
DRAG_TYPE = str

#: How close to a row's edge the pointer must be to mean an insertion
#: rather than a drop into the row, in pixels.
_EDGE_BAND = 6


@dataclass(frozen=True)
class DropZone:
    """Where a drop would go: a container row, and the item before it.

    ``parent`` is the container whose list the drop edits, or None when
    that list belongs to the document itself — the top level of a
    section has no row to name. ``before`` is the row the item lands in
    front of, or None to append. ``into`` marks a drop onto the row
    itself rather than at a position among its items.
    """

    parent: NodeRow | None
    before: NodeRow | None
    into: bool = False
    tail: NodeRow | None = None


def drag_payload(spec) -> str:
    """The string a drag of *spec* carries: its whole row key."""
    return _SEPARATOR.join((spec.kind, spec.uid, spec.parent_uid or ""))


def payload_key(payload: str) -> tuple[str, str, str | None]:
    """The row key a drag payload names."""
    kind, uid, parent = (payload.split(_SEPARATOR) + ["", ""])[:3]
    return kind, uid, parent or None


class DragController:
    """Owns the tree's drag sources and its one drop target."""

    #: The drag action. Every drag in this tree moves an item rather than
    #: copying it, and a source and its target must agree or GTK refuses
    #: the drop with a gdk_drop_status assertion.
    MOVE = Gdk.DragAction.MOVE

    def __init__(self, host: DocumentTree):
        self._host = host
        self._marked: NodeRow | None = None
        self._dragged: NodeRow | None = None

    @property
    def host(self) -> DocumentTree:
        """The tree the rows report to."""
        return self._host

    # ── Installation ──────────────────────────────────────────────

    def install(self, rows: list[NodeRow]) -> None:
        """Adds a drag source to each row that says it can be dragged."""
        for row in rows:
            if row.draggable:
                self.add_source(row, self.MOVE)

    def install_target(self, widget: Gtk.Widget) -> None:
        """Makes *widget* the one place drops may land."""
        target = Gtk.DropTarget.new(DRAG_TYPE, self.MOVE)
        target.connect("motion", self.on_motion)
        target.connect("leave", self.on_leave)
        target.connect("drop", self.on_drop)
        widget.add_controller(target)

    def add_source(self, row: NodeRow, action: Gdk.DragAction) -> None:
        """Makes *row* draggable, carrying its key as the value."""
        source = Gtk.DragSource(actions=action)
        source.connect("prepare", self._on_prepare, row)
        source.connect("drag-end", self._on_drag_end)
        row.add_controller(source)

    # ── Resolving a pointer position to one zone ──────────────────

    def _top(self, row: NodeRow) -> float | None:
        """The row's top edge, in the coordinates drops arrive in."""
        position = row.translate_coordinates(self._host.tree_widget, 0, 0)
        return None if position is None else position[1]

    def _row_at(self, y: float) -> NodeRow | None:
        """The row under *y*, or None outside every row."""
        for row in self._host.rows():
            height = row.get_height()
            top = self._top(row)
            if height <= 0 or top is None:
                continue
            if top <= y < top + height:
                return row
        return None

    def zone_at(self, x: float, y: float) -> DropZone | None:
        """The zone the pointer is in, or None if nothing could land there.

        Resolving and validating are one step: a marker is only ever
        drawn where a drop would actually happen, so the highlight can
        never promise an edit that is then refused.
        """
        zone = self._resolve(x, y)
        if zone is None or self._dragged is None:
            return zone
        return zone if self._dragged.can_land(zone) else None

    def _resolve(self, x: float, y: float) -> DropZone | None:
        """The drop zone the pointer is in, or None outside the rows.

        The pointer's height picks the gap; its depth picks which of the
        levels that gap offers is meant. A gap can offer two — the space
        between a step and its first part is both "beside that step" and
        "the first part of that step" — so x has to choose. Within a few
        pixels of a row's top or bottom edge the drop is always an
        insertion; anywhere else a row that takes the dragged item means
        "into me".
        """
        rows = list(self._host.rows())
        if not rows:
            return None
        row = self._row_at(y)
        if row is None:
            return self._outside_zone(rows, x, y)
        top = self._top(row)
        height = row.get_height()
        index = rows.index(row)
        if top is not None and y < top + _EDGE_BAND:
            return _before(row)
        if top is not None and y > top + height - _EDGE_BAND:
            return _below(rows, index)
        source = self._dragged
        if source is not None and row.accepts(source):
            return DropZone(row, None, into=True)
        above_side = top is None or y < top + height / 2
        return self._insertion(
            rows,
            index if above_side else index + 1,
            x,
            row.spec.depth,
        )

    def _outside_zone(self, rows, x: float, y: float) -> DropZone:
        """The zone above the first row or below the last one."""
        first = self._top(rows[0])
        if first is not None and y < first:
            return _before(rows[0])
        return _append_zone(rows[-1])

    def _insertion(
        self, rows, gap: int, x: float, limit: int | None
    ) -> DropZone | None:
        """The zone that inserts into the *gap* at the level nearest *x*.

        The rows on either side of the gap give the depths it could
        mean, and the deepest one the pointer has reached wins.

        *limit* caps that depth, and is used for the middle of a row: a
        pointer there cannot mean the row's children, because the
        children's content can start left of where it sits on the row.
        At a row's edge no cap applies, because the gap really is shared
        with the child list and only the pointer's depth can pick.

        Returns None when the gap names no position at the level the
        pointer reached, which is the case inside a block the dragged
        item cannot enter.
        """
        above = rows[gap - 1] if gap > 0 else None
        below = rows[gap] if gap < len(rows) else None
        if below is None:
            return _append_zone(above)
        depths = sorted(
            {
                row.spec.depth
                for row in (above, below)
                if row is not None
                and (limit is None or row.spec.depth <= limit)
            }
        )
        if not depths:
            return DropZone(None, None)
        depth = depths[0]
        tree = self._host.tree_widget
        for candidate in depths:
            sample = _row_at_depth(above, below, candidate)
            if _x_reaches(sample, tree, x):
                depth = candidate
        parent = _parent_at(rows, gap, depth)
        item_depth = depth if parent is None else parent.spec.depth + 1
        before = _first_at(rows, gap, item_depth)
        if before is not None and before is not below:
            # The row reached is not the one beside the gap, so the rows
            # in between belong to the block above. The position "in
            # front of before" therefore lies past that whole block,
            # which is not where the pointer is: a container that does
            # not take the dragged item only offers a position at its
            # own edges, never in the middle of its children.
            return None
        if before is not None and not _same_list(rows, above, parent, before):
            # The row below is in another list, so nothing can be
            # inserted in front of it: this is the end of this one.
            before = None
        if before is None:
            return _append_zone(above, parent)
        return DropZone(parent, before)

    # ── Drag events ───────────────────────────────────────────────

    def _on_prepare(self, source, x, y, row: NodeRow):
        """Puts the dragged row's key into the drag."""
        self._dragged = row
        return Gdk.ContentProvider.new_for_value(drag_payload(row.spec))

    def _on_drag_end(self, source, drag, delete_data):
        self._dragged = None
        self.clear_markers()

    def on_motion(self, target, x, y):
        """Marks the one zone the pointer is in."""
        self._mark_zone(self.zone_at(x, y))
        self._autoscroll(y)
        return self.MOVE

    def on_leave(self, target):
        """Clears the marker when the pointer leaves the list.

        ``GtkDropTarget``'s "leave" signal passes only the target, so this
        handler must not expect anything else; a bound extra argument made
        it raise, which GTK swallows, leaving the marker stuck on screen.
        """
        self.clear_markers()

    def on_drop(self, target, value, x, y) -> bool:
        """Applies the drop in the zone the pointer resolved to."""
        self.clear_markers()
        if not isinstance(value, str):
            return False
        source = self._row_for(*payload_key(value))
        if source is None:
            return False
        self._dragged = source
        zone = self.zone_at(x, y)
        self._dragged = None
        if zone is None:
            return False
        return source.on_dropped(self, zone)

    def _row_for(
        self, kind: str, uid: str, parent: str | None
    ) -> NodeRow | None:
        """The row a drag payload names, if it is still on screen."""
        for row in self._host.rows():
            spec = row.spec
            if (
                spec.kind == kind
                and spec.uid == uid
                and spec.parent_uid == parent
            ):
                return row
        return None

    # ── Marking ───────────────────────────────────────────────────

    def clear_markers(self) -> None:
        """Removes the drop marker, touching at most one row."""
        if self._marked is not None:
            self._marked.remove_css_class(_DROP_ABOVE)
            self._marked.remove_css_class(_DROP_BELOW)
            self._marked.remove_css_class(_DROP_INTO)
            self._marked = None

    def _mark_zone(self, zone: DropZone | None) -> None:
        """Draws the zone exactly where the item would land.

        A drop into a row marks that row. An insertion is the line above
        the row it lands in front of. An append is the line below the
        container's last item, so it never appears on the next section's
        header.
        """
        if zone is None:
            self.clear_markers()
        elif zone.into and zone.parent is not None:
            self._mark(zone.parent, _DROP_INTO)
        elif zone.before is not None:
            self._mark(zone.before, _DROP_ABOVE)
        elif zone.tail is not None:
            self._mark(zone.tail, _DROP_BELOW)
        elif zone.parent is not None:
            self._mark(zone.parent.last_row(), _DROP_BELOW)
        else:
            self.clear_markers()

    def _mark(self, row: NodeRow, css_class: str) -> None:
        if self._marked is row and row.has_css_class(css_class):
            return
        self.clear_markers()
        row.add_css_class(css_class)
        self._marked = row

    def _autoscroll(self, y: float) -> None:
        """Scrolls the tree while a drag approaches its top or bottom."""
        tree = self._host.tree_widget
        adjustment = tree.get_vadjustment()
        if adjustment is None:
            return
        height = tree.get_height()
        value = adjustment.get_value()
        lower = adjustment.get_lower()
        upper = adjustment.get_upper() - adjustment.get_page_size()
        if y < _AUTOSCROLL_MARGIN:
            adjustment.set_value(max(lower, value - _AUTOSCROLL_STEP))
        elif y > height - _AUTOSCROLL_MARGIN:
            adjustment.set_value(min(upper, value + _AUTOSCROLL_STEP))


def _first_at(rows, gap: int, depth: int):
    """The first row at *gap* or below that sits at *depth*.

    The search stops as soon as a shallower row appears, so it never
    wanders out of the block it started in.
    """
    for row in rows[gap:]:
        if row.spec.depth < depth:
            return None
        if row.spec.depth == depth:
            return row
    return None


def _parent_at(rows, gap: int, depth: int):
    """The row above *gap* that sits one level out from *depth*.

    A top-level list has no such row, because its container is the
    document rather than another row; None says exactly that.
    """
    for row in reversed(rows[:gap]):
        if row.spec.depth < depth:
            return row
    return None


def _append_zone(above, parent=None):
    """The zone that appends to the list *above* belongs to.

    There is no item below to insert in front of, so the drop appends
    and the marker is the line under the list's last row.
    """
    if above is None:
        return DropZone(parent, None)
    return DropZone(
        parent if parent is not None else above.owner_row(),
        None,
        tail=above.last_row(),
    )


def _same_list(rows, above, parent, before) -> bool:
    """Whether *before* sits in the same list the drop is aimed at.

    A container names its own items. A top-level list has no row to
    name, so its section does: two top-level lists are different lists.
    The rows on either side of the gap can sit at different depths —
    the gap under a group's last child is also the gap beside the next
    top-level part — so the section, not the immediate owner, is what
    tells them apart.
    """
    if parent is not None:
        return before.owner_row() is parent
    if above is None:
        return True
    return before.section_row() is above.section_row()


def _row_at_depth(above, below, depth: int):
    """One of the two rows beside a gap, whichever sits at *depth*."""
    for row in (below, above):
        if row is not None and row.spec.depth == depth:
            return row
    return below if below is not None else above


def _x_reaches(row, tree, x: float) -> bool:
    """Whether a pointer at *x* has reached *row*'s content.

    The content position is the row's own: indentation, padding and a
    lead icon all push it inward, so a formula cannot say it.
    """
    if row is None:
        return False
    start = row.content_x(tree)
    return start is not None and x >= start


def _before(row):
    """The zone that inserts in front of *row*, at its own level."""
    return DropZone(row.owner_row(), row)


def _below(rows, index):
    """The zone in the gap under ``rows[index]``.

    An edge names one place, so no depth has to be guessed. The row
    beneath the gap is where the insertion goes: under a row with
    children that is its first child, and under any other row it is the
    next row. The last row has nothing beneath it, so the item appends.
    """
    following = rows[index + 1] if index + 1 < len(rows) else None
    if following is None:
        return _append_zone(rows[index])
    return _before(following)
