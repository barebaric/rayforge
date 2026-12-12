# flake8: noqa: E402
"""UI tests for dragging rows in the document tree.

A drag carries a string, and the list is the one drop target: a pointer
position resolves to the single gap it is nearest to. What a drop means
is decided by the dragged row, so these tests start a drag at the row,
drop it at a position, and watch the request the tree emits.
"""

import time
from unittest.mock import MagicMock

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

import pytest
from gi.repository import GLib, Gtk
from raygeo.geo import Geometry

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.step import Step
from rayforge.core.step_target import StepTarget
from rayforge.core.workflow import WorkflowByStep
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.step_cmd import StepCmd
from rayforge.doceditor.tree.document_tree import DocumentTree
from rayforge.doceditor.tree.drag_drop import drag_payload
from rayforge.doceditor.tree.sidebar import Sidebar


def _make_two_step_tree() -> tuple[DocumentTree, Doc, Step, Step]:
    doc = Doc()
    first = WorkPiece("First")
    second = WorkPiece("Second")
    doc.add_child(first)
    doc.add_child(second)
    source = Step(typelabel="Contour", name="Source")
    source.set_target_uids([first.uid])
    target = Step(typelabel="Contour", name="Target")
    target.set_target_uids([second.uid])
    doc.workflows[0].add_step(source)
    doc.workflows[0].add_step(target)
    tree = DocumentTree()
    tree.set_doc(doc)
    return tree, doc, source, target


def _mapped_tree(tree: DocumentTree):
    """Maps the tree in a window so its rows get real heights.

    Deciding whether a drop lands above or below a row needs the row's
    height, which only exists once GTK has allocated it.
    """
    window = Gtk.Window()
    window.set_default_size(320, 480)
    window.set_child(tree)
    window.present()
    _pump()
    return window


def _pump(duration: float = 0.2) -> None:
    """Processes GTK events for a moment."""
    end = time.monotonic() + duration
    context = GLib.main_context_default()
    while time.monotonic() < end:
        while context.pending():
            context.iteration(False)
        time.sleep(0.01)


def _content_x(row, tree) -> float:
    """A point just inside *row*'s leading content."""
    x = row.content_x(tree.tree_widget)
    assert x is not None
    return x + 4


def _point(row, tree, edge=None):
    """A point on *row*: its centre, or just inside one of its edges.

    The x of the point is the row's own indent plus a little, which is
    how the controller learns the level a drop belongs to.
    """
    top = row.translate_coordinates(tree.tree_widget, 0, 0)
    assert top is not None
    x = row.content_x(tree.tree_widget)
    assert x is not None
    x += 4
    if edge == "top":
        return x, top[1] + 1
    if edge == "bottom":
        return x, top[1] + row.get_height() - 1
    return x, top[1] + row.get_height() / 2


def _drop(tree: DocumentTree, source, target, edge=None) -> bool:
    """Drops *source* on *target*: at its centre, or at one of its edges.

    The centre means "into the row"; the edges mean "before this row"
    and "before the next one", which are the three places a drop can go.
    """
    x, y = _point(target, tree, edge)
    return tree.drag.on_drop(None, drag_payload(source.spec), x, y)


def _drop_outside(tree: DocumentTree, source, row, below: bool) -> bool:
    """Drops *source* in the empty space above or below *row*'s block."""
    x, y = _point(row, tree, "bottom" if below else "top")
    return tree.drag.on_drop(None, drag_payload(source.spec), x, y)


def _captured(signal) -> list[dict]:
    events: list[dict] = []

    def record(sender, **kwargs):
        events.append(kwargs)

    signal.connect(record, weak=False)
    return events


@pytest.mark.ui
def test_dropping_a_part_on_another_steps_part_requests_a_move():
    tree, _doc, source, target = _make_two_step_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_move_requested)
        part_row = tree.find_target_row(source.target_uids[0])
        target_row = tree.find_target_row(target.target_uids[0])
        assert part_row is not None and target_row is not None

        dropped = _drop(tree, part_row, target_row, "top")

        assert dropped is True
        assert events == [
            {
                "target_uid": part_row.spec.uid,
                "source_step_uid": source.uid,
                "target_step_uid": target.uid,
                "before_target_uid": target.target_uids[0],
            }
        ]
    finally:
        window.destroy()


@pytest.mark.ui
def test_dropping_a_part_below_a_part_row_inserts_after_it():
    tree, _doc, source, target = _make_two_step_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_move_requested)
        part_row = tree.find_target_row(source.target_uids[0])
        target_row = tree.find_target_row(target.target_uids[0])
        assert part_row is not None and target_row is not None

        _drop(tree, part_row, target_row, "bottom")

        assert events[0]["before_target_uid"] is None
    finally:
        window.destroy()


@pytest.mark.ui
def test_dropping_a_part_on_its_own_row_is_a_noop():
    tree, _doc, source, _target = _make_two_step_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_move_requested)
        part_row = tree.find_target_row(source.target_uids[0])
        assert part_row is not None

        dropped = _drop(tree, part_row, part_row)

        assert dropped is False
        assert events == []
    finally:
        window.destroy()


@pytest.mark.ui
def test_dropping_a_part_on_a_step_row_appends_it():
    tree, _doc, source, target = _make_two_step_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_move_requested)
        part_row = tree.find_target_row(source.target_uids[0])
        step_row = tree.find_row(target.uid)
        assert part_row is not None and step_row is not None

        dropped = _drop(tree, part_row, step_row)

        assert dropped is True
        assert events[0]["target_step_uid"] == target.uid
        assert events[0]["before_target_uid"] is None
    finally:
        window.destroy()


@pytest.mark.ui
def test_dropping_a_part_on_its_own_step_row_is_a_noop():
    tree, _doc, source, _target = _make_two_step_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_move_requested)
        part_row = tree.find_target_row(source.target_uids[0])
        step_row = tree.find_row(source.uid)
        assert part_row is not None and step_row is not None

        dropped = _drop(tree, part_row, step_row)

        assert dropped is False
        assert events == []
    finally:
        window.destroy()


@pytest.mark.ui
def test_reordering_within_a_step_is_unchanged():
    doc = Doc()
    first = WorkPiece("First")
    second = WorkPiece("Second")
    doc.add_child(first)
    doc.add_child(second)
    step = Step(typelabel="Contour", name="Cut")
    step.set_target_uids([first.uid, second.uid])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_move_requested)
        first_row = tree.find_target_row(first.uid)
        second_row = tree.find_target_row(second.uid)
        assert first_row is not None and second_row is not None

        _drop(tree, first_row, second_row, "bottom")

        assert events[0]["target_step_uid"] == step.uid
        assert events[0]["before_target_uid"] is None
    finally:
        window.destroy()


def _three_part_tree():
    """A step holding three parts, in order."""
    doc = Doc()
    parts = []
    for name in ("P1", "P2", "P3"):
        part = WorkPiece(name)
        doc.add_child(part)
        parts.append(part)
    step = Step(typelabel="Contour", name="S")
    step.set_target_uids([part.uid for part in parts])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    return tree, doc, step, parts


@pytest.mark.ui
def test_dropping_a_part_above_the_first_one_moves_it_to_the_front():
    """Dropping on the upper half of the first part inserts before it.

    The edge marker only ever landed below the first part, so the first
    position was unreachable.
    """
    tree, _doc, _step, parts = _three_part_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_move_requested)
        last = tree.find_target_row(parts[2].uid)
        first = tree.find_target_row(parts[0].uid)
        assert last is not None and first is not None

        dropped = _drop(tree, last, first, "top")

        assert dropped is True
        assert events[0]["before_target_uid"] == parts[0].uid
    finally:
        window.destroy()


@pytest.mark.ui
def test_a_dragged_part_marks_the_edge_of_a_part_row():
    """Over a part row the marker is an edge, not the whole step."""
    tree, _doc, _step, parts = _three_part_tree()
    window = _mapped_tree(tree)
    try:
        first = tree.find_target_row(parts[0].uid)
        assert first is not None
        height = first.get_height()
        assert height > 0
        start = first.translate_coordinates(tree.tree_widget, 0, 0)
        assert start is not None

        x = _content_x(first, tree)

        tree.drag.on_motion(None, x, start[1] + 1)
        assert first.has_css_class("drop-above")

        tree.drag.clear_markers()
        tree.drag.on_motion(None, x, start[1] + height - 1)
        rows = list(tree.rows())
        below = rows[rows.index(first) + 1]
        assert below.has_css_class("drop-above")
        marked = [
            row
            for row in tree.rows()
            if row.has_css_class("drop-above")
            or row.has_css_class("drop-below")
        ]
        assert len(marked) == 1
    finally:
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_dragging_a_workpiece_onto_a_workflow_assigns_it():
    tree, doc, _source, _target = _make_two_step_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_assignment_requested)
        workpiece_row = tree.find_row(doc.all_workpieces[0].uid)
        workflow_row = tree.find_row(doc.workflows[0].uid)
        assert workpiece_row is not None and workflow_row is not None

        dropped = _drop(tree, workpiece_row, workflow_row)

        assert dropped is True
        assert events[0]["workflow"] is doc.workflows[0]
        assert events[0]["step"] is None
    finally:
        window.destroy()


@pytest.mark.ui
def test_the_drag_carries_a_string_so_one_target_serves_every_row():
    """A target matches the dragged value's own type.

    GTK matches a target against the type a provider advertises, and a
    provider built from a Python object advertises that object's class.
    The tree once keyed two targets on the base ``NodeRow``, so no target
    ever fired: the drag showed an icon but no row highlighted. The drag
    therefore carries a string, which one target accepts for every row.
    """
    tree, _doc, _source, _target = _make_two_step_tree()
    row = tree.find_row(_target.uid)
    assert row is not None
    provider = tree.drag._on_prepare(None, 0, 0, row)
    assert provider is not None

    targets = [
        controller
        for controller in tree.tree_widget.observe_controllers()
        if isinstance(controller, Gtk.DropTarget)
    ]
    assert len(targets) == 1
    gtypes = targets[0].get_gtypes() or ()
    assert [gtype.name for gtype in gtypes] == ["gchararray"]


@pytest.mark.ui
@pytest.mark.ui
def test_leaving_a_target_clears_the_marker():
    """GTK's leave signal passes only the target.

    A handler that also expected the row raised, GTK swallowed it, and
    the highlight stayed on screen for the rest of the session.
    """
    tree, _doc, step, _parts = _three_part_tree()
    row = tree.find_row(step.uid)
    assert row is not None
    tree.drag._mark(row, "drop-above")
    assert row.has_css_class("drop-above")

    tree.drag.on_leave(None)

    assert not row.has_css_class("drop-above")


def _apply_workflow_reorders(tree, doc):
    """Does what the sidebar does with a reorder request."""

    def on_requested(sender, source_uid, before_uid):
        source = next((w for w in doc.workflows if w.uid == source_uid), None)
        order = [w for w in doc.workflows if w is not source]
        if source is None:
            return
        if before_uid is None:
            order.append(source)
        else:
            anchor = next((w for w in order if w.uid == before_uid), None)
            if anchor is None:
                return
            order.insert(order.index(anchor), source)
        doc.reorder_workflows(order)

    tree.workflow_reorder_requested.connect(on_requested, weak=False)


def _two_workflow_tree():
    """Two workflows in one setup, each with a step, and parts to drag."""
    doc = Doc()
    parts = [WorkPiece(name) for name in ("P1", "P2")]
    for part in parts:
        doc.add_child(part)
    first = doc.workflows[0]
    first.name = "First"
    second = WorkflowByStep("Second")
    second.setup_uid = doc.setups[0].uid
    doc.add_child(second)
    for workflow in (first, second):
        step = Step(typelabel="Contour", name=f"{workflow.name} step")
        workflow.add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    return tree, doc, first, second


@pytest.mark.ui
def test_dragging_a_workflow_before_another_reorders_the_document():
    """The workflow row only highlighted; the order never changed."""
    tree, doc, first, second = _two_workflow_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.workflow_reorder_requested)
        moved = tree.find_row(first.uid)
        anchor = tree.find_row(second.uid)
        assert moved is not None and anchor is not None

        _apply_workflow_reorders(tree, doc)

        dropped = _drop(tree, moved, anchor, "top")

        assert dropped is True
        assert events == [{"source_uid": first.uid, "before_uid": second.uid}]
        assert [w.name for w in doc.workflows] == ["First", "Second"]
    finally:
        window.destroy()


@pytest.mark.ui
def test_dragging_a_workflow_above_the_first_reorders_the_document():
    tree, doc, first, second = _two_workflow_tree()
    window = _mapped_tree(tree)
    try:
        top = tree.find_row(second.uid)
        bottom = tree.find_row(first.uid)
        assert top is not None and bottom is not None

        _apply_workflow_reorders(tree, doc)

        dropped = _drop(tree, top, bottom, "top")

        assert dropped is True
        assert [w.name for w in doc.workflows] == ["Second", "First"]
    finally:
        window.destroy()


@pytest.mark.ui
def test_the_marker_never_survives_the_drag():
    """A highlight left behind stays on screen for the whole session."""
    tree, _doc, step, _parts = _three_part_tree()
    window = _mapped_tree(tree)
    try:
        row = tree.find_row(step.uid)
        assert row is not None
        start = row.translate_coordinates(tree.tree_widget, 0, 0)
        assert start is not None

        x = _content_x(row, tree)

        tree.drag.on_motion(None, x, start[1] + 1)
        assert any(
            candidate.has_css_class("drop-above") for candidate in tree.rows()
        )

        tree.drag.on_drop(None, "payload", x, start[1] + 1)

        assert not any(
            candidate.has_css_class("drop-above")
            or candidate.has_css_class("drop-below")
            or candidate.has_css_class("drop-into")
            for candidate in tree.rows()
        )
    finally:
        window.destroy()


@pytest.mark.ui
def test_dropping_a_part_after_the_last_one_moves_it_to_the_end():
    """The last position is reachable, not just the first.

    A drop below the last part used to leave the order untouched, so the
    final position could not be reached by dragging.
    """
    tree, _doc, _step, parts = _three_part_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_move_requested)
        last = tree.find_target_row(parts[2].uid)
        first = tree.find_target_row(parts[0].uid)
        assert last is not None and first is not None

        dropped = _drop(tree, first, last, "bottom")

        assert dropped is True
        assert events[0]["before_target_uid"] is None
    finally:
        window.destroy()


def _apply_step_moves(tree, doc):
    """Does what the sidebar does with a step move request."""

    def on_requested(
        sender,
        step_uid,
        target_workflow_uid=None,
        before_step_uid=None,
        after=False,
    ):
        step = next(
            s for w in doc.workflows for s in w.steps if s.uid == step_uid
        )
        target = next(w for w in doc.workflows if w.uid == target_workflow_uid)
        anchor = (
            next(
                s
                for w in doc.workflows
                for s in w.steps
                if s.uid == before_step_uid
            )
            if before_step_uid
            else None
        )
        source = step.workflow
        if source is not None and source is not target:
            source.set_steps([s for s in source.steps if s is not step])
        order = [s for s in target.steps if s is not step]
        if anchor is None:
            order.append(step)
        else:
            order.insert(order.index(anchor) + (1 if after else 0), step)
        target.set_steps(order)

    tree.step_move_requested.connect(on_requested, weak=False)


def _step_drop_tree():
    """Two workflows: the first has a step, the second has none."""
    doc = Doc()
    first = doc.workflows[0]
    first.name = "Source"
    second = WorkflowByStep("Empty")
    second.setup_uid = doc.setups[0].uid
    doc.add_child(second)
    step = Step(typelabel="Contour", name="Only")
    first.add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    return tree, doc, first, second, step


@pytest.mark.ui
def test_dropping_a_step_on_an_empty_workflow_moves_it_there():
    """The step must join the workflow it was dropped on.

    It used to look for a step next to the gap, find none beside the
    empty header, and take the one above instead: its own workflow's
    last step, which the move then read as "append to where it is".
    """
    tree, doc, first, second, step = _step_drop_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.step_move_requested)
        _apply_step_moves(tree, doc)
        source_row = tree.find_row(step.uid)
        empty_header = tree.find_row(second.uid)
        assert source_row is not None and empty_header is not None

        dropped = _drop(tree, source_row, empty_header)

        assert dropped is True
        assert events == [
            {
                "step_uid": step.uid,
                "target_workflow_uid": second.uid,
                "before_step_uid": None,
            }
        ]
        assert first.steps == []
        assert second.steps == [step]
    finally:
        window.destroy()


@pytest.mark.ui
def test_dropping_a_step_above_a_step_lands_before_it():
    tree, doc, _first, second, step = _step_drop_tree()
    other = Step(typelabel="Contour", name="Other")
    second.add_step(other)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.step_move_requested)
        _apply_step_moves(tree, doc)
        source_row = tree.find_row(step.uid)
        target_row = tree.find_row(other.uid)
        assert source_row is not None and target_row is not None

        _drop(tree, source_row, target_row, "top")

        assert events[0]["before_step_uid"] == other.uid
    finally:
        window.destroy()


@pytest.mark.ui
def test_the_last_row_of_a_section_appends_instead_of_marking_the_header():
    """The row after a section's last item is the next section's header.

    Treating that as "insert before the header" put the marker on a row
    that cannot hold the item. The gap is the end of the list, so the
    drop appends and the marker stays below the last item.
    """
    tree, _doc, _step, parts = _three_part_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_move_requested)
        last = tree.find_target_row(parts[-1].uid)
        first = tree.find_target_row(parts[0].uid)
        assert last is not None and first is not None
        tree.drag._dragged = first

        x = _content_x(last, tree)
        top = last.translate_coordinates(tree.tree_widget, 0, 0)
        assert top is not None
        tree.drag.on_motion(None, x, top[1] + last.get_height() - 1)

        marked = [
            row
            for row in tree.rows()
            if row.has_css_class("drop-above")
            or row.has_css_class("drop-below")
        ]
        assert marked == [last]
        assert last.has_css_class("drop-below")
        assert not last.has_css_class("drop-above")

        tree.drag.on_drop(
            None, drag_payload(first.spec), x, top[1] + last.get_height() - 1
        )

        assert events[0]["before_target_uid"] is None
    finally:
        tree.drag._dragged = None
        window.destroy()


@pytest.mark.ui
def test_hovering_a_row_that_takes_the_drag_marks_the_row_itself():
    """Over a container the marker is the row, not a line beside it.

    A part dragged onto a step or workflow goes *into* it, so the whole
    row lights up. Drawing an insertion line there said "beside this
    row", which is a different edit.
    """
    tree, doc, _source, _target = _make_two_step_tree()
    window = _mapped_tree(tree)
    try:
        part = tree.find_row(doc.all_workpieces[0].uid)
        workflow = tree.find_row(doc.workflows[0].uid)
        assert part is not None and workflow is not None
        tree.drag._dragged = part

        top = workflow.translate_coordinates(tree.tree_widget, 0, 0)
        assert top is not None
        x = _content_x(workflow, tree)
        tree.drag.on_motion(None, x, top[1] + workflow.get_height() / 2)

        assert workflow.has_css_class("drop-into")
        assert not workflow.has_css_class("drop-above")
        assert not workflow.has_css_class("drop-below")
    finally:
        tree.drag._dragged = None
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_hovering_a_part_row_does_not_offer_to_drop_inside_it():
    """A part holds nothing, so the marker must be an edge, not the row.

    Marking a part row as a container promised an edit it cannot make.
    """
    tree, _doc, _step, parts = _three_part_tree()
    window = _mapped_tree(tree)
    try:
        source = tree.find_target_row(parts[0].uid)
        target = tree.find_target_row(parts[1].uid)
        assert source is not None and target is not None
        tree.drag._dragged = source

        top = target.translate_coordinates(tree.tree_widget, 0, 0)
        assert top is not None
        x = target.row_indent(target.spec) + 20
        tree.drag.on_motion(None, x, top[1] + target.get_height() / 2)

        assert not target.has_css_class("drop-into")
        marked = [
            row
            for row in tree.rows()
            if row.has_css_class("drop-above")
            or row.has_css_class("drop-below")
        ]
        assert len(marked) == 1
    finally:
        tree.drag._dragged = None
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_reordering_parts_at_the_top_level_reaches_the_document():
    """A part dropped before another in the Parts list reorders them.

    The list belongs to the document, not to a row, so it has no parent
    row to name; the drop still has to reach the document.
    """
    doc = Doc()
    parts = [WorkPiece(name) for name in ("P1", "P2", "P3")]
    for part in parts:
        doc.add_child(part)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.content_reorder_requested)
        last = tree.find_row(parts[2].uid)
        first = tree.find_row(parts[0].uid)
        assert last is not None and first is not None

        dropped = _drop(tree, last, first, "top")

        assert dropped is True
        assert events == [
            {"source_uid": parts[2].uid, "before_uid": parts[0].uid}
        ]
    finally:
        window.destroy()


@pytest.mark.ui
def test_dropping_a_step_beside_another_joins_that_workflow():
    """A target that appears must act; the move used to be a no-op.

    The zone names the step to land before, and the workflow comes from
    that step, not from a row at the pointer.
    """
    tree, doc, first, second, step = _step_drop_tree()
    other = Step(typelabel="Contour", name="Anchor")
    second.add_step(other)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.step_move_requested)
        _apply_step_moves(tree, doc)
        source_row = tree.find_row(step.uid)
        anchor = tree.find_row(other.uid)
        assert source_row is not None and anchor is not None

        dropped = _drop(tree, source_row, anchor, "top")

        assert dropped is True
        assert events[0]["target_workflow_uid"] == second.uid
        assert events[0]["before_step_uid"] == other.uid
        assert second.steps == [step, other]
        assert first.steps == []
    finally:
        window.destroy()


@pytest.mark.ui
def test_a_rows_edge_names_the_row_itself_whatever_the_pointer_depth():
    """An edge is one place, so the pointer's x must not change it.

    Letting x choose the level at an edge made the target depend on
    where inside the row the pointer was, which is not a distinction the
    user can see.
    """
    tree, _doc, _step, parts = _three_part_tree()
    window = _mapped_tree(tree)
    try:
        first = tree.find_target_row(parts[0].uid)
        assert first is not None
        tree.drag._dragged = first
        top = first.translate_coordinates(tree.tree_widget, 0, 0)
        assert top is not None
        y = top[1] + 1
        indent = _content_x(first, tree)

        at_content = tree.drag._resolve(indent, y)
        at_edge = tree.drag._resolve(2, y)

        assert at_content is not None and at_content.before is first
        assert at_edge is not None and at_edge.before is first
    finally:
        tree.drag._dragged = None
        window.destroy()


@pytest.mark.ui
@pytest.mark.ui
def test_dropping_a_part_on_a_group_moves_it_into_the_group():
    """A group holds parts, so dropping one on it reparents that part."""
    doc = Doc()
    group = Group("G")
    doc.add_child(group)
    inside = WorkPiece("Inside")
    group.add_child(inside)
    loose = WorkPiece("Loose")
    doc.add_child(loose)
    step = Step(typelabel="Contour", name="S")
    step.set_target_uids([inside.uid, loose.uid])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.content_reorder_requested)
        source = tree.find_row(loose.uid)
        group_row = tree.find_row(group.uid)
        assert source is not None and group_row is not None
        tree.drag._dragged = source

        top = group_row.translate_coordinates(tree.tree_widget, 0, 0)
        assert top is not None
        x = _content_x(group_row, tree)
        tree.drag.on_motion(None, x, top[1] + group_row.get_height() / 2)
        assert group_row.has_css_class("drop-into")

        dropped = tree.drag.on_drop(
            None,
            drag_payload(source.spec),
            x,
            top[1] + group_row.get_height() / 2,
        )

        assert dropped is True
        assert events == [
            {
                "source_uid": loose.uid,
                "before_uid": None,
                "parent_uid": group.uid,
            }
        ]
    finally:
        tree.drag._dragged = None
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_a_pointer_on_a_parent_is_never_promoted_to_its_child():
    """A child's content starts left of the pointer on its parent.

    Comparing against the deepest level whose indent the pointer has
    passed put a drop on the group itself among the group's children.
    """
    doc = Doc()
    group = Group("G")
    doc.add_child(group)
    child = WorkPiece("Child")
    group.add_child(child)
    step = Step(typelabel="Contour", name="S")
    step.set_target_uids([child.uid])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        source = tree.find_row(child.uid)
        group_row = tree.find_row(group.uid)
        child_row = tree.find_row(child.uid)
        assert source is not None
        assert group_row is not None and child_row is not None
        tree.drag._dragged = source

        child_x = child_row.content_x(tree.tree_widget)
        assert child_x is not None
        top = group_row.translate_coordinates(tree.tree_widget, 0, 0)
        assert top is not None
        y = top[1] + group_row.get_height() / 2

        child_top = child_row.translate_coordinates(tree.tree_widget, 0, 0)
        assert child_top is not None
        on_parent = tree.drag._resolve(child_x - 1, y)
        on_child = tree.drag._resolve(child_x, child_top[1] + 1)

        assert on_parent is not None and on_parent.into
        assert on_parent.parent is group_row
        assert on_child is not None and on_child.before is child_row
    finally:
        tree.drag._dragged = None
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_the_bottom_edge_of_a_group_targets_its_first_child():
    """Under a group with children is the front of the child list.

    The marker was drawn below the group as a whole, so the only thing
    that distinguished it from "after the group" was invisible.
    """
    doc = Doc()
    group = Group("G")
    doc.add_child(group)
    child = WorkPiece("Child")
    group.add_child(child)
    loose = WorkPiece("Loose")
    doc.add_child(loose)
    step = Step(typelabel="Contour", name="S")
    step.set_target_uids([child.uid, loose.uid])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        source = tree.find_row(loose.uid)
        group_row = tree.find_row(group.uid)
        child_row = tree.find_row(child.uid)
        assert source is not None
        assert group_row is not None and child_row is not None
        tree.drag._dragged = source

        top = group_row.translate_coordinates(tree.tree_widget, 0, 0)
        assert top is not None
        zone = tree.drag._resolve(
            _content_x(group_row, tree), top[1] + group_row.get_height() - 1
        )

        assert zone is not None
        assert zone.parent is group_row
        assert zone.before is child_row
    finally:
        tree.drag._dragged = None
        tree.clear_drop_markers()
        window.destroy()


def _grouped_tree():
    """One group with two children, plus a part outside it."""
    doc = Doc()
    group = Group("G")
    doc.add_child(group)
    inside = [WorkPiece(name) for name in ("A", "B")]
    for part in inside:
        group.add_child(part)
    loose = WorkPiece("Loose")
    doc.add_child(loose)
    step = Step(typelabel="Contour", name="S")
    step.set_target_uids([*(p.uid for p in inside), loose.uid])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    return tree, doc, group, inside, loose


@pytest.mark.ui
def test_a_part_can_be_dropped_between_a_groups_children():
    """A gap inside a group's child list must offer a target.

    The zone names the group, and the part's current owner is the
    document, so comparing the two owners refused every such drop.
    """
    tree, _doc, group, inside, loose = _grouped_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.content_reorder_requested)
        source = tree.find_row(loose.uid)
        second = tree.find_row(inside[1].uid)
        assert source is not None and second is not None
        tree.drag._dragged = source

        top = second.translate_coordinates(tree.tree_widget, 0, 0)
        assert top is not None
        x = _content_x(second, tree)
        tree.drag.on_motion(None, x, top[1] + 1)

        marked = [
            row for row in tree.rows() if row.has_css_class("drop-above")
        ]
        assert marked == [second], "no marker appeared inside the group"

        dropped = tree.drag.on_drop(
            None, drag_payload(source.spec), x, top[1] + 1
        )

        assert dropped is True
        assert events == [
            {
                "source_uid": loose.uid,
                "before_uid": inside[1].uid,
                "parent_uid": group.uid,
            }
        ]
    finally:
        tree.drag._dragged = None
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_groups_can_be_reordered():
    """A group is a content item, so it drags like one."""
    doc = Doc()
    first = Group("G1")
    doc.add_child(first)
    first.add_child(WorkPiece("A"))
    second = Group("G2")
    doc.add_child(second)
    second.add_child(WorkPiece("B"))
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.content_reorder_requested)
        moved = tree.find_row(second.uid)
        anchor = tree.find_row(first.uid)
        assert moved is not None and anchor is not None

        dropped = _drop(tree, moved, anchor, "top")

        assert dropped is True
        assert events == [{"source_uid": second.uid, "before_uid": first.uid}]
    finally:
        window.destroy()


@pytest.mark.ui
def test_a_group_dropped_on_a_step_assigns_it_intact():
    """A step takes a group as one target rather than flattening it.

    The group keeps its place in the Parts section; the step gains one
    target uid, so the assignment survives the group being reorganized.
    """
    doc = Doc()
    group = Group("G")
    doc.add_child(group)
    group.add_child(WorkPiece("A"))
    step = Step(typelabel="Contour", name="S")
    doc.workflows[0].add_step(step)
    step.set_target_uids([])
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_assignment_requested)
        source = tree.find_row(group.uid)
        step_row = tree.find_row(step.uid)
        assert source is not None and step_row is not None

        dropped = _drop(tree, source, step_row, "middle")

        assert dropped is True
        assert events == [
            {
                "workflow": doc.workflows[0],
                "step": step,
                "target_uid": group.uid,
                "before_target_uid": None,
            }
        ]
        # The group stays a document item; only the step's list changed.
        assert group in doc.content_items
    finally:
        tree.clear_drop_markers()
        window.destroy()


def test_a_group_already_on_a_step_offers_no_second_target():
    """Assigning the same group twice would only duplicate one uid."""
    doc = Doc()
    group = Group("G")
    doc.add_child(group)
    group.add_child(WorkPiece("A"))
    step = Step(typelabel="Contour", name="S")
    doc.workflows[0].add_step(step)
    step.set_target_uids([group.uid])
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        source = tree.find_row(group.uid)
        step_row = tree.find_row(step.uid)
        assert source is not None and step_row is not None
        tree.drag._dragged = source

        top = step_row.translate_coordinates(tree.tree_widget, 0, 0)
        assert top is not None
        zone = tree.drag._resolve(
            _content_x(step_row, tree),
            top[1] + step_row.get_height() / 2,
        )
        assert source.can_land(zone) is False
    finally:
        tree.drag._dragged = None
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_a_group_offers_no_target_inside_itself():
    """A group dropped on its own row would hang below itself.

    The group's own row is a container, so it accepts the dragged kind
    unless the drop is refused explicitly. Accepting it detaches the
    group from the document and re-attaches it under itself.
    """
    doc = Doc()
    outer = Group("Outer")
    doc.add_child(outer)
    inner = Group("Inner")
    outer.add_child(inner)
    inner.add_child(WorkPiece("A"))
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        source = tree.find_row(outer.uid)
        own_row = tree.find_row(outer.uid)
        child_row = tree.find_row(inner.uid)
        assert source is not None
        assert own_row is not None and child_row is not None
        tree.drag._dragged = source
        events = _captured(tree.content_reorder_requested)

        for row in (own_row, child_row):
            top = row.translate_coordinates(tree.tree_widget, 0, 0)
            assert top is not None
            x = _content_x(row, tree)
            y = top[1] + row.get_height() / 2

            tree.drag.on_motion(None, x, y)
            assert not row.has_css_class("drop-into")
            assert (
                tree.drag.on_drop(None, drag_payload(source.spec), x, y)
                is False
            )

        assert events == []
        assert outer.parent is doc
        assert inner in outer.children
    finally:
        tree.drag._dragged = None
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_a_part_does_not_reorder_across_sections():
    """Parts and Operations are both top level, but not one list.

    A row's owner row is None in both, so comparing owners alone made
    the edge of a workflow row look like a gap in the Parts list.
    """
    doc = Doc()
    first = WorkPiece("First")
    second = WorkPiece("Second")
    doc.add_child(first)
    doc.add_child(second)
    step = Step(typelabel="Contour", name="S")
    step.set_target_uids([second.uid])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.content_reorder_requested)
        moved = tree.find_row(first.uid)
        workflow = tree.find_row(doc.workflows[0].uid)
        assert moved is not None and workflow is not None

        assert _drop(tree, moved, workflow, "top") is False

        assert events == []
        assert doc.content_items == [first, second]
    finally:
        window.destroy()


@pytest.mark.ui
def test_a_feature_row_keeps_its_dimmed_style():
    """Feature rows are drawn smaller and dimmer than their part.

    The kind selected that styling, and the row classes took over from
    the kind without a class to carry it, so the rows lost it.
    """
    doc = Doc()
    part = WorkPiece("Part")
    doc.add_child(part)
    geometry = Geometry()
    geometry.move_to(0, 0)
    geometry.line_to(10, 0)
    geometry.line_to(10, 10)
    geometry.line_to(0, 10)
    geometry.close_path()
    part._edited_boundaries = geometry
    tree = DocumentTree()
    tree.set_doc(doc)
    row = tree.find_row(part.uid)
    assert row is not None
    tree.expand(part.uid)

    feature_rows = [
        candidate
        for candidate in tree.rows()
        if candidate.spec.kind == "feature"
    ]
    assert feature_rows
    assert all(row.has_css_class("rf-feature") for row in feature_rows)


@pytest.mark.ui
def test_a_part_falls_between_two_parts_of_a_step_at_that_position():
    """A positioned drop into a step changes the step's part list.

    A step keeps an ordered list of uids, not children, so routing the
    drop through the content-reorder command made it return early: the
    marker drew, the drop reported success, and nothing changed.
    """
    doc = Doc()
    first = WorkPiece("First")
    third = WorkPiece("Third")
    loose = WorkPiece("Loose")
    for part in (first, third, loose):
        doc.add_child(part)
    step = Step(typelabel="Contour", name="S")
    step.set_target_uids([first.uid, third.uid])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_move_requested)
        content_events = _captured(tree.content_reorder_requested)
        moved = tree.find_row(loose.uid)
        anchor = tree.find_target_row(third.uid)
        assert moved is not None and anchor is not None

        assert _drop(tree, moved, anchor, "top") is True

        assert content_events == []
        assert events == [
            {
                "target_uid": loose.uid,
                "source_step_uid": None,
                "target_step_uid": step.uid,
                "before_target_uid": third.uid,
            }
        ]
    finally:
        window.destroy()


@pytest.mark.ui
def test_a_part_dropped_below_a_steps_last_part_appends():
    """The end of a step's list is a position, like any other."""
    doc = Doc()
    first = WorkPiece("First")
    loose = WorkPiece("Loose")
    for part in (first, loose):
        doc.add_child(part)
    step = Step(typelabel="Contour", name="S")
    step.set_target_uids([first.uid])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_move_requested)
        moved = tree.find_row(loose.uid)
        last = tree.find_target_row(first.uid)
        assert moved is not None and last is not None

        assert _drop(tree, moved, last, "bottom") is True

        assert events[0]["before_target_uid"] is None
        assert events[0]["target_step_uid"] == step.uid
    finally:
        window.destroy()


@pytest.mark.ui
def test_a_workflow_header_offers_no_position_past_its_own_children():
    """The lower half of an expanded header is inside its block.

    The gap under the header is only shared with the child list at the
    row's edges. Lower down, resolving "in front of the next workflow"
    skips over every step in between, so the line appeared at the far
    end of the block while the pointer was on the header.
    """
    doc = Doc()
    part = WorkPiece("Part")
    doc.add_child(part)
    workflows = [doc.workflows[0]]
    workflows[0].name = "First"
    for name in ("Second", "Third"):
        workflow = WorkflowByStep(name)
        workflow.setup_uid = doc.setups[0].uid
        doc.add_child(workflow)
        workflows.append(workflow)
    for workflow in workflows:
        step = Step(typelabel="Contour", name=f"{workflow.name} step")
        step.set_target_uids([part.uid])
        workflow.add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        source = tree.find_row(workflows[2].uid)
        header = tree.find_row(workflows[0].uid)
        assert source is not None and header is not None
        tree.drag._dragged = source

        top = header.translate_coordinates(tree.tree_widget, 0, 0)
        assert top is not None
        x = _content_x(header, tree)
        y = top[1] + header.get_height() * 0.75

        assert tree.drag.zone_at(x, y) is None

        tree.drag.on_motion(None, x, y)
        assert not any(
            row.has_css_class("drop-above")
            or row.has_css_class("drop-below")
            or row.has_css_class("drop-into")
            for row in tree.rows()
        )
    finally:
        tree.drag._dragged = None
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_a_collapsed_workflow_header_names_the_next_workflow():
    """A collapsed workflow is adjacent to the gap itself.

    Nothing sits between its header and the next workflow, so the
    position "before that workflow" is exactly where the pointer is.
    """
    doc = Doc()
    part = WorkPiece("Part")
    doc.add_child(part)
    workflows = [doc.workflows[0]]
    workflows[0].name = "First"
    for name in ("Second", "Third"):
        workflow = WorkflowByStep(name)
        workflow.setup_uid = doc.setups[0].uid
        doc.add_child(workflow)
        workflows.append(workflow)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        for workflow in workflows:
            row = tree.find_row(workflow.uid)
            assert row is not None
            tree.on_twisty_toggled(row.spec)

        source = tree.find_row(workflows[2].uid)
        header = tree.find_row(workflows[0].uid)
        assert source is not None and header is not None
        tree.drag._dragged = source

        top = header.translate_coordinates(tree.tree_widget, 0, 0)
        assert top is not None
        y = top[1] + header.get_height() * 0.75
        zone = tree.drag.zone_at(_content_x(header, tree), y)

        assert zone is not None
        assert zone.before is tree.find_row(workflows[1].uid)
    finally:
        tree.drag._dragged = None
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_a_workflow_dropped_past_the_last_row_appends():
    """The end of the list is reachable by dragging a workflow there."""
    tree, doc, first, _second = _two_workflow_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.workflow_reorder_requested)
        _apply_workflow_reorders(tree, doc)
        moved = tree.find_row(first.uid)
        assert moved is not None

        last_row = list(tree.rows())[-1]
        bottom = last_row.translate_coordinates(tree.tree_widget, 0, 0)
        assert bottom is not None
        x = _content_x(last_row, tree)
        y = bottom[1] + last_row.get_height() + 20

        assert tree.drag.on_drop(None, drag_payload(moved.spec), x, y) is True
        assert events == [{"source_uid": first.uid, "before_uid": None}]
        assert [w.name for w in doc.workflows] == ["Second", "First"]
    finally:
        tree.drag._dragged = None
        window.destroy()


@pytest.mark.ui
def test_a_part_offers_a_position_outside_the_group_it_is_in():
    """Leaving a group is a position the Parts list offers.

    A position was compared against the list the item already lives in,
    so every gap outside the group looked like a different list and the
    whole drag was refused: a part could be dragged into a group but
    never back out.
    """
    doc = Doc()
    group = Group("Group")
    doc.add_child(group)
    inner = WorkPiece("Inner")
    group.add_child(inner)
    top = WorkPiece("Top")
    doc.add_child(top)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.content_reorder_requested)
        moved = tree.find_row(inner.uid)
        anchor = tree.find_row(top.uid)
        assert moved is not None and anchor is not None
        tree.drag._dragged = moved

        zone = tree.drag._resolve(*_point(anchor, tree, "top"))
        assert zone is not None
        assert moved.can_land(zone)

        assert _drop(tree, moved, anchor, "top") is True
        assert events == [
            {
                "source_uid": inner.uid,
                "before_uid": top.uid,
                "parent_uid": "section:parts",
            }
        ]
    finally:
        tree.drag._dragged = None
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.asyncio
@pytest.mark.ui
async def test_a_part_dragged_out_of_a_group_moves_to_the_parts_list(
    doc_editor,
):
    """The whole gesture: drag out of a group, drop on a top-level part.

    The tree names the section as the parent, since no row stands for
    the document. The sidebar resolves that to the document's own list,
    so the part is reparented out of the group instead of being
    reordered inside it, which is what made the drag look ignored.
    """
    doc = doc_editor.doc
    group = Group("Group")
    doc.add_child(group)
    inner = WorkPiece("Inner")
    group.add_child(inner)
    top = WorkPiece("Top")
    doc.add_child(top)
    sidebar = Sidebar(doc_editor)
    sidebar.set_doc(doc)
    tree = sidebar.tree
    window = Gtk.Window()
    window.set_default_size(320, 480)
    window.set_child(sidebar)
    window.present()
    _pump()
    try:
        moved = tree.find_row(inner.uid)
        anchor = tree.find_row(top.uid)
        assert moved is not None and anchor is not None

        assert _drop(tree, moved, anchor, "top") is True

        assert inner.parent is doc
        assert inner not in group.children
        assert [item.name for item in doc.content_items] == [
            "Group",
            "Inner",
            "Top",
        ]

        doc.history_manager.undo()
        assert inner.parent is group
    finally:
        window.destroy()


@pytest.mark.ui
def test_the_target_does_not_jump_back_under_a_groups_last_child():
    """Pointing further down never moves the marker back up.

    Part ``a``, group ``b`` holding ``c`` and ``d``, part ``e``. The gap
    under ``d`` is shared by two positions: the end of ``b``'s list and
    the space in front of ``e``. Further down, the second is meant. A
    comparison by immediate owner saw a group row above and a top-level
    row below, called them different lists, and reset the target to
    appending inside ``b`` — so the marker slid back under ``d``.
    """
    doc = Doc()
    labels = {}
    for name in ("a", "e"):
        part = WorkPiece(name)
        labels[name] = part
        doc.add_child(part)
        if name == "a":
            group = Group("b")
            doc.add_child(group)
            for child in ("c", "d"):
                inner = WorkPiece(child)
                labels[child] = inner
                group.add_child(inner)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        source = tree.find_row(labels["a"].uid)
        child_d = tree.find_row(labels["d"].uid)
        part_e = tree.find_row(labels["e"].uid)
        assert (
            source is not None and child_d is not None and part_e is not None
        )
        tree.drag._dragged = source

        top = child_d.translate_coordinates(tree.tree_widget, 0, 0)
        assert top is not None
        x = _content_x(child_d, tree)
        height = child_d.get_height()

        # Walk down over d's bottom edge and the space below it. Once
        # the target has moved on to "in front of e" it must stay there;
        # a comparison by immediate owner made it slide back under d.
        seen = []
        for offset in range(-8, 40):
            zone = tree.drag._resolve(x, top[1] + height + offset)
            assert zone is not None, f"no zone at {offset:+d}"
            seen.append((offset, zone))

        under_d = [o for o, z in seen if z.tail is child_d]
        assert under_d, "the end of the group's list was never offered"

        above_e = [o for o, z in seen if z.before is part_e]
        assert above_e, "the space in front of e was never offered"

        # Once "in front of e" is reached going down, nothing later may
        # fall back to the group's list. The walk stops at the next
        # section, which is a different list entirely.
        first_e = min(above_e)
        for offset, zone in seen:
            if offset < first_e:
                continue
            if zone.before is not None and zone.before.spec.kind == "section":
                break
            assert zone.before is part_e or zone.tail is part_e, (
                f"at {offset:+d} the marker jumped back: {zone}"
            )
    finally:
        tree.drag._dragged = None
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_a_group_can_land_between_another_groups_children():
    """A position inside a group is a move into it, not elsewhere.

    Only the header offered "into"; every gap among the target's
    children was compared against the list the dragged group already
    lives in, which is a different list, so the drag was refused.
    """
    doc = Doc()
    target = Group("Target")
    doc.add_child(target)
    first = WorkPiece("x")
    second = WorkPiece("y")
    target.add_child(first)
    target.add_child(second)
    source = Group("Source")
    doc.add_child(source)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        moved = tree.find_row(source.uid)
        anchor = tree.find_row(first.uid)
        assert moved is not None and anchor is not None
        tree.drag._dragged = moved

        zone = tree.drag._resolve(*_point(anchor, tree, "top"))
        assert zone is not None
        assert moved.can_land(zone), "the gap before the first child refused"

        zone = tree.drag._resolve(*_point(anchor, tree, "bottom"))
        assert zone is not None
        assert moved.can_land(zone), "the gap after the first child refused"
    finally:
        tree.drag._dragged = None
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.asyncio
@pytest.mark.ui
async def test_a_group_dragged_into_another_group_moves_there(doc_editor):
    """The whole gesture: drop a group on another group's child.

    The request names the target group, and the document reparents the
    dragged group at the position that was pointed at.
    """
    doc = doc_editor.doc
    target = Group("Target")
    doc.add_child(target)
    first = WorkPiece("x")
    target.add_child(first)
    source = Group("Source")
    doc.add_child(source)
    sidebar = Sidebar(doc_editor)
    sidebar.set_doc(doc)
    tree = sidebar.tree
    window = Gtk.Window()
    window.set_default_size(320, 480)
    window.set_child(sidebar)
    window.present()
    _pump()
    try:
        moved = tree.find_row(source.uid)
        anchor = tree.find_row(first.uid)
        assert moved is not None and anchor is not None

        assert _drop(tree, moved, anchor, "top") is True

        assert source.parent is target
        assert target.children == [source, first]
    finally:
        window.destroy()


@pytest.mark.ui
def test_a_group_dropped_on_a_workflow_assigns_it_to_every_step():
    """A workflow takes a group as one target for all of its steps."""
    doc = Doc()
    group = Group("G")
    doc.add_child(group)
    group.add_child(WorkPiece("A"))
    workflow = doc.workflows[0]
    first = Step(typelabel="Contour", name="One")
    second = Step(typelabel="Contour", name="Two")
    workflow.add_step(first)
    workflow.add_step(second)
    first.set_target_uids([])
    second.set_target_uids([])
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_assignment_requested)
        source = tree.find_row(group.uid)
        workflow_row = tree.find_row(workflow.uid)
        assert source is not None and workflow_row is not None

        dropped = _drop(tree, source, workflow_row, "middle")

        assert dropped is True
        assert events == [
            {
                "workflow": workflow,
                "step": None,
                "target_uid": group.uid,
                "before_target_uid": None,
            }
        ]
        assert group in doc.content_items
    finally:
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_a_group_target_row_shows_no_expander():
    """A group target is one row; there is nothing beneath it to open."""
    doc = Doc()
    group = Group("G")
    doc.add_child(group)
    group.add_child(WorkPiece("A"))
    group.add_child(WorkPiece("B"))
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="S")
    workflow.add_step(step)
    step.set_target_uids([group.uid])
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        row = tree.find_target_row(group.uid)
        assert row is not None
        assert row.spec.has_children is False
        # The twisty exists for every foldable row kind, but a row
        # with no children leaves it insensitive and invisible.
        assert row._twisty is None or row._twisty.get_opacity() == 0
        assert row._twisty is None or not row._twisty.get_sensitive()

        labels = [r.spec.label for r in tree.rows() if r.spec.kind == "target"]
        assert labels == ["G"]
    finally:
        window.destroy()


@pytest.mark.ui
def test_a_group_drops_on_a_step_that_already_has_targets():
    """A step with targets still takes a group as an assignment.

    The step's targets sit in the list a drop resolves against, so a
    pointer among them names a position rather than the row itself.
    That position is an assignment, not an insertion: a step holds uids
    and has no children to insert into.
    """
    doc = Doc()
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="S")
    workflow.add_step(step)
    existing = WorkPiece("Existing")
    doc.add_child(existing)
    step.set_target_uids([existing.uid])
    group = Group("G")
    doc.add_child(group)
    group.add_child(WorkPiece("A"))
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_assignment_requested)
        reorders = _captured(tree.content_reorder_requested)
        source = tree.find_row(group.uid)
        existing_row = tree.find_target_row(existing.uid)
        assert source is not None and existing_row is not None

        # Dropped just under the target the step already has, which is
        # a position inside the step's list rather than the step row.
        x, y = _point(existing_row, tree, "bottom")
        dropped = tree.drag.on_drop(None, drag_payload(source.spec), x, y)

        assert dropped is True
        assert reorders == []
        assert events == [
            {
                "workflow": workflow,
                "step": step,
                "target_uid": group.uid,
                "before_target_uid": None,
            }
        ]
        assert group in doc.content_items
    finally:
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_a_group_joins_a_step_at_the_position_it_was_dropped():
    """A drop among a step's targets names where the group goes.

    A step's list is a uid list, so a position in it is meaningful even
    though the rows are not children of the step. The request carries
    the anchor, so the group is inserted there rather than appended.
    """
    doc = Doc()
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="S")
    workflow.add_step(step)
    first, second, third = (WorkPiece(n) for n in ("A", "B", "C"))
    for wp in (first, second, third):
        doc.add_child(wp)
    step.set_target_uids([first.uid, second.uid, third.uid])
    group = Group("G")
    doc.add_child(group)
    group.add_child(WorkPiece("X"))
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_assignment_requested)
        source = tree.find_row(group.uid)
        second_row = tree.find_target_row(second.uid)
        assert source is not None and second_row is not None

        # The top edge of B means "in front of B".
        x, y = _point(second_row, tree, "top")
        dropped = tree.drag.on_drop(None, drag_payload(source.spec), x, y)

        assert dropped is True
        assert events == [
            {
                "workflow": workflow,
                "step": step,
                "target_uid": group.uid,
                "before_target_uid": second.uid,
            }
        ]
    finally:
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_a_group_appends_to_a_step_when_nothing_is_below_it():
    """A drop past the last target carries no anchor, so it appends."""
    doc = Doc()
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="S")
    workflow.add_step(step)
    only = WorkPiece("Only")
    doc.add_child(only)
    step.set_target_uids([only.uid])
    group = Group("G")
    doc.add_child(group)
    group.add_child(WorkPiece("X"))
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_assignment_requested)
        source = tree.find_row(group.uid)
        only_row = tree.find_target_row(only.uid)
        assert source is not None and only_row is not None

        x, y = _point(only_row, tree, "bottom")
        dropped = tree.drag.on_drop(None, drag_payload(source.spec), x, y)

        assert dropped is True
        assert events == [
            {
                "workflow": workflow,
                "step": step,
                "target_uid": group.uid,
                "before_target_uid": None,
            }
        ]
    finally:
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_a_dropped_group_lands_where_the_drop_named():
    """The sidebar handler honours the anchor rather than appending.

    This is the whole gesture: the tree reports the drop position, and
    the step's list must end up in that order, with the group as one
    entry rather than its parts.
    """
    doc = Doc()
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="S")
    workflow.add_step(step)
    a, b, c = (WorkPiece(n) for n in ("A", "B", "C"))
    for wp in (a, b, c):
        doc.add_child(wp)
    step.set_target_uids([a.uid, b.uid, c.uid])
    group = Group("G")
    doc.add_child(group)
    group.add_child(WorkPiece("X"))

    editor = MagicMock()
    editor.doc = doc
    editor.step.set_step_targets = lambda s, uids: s.set_target_uids(uids)
    sidebar = Sidebar(editor)
    sidebar.set_doc(doc)

    sidebar._on_target_assignment_requested(
        None, workflow, step, group.uid, b.uid
    )

    names = []
    for uid in step.target_uids:
        item = doc.find_descendant_by_uid(uid)
        assert item is not None, uid
        names.append(item.name)
    assert names == ["A", "G", "B", "C"]


@pytest.mark.ui
def test_a_part_run_by_another_step_still_joins_this_step():
    """A part another step runs can still be added to a second step.

    Coverage must be the step's own: a workflow that already runs a
    part must not make the part look assigned to every step in it.
    """
    tree, doc, _source, target = _make_two_step_tree()
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_assignment_requested)
        part_row = tree.find_row(doc.all_workpieces[0].uid)
        step_row = tree.find_row(target.uid)
        assert part_row is not None and step_row is not None

        assert _drop(tree, part_row, step_row) is True

        assert events == [
            {
                "workflow": doc.workflows[0],
                "step": target,
                "target_uid": part_row.spec.uid,
            }
        ]
    finally:
        window.destroy()


@pytest.mark.ui
def test_a_part_inside_a_targeted_group_cannot_be_added_again():
    """A part the step already runs through its group is refused."""
    doc = Doc()
    group = Group("G")
    doc.add_child(group)
    part = WorkPiece("A")
    group.add_child(part)
    step = Step(typelabel="Contour", name="S")
    doc.workflows[0].add_step(step)
    step.set_targets([StepTarget(group.uid)])
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        events = _captured(tree.target_assignment_requested)
        tree.expand(group.uid)
        part_row = tree.find_row(part.uid)
        step_row = tree.find_row(step.uid)
        assert part_row is not None and step_row is not None

        assert _drop(tree, part_row, step_row) is False
        assert events == []
    finally:
        window.destroy()


@pytest.mark.ui
def test_moving_a_scoped_target_to_another_step_keeps_its_scope():
    """A scoped target keeps the source layer it runs when it moves."""
    doc = Doc()
    workflow = doc.workflows[0]
    inside = Step(typelabel="Contour", name="Inside")
    outside = Step(typelabel="Contour", name="Outside")
    workflow.add_step(inside)
    workflow.add_step(outside)
    inside.set_targets([StepTarget("block", ("INSIDE",))])
    outside.set_targets([StepTarget("other", ("OUTSIDE",))])

    editor = MagicMock()
    editor.doc = doc
    editor.history_manager = doc.history_manager
    editor.step = StepCmd(editor)
    sidebar = Sidebar(editor)
    sidebar.set_doc(doc)

    sidebar._on_target_move_requested(
        None,
        target_uid="block",
        source_step_uid=inside.uid,
        target_step_uid=outside.uid,
        before_target_uid="other",
    )

    assert outside.targets == [
        StepTarget("block", ("INSIDE",)),
        StepTarget("other", ("OUTSIDE",)),
    ]
    assert inside.targets == []

    doc.history_manager.undo()

    assert inside.targets == [StepTarget("block", ("INSIDE",))]
    assert outside.targets == [StepTarget("other", ("OUTSIDE",))]
