# flake8: noqa: E402
"""UI tests for dragging parts and workpieces in the document tree.

A part could only be reordered within the step it already belonged to;
moving it between steps required deleting it and dragging it back in
from Parts. Dropping it on another step is now a move.
"""

import time

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

import pytest
from gi.repository import GLib, Gtk

from rayforge.core.doc import Doc
from rayforge.core.step import Step
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.document_tree import DocumentTree
from rayforge.doceditor.tree.part_node import PartNode
from rayforge.doceditor.tree.step_node import StepNode
from rayforge.doceditor.tree.workflow_node import WorkflowNode
from rayforge.doceditor.tree.workpiece_node import WorkPieceNode


def _make_two_step_tree() -> tuple[DocumentTree, Doc, Step, Step]:
    doc = Doc()
    first = WorkPiece("First")
    second = WorkPiece("Second")
    doc.add_child(first)
    doc.add_child(second)
    source = Step(typelabel="Contour", name="Source")
    source.set_workpiece_uids([first.uid])
    target = Step(typelabel="Contour", name="Target")
    target.set_workpiece_uids([second.uid])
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


def _dropped_events(tree: DocumentTree) -> list[dict]:
    events: list[dict] = []

    def on_moved(
        sender, source_step, target_step, workpiece_uid, target_index
    ):
        events.append(
            {
                "source_step": source_step,
                "target_step": target_step,
                "workpiece_uid": workpiece_uid,
                "target_index": target_index,
            }
        )

    tree.step_part_moved.connect(on_moved, weak=False)
    return events


@pytest.mark.ui
def test_dropping_a_part_on_another_step_requests_a_move():
    tree, _doc, source, target = _make_two_step_tree()
    events = _dropped_events(tree)
    part_row = tree.find_part_row(source.workpiece_uids[0])
    target_row = tree.find_part_row(target.workpiece_uids[0])
    assert part_row is not None and target_row is not None

    dropped = tree.drag.on_part_drop(None, part_row, 0, 0, target_row)

    assert dropped is True
    assert events == [
        {
            "source_step": source,
            "target_step": target,
            "workpiece_uid": part_row.spec.uid,
            "target_index": 0,
        }
    ]


@pytest.mark.ui
def test_dropping_a_part_below_a_row_inserts_after_it():
    tree, _doc, source, target = _make_two_step_tree()
    window = _mapped_tree(tree)
    try:
        events = _dropped_events(tree)
        part_row = tree.find_part_row(source.workpiece_uids[0])
        target_row = tree.find_part_row(target.workpiece_uids[0])
        assert part_row is not None and target_row is not None
        height = target_row.get_height()
        assert height > 0

        tree.drag.on_part_drop(None, part_row, 0, height - 1, target_row)

        assert events[0]["target_index"] == 1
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
    step.set_workpiece_uids([first.uid, second.uid])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    window = _mapped_tree(tree)
    try:
        changes: list[list[str]] = []

        def on_changed(sender, step, workpiece_uids):
            changes.append(list(workpiece_uids))

        tree.step_parts_changed.connect(on_changed, weak=False)
        first_row = tree.find_part_row(first.uid)
        second_row = tree.find_part_row(second.uid)
        assert first_row is not None and second_row is not None

        # Dragging the first part below the second one reverses the
        # list; dragging the second below the first would leave it as
        # it is, which proves nothing.
        dropped = tree.drag.on_part_drop(
            None, first_row, 0, second_row.get_height() - 1, second_row
        )

        assert dropped is True
        assert changes == [[second.uid, first.uid]]
    finally:
        window.destroy()


@pytest.mark.ui
def test_dropping_a_part_onto_a_step_row_appends_it():
    tree, _doc, source, target = _make_two_step_tree()
    events = _dropped_events(tree)
    part_row = tree.find_part_row(source.workpiece_uids[0])
    step_row = tree.find_row(target.uid)
    assert part_row is not None and step_row is not None

    dropped = tree.drag.on_part_step_drop(None, part_row, 0, 0, step_row)

    assert dropped is True
    assert events[0]["target_step"] is target
    assert events[0]["target_index"] == len(target.workpiece_uids)


@pytest.mark.ui
def test_dropping_a_part_onto_its_own_step_row_is_a_noop():
    tree, _doc, source, _target = _make_two_step_tree()
    events = _dropped_events(tree)
    part_row = tree.find_part_row(source.workpiece_uids[0])
    step_row = tree.find_row(source.uid)
    assert part_row is not None and step_row is not None

    dropped = tree.drag.on_part_step_drop(None, part_row, 0, 0, step_row)

    assert dropped is False
    assert events == []


@pytest.mark.ui
def test_only_one_row_is_marked_while_a_drag_moves():
    tree, doc, _source, _target = _make_two_step_tree()
    workflow_row = tree.find_row(doc.workflows[0].uid)
    tree_row = tree.find_row(_target.uid)
    assert workflow_row is not None and tree_row is not None

    tree.drag.on_assign_motion(None, 0, 1, workflow_row)
    tree.drag.on_assign_motion(None, 0, 1, tree_row)

    assert not workflow_row.has_css_class("drop-into")
    assert tree_row.has_css_class("drop-into")


@pytest.mark.ui
def test_clearing_markers_leaves_every_row_unmarked():
    tree, doc, _source, _target = _make_two_step_tree()
    workflow_row = tree.find_row(doc.workflows[0].uid)
    assert workflow_row is not None

    tree.drag.on_assign_motion(None, 0, 1, workflow_row)
    tree.clear_drop_markers()

    assert not workflow_row.has_css_class("drop-into")


@pytest.mark.ui
def test_dragging_a_workpiece_still_assigns_it():
    tree, doc, _source, _target = _make_two_step_tree()
    workflow = doc.workflows[0]
    workpiece_row = tree.find_row(doc.all_workpieces[0].uid)
    workflow_row = tree.find_row(workflow.uid)
    assert workpiece_row is not None and workflow_row is not None

    dropped = tree.drag.on_assignment_drop(
        None, workpiece_row, 0, 0, workflow_row
    )

    assert dropped is True


@pytest.mark.ui
def test_every_drop_target_accepts_a_real_row_type():
    """A drop target must name a type GTK can match against a drag.

    GTK matches a target against the dragged value's own type. The tree
    once keyed two targets on the base ``NodeRow``, so the target never
    fired: the drag showed an icon but no row ever highlighted. Naming a
    concrete row class is what makes the target reachable.
    """
    tree, _doc, _source, _target = _make_two_step_tree()
    wanted = {
        "workpiece": {WorkPieceNode},
        "workflow": {WorkflowNode, StepNode, WorkPieceNode},
        "step": {StepNode, PartNode},
        "part": {PartNode},
    }
    for row in tree.rows():
        expected = wanted.get(row.spec.kind)
        if expected is None:
            continue
        actual = set()
        for controller in row.observe_controllers():
            if not isinstance(controller, Gtk.DropTarget):
                continue
            gtypes = controller.get_gtypes() or ()
            actual.update(gtype.pytype for gtype in gtypes)
        assert actual == expected, (
            f"{row.spec.kind} row accepts {actual}, expected {expected}"
        )


@pytest.mark.ui
def test_the_workflow_marker_falls_after_its_steps():
    """Dropping below a workflow means after its steps, not after its
    header. An unfolded workflow owns the rows beneath it, so the marker
    belongs under the last of them.
    """
    tree, doc, _source, _target = _make_two_step_tree()
    window = _mapped_tree(tree)
    try:
        workflow = doc.workflows[0]
        row = tree.find_row(workflow.uid)
        assert row is not None
        height = row.get_height()
        assert height > 0

        tree.drag.on_reorder_motion(None, 0, height - 1, row)

        marked = [
            candidate
            for candidate in tree.rows()
            if candidate.has_css_class("drop-below")
        ]
        assert len(marked) == 1
        assert marked[0].spec.depth > row.spec.depth, (
            "the marker landed on the header of an unfolded workflow"
        )
        tree.clear_drop_markers()
    finally:
        window.destroy()


def _three_part_tree():
    """A step holding three parts, in order, plus a mapped window."""
    doc = Doc()
    parts = []
    for name in ("P1", "P2", "P3"):
        part = WorkPiece(name)
        doc.add_child(part)
        parts.append(part)
    step = Step(typelabel="Contour", name="S")
    step.set_workpiece_uids([part.uid for part in parts])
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
    tree, doc, _step, parts = _three_part_tree()
    window = _mapped_tree(tree)
    try:
        orders: list[list[str]] = []
        names = {part.uid: part.name for part in doc.all_workpieces}
        tree.step_parts_changed.connect(
            lambda sender, step, workpiece_uids: orders.append(
                [names[uid] for uid in workpiece_uids]
            ),
            weak=False,
        )
        last = tree.find_part_row(parts[2].uid)
        first = tree.find_part_row(parts[0].uid)
        assert last is not None and first is not None

        dropped = tree.drag.on_step_drop(None, last, 0, 1, first)

        assert dropped is True
        assert orders == [["P3", "P1", "P2"]]
    finally:
        window.destroy()


@pytest.mark.ui
def test_a_dragged_part_marks_the_edge_of_a_part_row():
    """Over a part row the marker is an edge, not the whole step."""
    tree, _doc, _step, parts = _three_part_tree()
    window = _mapped_tree(tree)
    try:
        first = tree.find_part_row(parts[0].uid)
        assert first is not None
        height = first.get_height()
        assert height > 0

        tree.drag.on_step_motion(None, 0, 1, first)
        assert first.has_css_class("drop-above")

        tree.drag.on_step_motion(None, 0, height - 1, first)
        assert first.has_css_class("drop-below")
        assert not any(row.has_css_class("drop-into") for row in tree.rows())
    finally:
        tree.clear_drop_markers()
        window.destroy()


@pytest.mark.ui
def test_leaving_a_target_clears_the_marker():
    """GTK's leave signal passes only the target.

    A handler that also expected the row raised, GTK swallowed it, and
    the highlight stayed on screen for the rest of the session.
    """
    tree, _doc, step, _parts = _three_part_tree()
    row = tree.find_row(step.uid)
    assert row is not None
    tree.drag._mark(row, "drop-into")
    assert row.has_css_class("drop-into")

    tree.drag.on_leave(None)

    assert not row.has_css_class("drop-into")
