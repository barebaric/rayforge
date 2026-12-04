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

    dropped = tree._drag._on_part_drop(None, part_row, 0, 0, target_row)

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

        tree._drag._on_part_drop(None, part_row, 0, height - 1, target_row)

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
        dropped = tree._drag._on_part_drop(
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

    dropped = tree._drag._on_part_step_drop(None, part_row, 0, 0, step_row)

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

    dropped = tree._drag._on_part_step_drop(None, part_row, 0, 0, step_row)

    assert dropped is False
    assert events == []


@pytest.mark.ui
def test_only_one_row_is_marked_while_a_drag_moves():
    tree, doc, _source, _target = _make_two_step_tree()
    workflow_row = tree.find_row(doc.workflows[0].uid)
    tree_row = tree.find_row(_target.uid)
    assert workflow_row is not None and tree_row is not None

    tree._drag._on_assign_motion(None, 0, 1, workflow_row)
    tree._drag._on_assign_motion(None, 0, 1, tree_row)

    assert not workflow_row.has_css_class("drop-into")
    assert tree_row.has_css_class("drop-into")


@pytest.mark.ui
def test_clearing_markers_leaves_every_row_unmarked():
    tree, doc, _source, _target = _make_two_step_tree()
    workflow_row = tree.find_row(doc.workflows[0].uid)
    assert workflow_row is not None

    tree._drag._on_assign_motion(None, 0, 1, workflow_row)
    tree.clear_drop_markers()

    assert not workflow_row.has_css_class("drop-into")


@pytest.mark.ui
def test_dragging_a_workpiece_still_assigns_it():
    tree, doc, _source, _target = _make_two_step_tree()
    workflow = doc.workflows[0]
    workpiece_row = tree.find_row(doc.all_workpieces[0].uid)
    workflow_row = tree.find_row(workflow.uid)
    assert workpiece_row is not None and workflow_row is not None

    dropped = tree._drag._on_assignment_drop(
        None, workpiece_row, 0, 0, workflow_row
    )

    assert dropped is True
