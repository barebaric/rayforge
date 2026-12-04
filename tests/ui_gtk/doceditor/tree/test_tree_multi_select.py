# flake8: noqa: E402
"""UI tests for selecting several rows in the document tree."""

from types import SimpleNamespace

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

import pytest
from gi.repository import Gdk

from rayforge.core.doc import Doc
from rayforge.core.step import Step
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.document_tree import DocumentTree


def _make_tree(parts: list[WorkPiece]) -> tuple[DocumentTree, Doc]:
    doc = Doc()
    for part in parts:
        doc.add_child(part)
    tree = DocumentTree()
    tree.set_doc(doc)
    return tree, doc


def _click_modifiers(state: Gdk.ModifierType) -> tuple[bool, bool]:
    """What a click on a part row does, given the held modifiers.

    Returns (extended the range, toggled the row) as observed from the
    selection that results from clicking the last of three parts.
    """
    parts = [WorkPiece(f"Part {index}") for index in range(3)]
    tree, _doc = _make_tree(parts)
    first = tree.find_row(parts[0].uid)
    last = tree.find_row(parts[2].uid)
    assert first is not None and last is not None
    tree.on_row_activated(first.spec, row=first)

    gesture = SimpleNamespace(get_current_event_state=lambda: state)
    last._on_clicked(gesture, 1, 0, 0)

    return len(tree.selected_uids) > 1, tree.selected_uids == {parts[2].uid}


@pytest.mark.ui
def test_a_plain_click_replaces_the_selection():
    extents, replaced = _click_modifiers(Gdk.ModifierType(0))

    assert replaced is True
    assert extents is False


@pytest.mark.ui
def test_a_shift_click_extends_the_selection():
    extents, replaced = _click_modifiers(Gdk.ModifierType.SHIFT_MASK)

    assert extents is True
    assert replaced is False


@pytest.mark.ui
def test_a_ctrl_click_adds_the_row():
    _extents, replaced = _click_modifiers(Gdk.ModifierType.CONTROL_MASK)

    assert replaced is False


def _click(tree, part, extend=False, toggle=False):
    row = tree.find_row(part.uid)
    assert row is not None
    tree.on_row_activated(row.spec, row=row, extend=extend, toggle=toggle)
    return row


@pytest.mark.ui
def test_shift_click_selects_a_range_of_parts():
    first, second, third = (
        WorkPiece("First"),
        WorkPiece("Second"),
        WorkPiece("Third"),
    )
    tree, _doc = _make_tree([first, second, third])
    reports: list[list[str]] = []

    def on_selection(sender, specs):
        reports.append([spec.uid for spec in specs])

    tree.selection_changed.connect(on_selection)

    _click(tree, first)
    _click(tree, third, extend=True)

    assert tree.selected_uids == {first.uid, second.uid, third.uid}
    assert reports[-1] == [first.uid, second.uid, third.uid]


@pytest.mark.ui
def test_repeated_shift_click_keeps_the_original_anchor():
    first, second, third = (
        WorkPiece("First"),
        WorkPiece("Second"),
        WorkPiece("Third"),
    )
    tree, _doc = _make_tree([first, second, third])

    _click(tree, first)
    _click(tree, third, extend=True)
    _click(tree, second, extend=True)

    assert tree.selected_uids == {first.uid, second.uid}


@pytest.mark.ui
def test_ctrl_shift_click_adds_a_range_to_the_selection():
    parts = [WorkPiece(f"Part {index}") for index in range(1, 11)]
    tree, _doc = _make_tree(parts)

    _click(tree, parts[0])
    _click(tree, parts[2], extend=True)
    _click(tree, parts[4], toggle=True)
    _click(tree, parts[7], extend=True, toggle=True)

    expected = {part.uid for part in parts[0:3] + parts[4:8]}
    assert tree.selected_uids == expected


@pytest.mark.ui
def test_ctrl_click_toggles_parts_in_and_out_of_the_selection():
    first, second = WorkPiece("First"), WorkPiece("Second")
    tree, _doc = _make_tree([first, second])
    reports: list[list[str]] = []

    def on_selection(sender, specs):
        reports.append([spec.uid for spec in specs])

    tree.selection_changed.connect(on_selection)

    _click(tree, first)
    _click(tree, second, toggle=True)
    assert tree.selected_uids == {first.uid, second.uid}

    _click(tree, first, toggle=True)
    assert tree.selected_uids == {second.uid}
    assert reports[-1] == [second.uid]

    _click(tree, second, toggle=True)
    assert tree.selected_uids == set()
    assert reports[-1] == []


@pytest.mark.ui
def test_shift_range_skips_non_canvas_rows_and_deduplicates():
    first, second = WorkPiece("First"), WorkPiece("Second")
    tree, doc = _make_tree([first, second])
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    step.set_workpiece_uids([first.uid])
    workflow.add_step(step)
    tree.expand(workflow.uid)
    tree.expand(step.uid)

    second_row = tree.find_row(second.uid)
    part_row = tree.find_part_row(first.uid)
    assert second_row is not None and part_row is not None

    tree.on_row_activated(second_row.spec, row=second_row)
    tree.on_row_activated(part_row.spec, row=part_row, extend=True)

    assert tree.selected_uids == {first.uid, second.uid}
    assert workflow.uid not in tree.selected_uids
    assert step.uid not in tree.selected_uids


@pytest.mark.ui
def test_shift_click_on_a_non_part_row_selects_only_that_row():
    first, second = WorkPiece("First"), WorkPiece("Second")
    tree, doc = _make_tree([first, second])
    workflow = doc.workflows[0]
    workflow_row = tree.find_row(workflow.uid)
    assert workflow_row is not None

    _click(tree, first)
    tree.on_row_activated(workflow_row.spec, row=workflow_row, extend=True)

    assert tree.selected_uids == {workflow.uid}


@pytest.mark.ui
def test_canvas_selection_sets_the_anchor_for_shift_click():
    first, second, third = (
        WorkPiece("First"),
        WorkPiece("Second"),
        WorkPiece("Third"),
    )
    tree, _doc = _make_tree([first, second, third])

    tree.set_selected_items([third])
    _click(tree, first, extend=True)

    assert tree.selected_uids == {first.uid, second.uid, third.uid}
