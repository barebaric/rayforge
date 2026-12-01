# flake8: noqa: E402
"""UI tests for the document tree's default expansion."""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

import pytest

from rayforge.core.doc import Doc
from rayforge.core.step import Step
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.document_tree import DocumentTree


def _make_tree() -> tuple[DocumentTree, Step, WorkPiece]:
    """A document with one part assigned to one step of a workflow."""
    doc = Doc()
    part = WorkPiece("Part")
    doc.add_child(part)
    step = Step(typelabel="Contour", name="Cut")
    step.set_workpiece_uids([part.uid])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    return tree, step, part


@pytest.mark.ui
def test_steps_are_expanded_by_default():
    """A step's parts are visible without expanding it first."""
    tree, step, part = _make_tree()

    step_row = tree.find_row(step.uid)
    assert step_row is not None
    assert step_row.spec.expanded is True
    assert tree.find_part_row(part.uid) is not None


@pytest.mark.ui
def test_collapsed_steps_stay_collapsed_across_refresh():
    """An explicit collapse survives tree refreshes and new parts."""
    tree, step, part = _make_tree()
    step_row = tree.find_row(step.uid)
    assert step_row is not None

    tree.on_twisty_toggled(step_row.spec)

    assert tree.find_part_row(part.uid) is None

    tree.refresh()
    assert tree.find_part_row(part.uid) is None
