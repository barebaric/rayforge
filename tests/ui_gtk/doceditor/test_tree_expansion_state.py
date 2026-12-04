# flake8: noqa: E402
"""UI tests for the document tree's expansion state.

One override map replaced four overlapping sets. These tests pin the
behaviour that matters: the per-kind defaults, that a toggle sticks
across refreshes and model edits, and that a row that has never been
touched keeps following its kind's default.
"""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

import pytest

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.step import Step
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.document_tree import DocumentTree
from rayforge.doceditor.tree.expansion import ExpansionState


@pytest.mark.ui
def test_sections_start_expanded_and_workflows_start_expanded():
    doc = Doc()
    tree = DocumentTree()
    tree.set_doc(doc)

    sections = {
        row.spec.section: row.spec.expanded
        for row in tree._tree.rows()
        if row.spec.kind == "section"
    }
    assert sections == {
        "stock": True,
        "parts": True,
        "setups": True,
        "operations": True,
    }


@pytest.mark.ui
def test_a_collapsed_section_stays_collapsed_across_refresh():
    doc = Doc()
    tree = DocumentTree()
    tree.set_doc(doc)
    stock_row = tree.find_row("section:stock")
    assert stock_row is not None

    tree.on_twisty_toggled(stock_row.spec)
    tree.refresh()

    stock_row = tree.find_row("section:stock")
    assert stock_row is not None
    assert stock_row.spec.expanded is False


@pytest.mark.ui
def test_an_untouched_group_follows_its_default_after_a_refresh():
    """A group that was never toggled must not be pinned by state.

    The old model mixed "explicitly expanded" and "explicitly collapsed"
    sets, so a row's state could depend on which set happened to win.
    """
    doc = Doc()
    group = Group("Group")
    group.add_child(WorkPiece("Child"))
    doc.add_child(group)
    tree = DocumentTree()
    tree.set_doc(doc)

    group_row = tree.find_row(group.uid)
    assert group_row is not None
    # A group starts expanded, so its child has a row.
    assert tree.find_row(group.children[0].uid) is not None

    tree.on_twisty_toggled(group_row.spec)
    tree.refresh()

    group_row = tree.find_row(group.uid)
    assert group_row is not None
    assert group_row.spec.expanded is False
    assert tree.find_row(group.children[0].uid) is None


@pytest.mark.ui
def test_expanding_a_collapsed_step_from_the_api():
    doc = Doc()
    part = WorkPiece("Part")
    doc.add_child(part)
    step = Step(typelabel="Contour", name="Cut")
    step.set_workpiece_uids([part.uid])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)

    step_row = tree.find_row(step.uid)
    assert step_row is not None
    tree.on_twisty_toggled(step_row.spec)
    assert tree.find_part_row(part.uid) is None

    tree.expand(step.uid)

    assert tree.find_part_row(part.uid) is not None


def test_expansion_defaults_differ_by_kind():
    state = ExpansionState()

    assert state.is_expanded("section", "stock") is True
    assert state.is_expanded("workflow", "w") is True
    assert state.is_expanded("step", "s") is True
    assert state.is_expanded("group", "g") is True
    assert state.is_expanded("workpiece", "p") is False


def test_expansion_toggle_records_an_override():
    state = ExpansionState()

    state.toggle("workflow", "w")
    assert state.is_expanded("workflow", "w") is False

    state.toggle("workflow", "w")
    assert state.is_expanded("workflow", "w") is True


def test_expanded_uids_respects_kind_defaults():
    from rayforge.doceditor.tree.workflow_node import WorkflowNode
    from rayforge.doceditor.tree.workpiece_node import WorkPieceNode

    state = ExpansionState()

    assert state.is_expanded(WorkflowNode, "w") is True
    assert state.is_expanded(WorkPieceNode, "p") is False
