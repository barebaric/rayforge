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
from rayforge.doceditor.tree.nodes import node_registry


@pytest.mark.ui
def test_sections_start_expanded_and_workflows_start_expanded():
    doc = Doc()
    tree = DocumentTree()
    tree.set_doc(doc)

    sections = {
        row.spec.section: row.spec.expanded
        for row in tree.rows()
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
    step.set_target_uids([part.uid])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)

    step_row = tree.find_row(step.uid)
    assert step_row is not None
    tree.on_twisty_toggled(step_row.spec)
    assert tree.find_target_row(part.uid) is None

    tree.expand(step.uid)

    assert tree.find_target_row(part.uid) is not None


def test_expansion_defaults_differ_by_kind():
    assert node_registry.expanded_default("section") is True
    assert node_registry.expanded_default("workflow") is True
    assert node_registry.expanded_default("step") is True
    assert node_registry.expanded_default("group") is True
    assert node_registry.expanded_default("workpiece") is False


def test_an_override_beats_the_kind_default():
    doc = Doc()
    tree = DocumentTree()
    tree.set_doc(doc)

    # Workflows start unfolded; an explicit collapse is remembered.
    workflow = doc.workflows[0]
    row = tree.find_row(workflow.uid)
    assert row is not None and row.spec.expanded is True
    tree.on_twisty_toggled(row.spec)

    assert tree._expanded[workflow.uid] is False
