"""Tests for placing a target at a position in a step's list."""

from unittest.mock import MagicMock

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.step import Step
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.sidebar import Sidebar, uids_with_target_at


def test_a_target_lands_in_front_of_the_named_anchor():
    assert uids_with_target_at(["a", "b", "c"], "x", "b") == [
        "a",
        "x",
        "b",
        "c",
    ]


def test_a_missing_anchor_appends():
    """A drop below the last target names no anchor, so it appends."""
    assert uids_with_target_at(["a", "b"], "x", None) == ["a", "b", "x"]


def test_an_anchor_that_left_the_list_appends():
    assert uids_with_target_at(["a", "b"], "x", "gone") == ["a", "b", "x"]


def test_moving_forward_in_the_same_list_lands_where_pointed():
    """The target leaves its old slot before the new one is found.

    Otherwise moving the first target in front of the third would
    land it one place short, because its own old entry still shifted
    the index.
    """
    assert uids_with_target_at(["a", "b", "c"], "a", "c") == ["b", "a", "c"]


def test_moving_into_the_same_place_changes_nothing():
    assert uids_with_target_at(["a", "b", "c"], "b", "c") == ["a", "b", "c"]
    assert uids_with_target_at(["a", "b"], "b", None) == ["a", "b"]


def test_a_target_from_another_list_joins_at_the_anchor():
    assert uids_with_target_at(["a", "b"], "other", "b") == ["a", "other", "b"]


def test_inserting_at_a_position_in_a_steps_target_list():
    """The assignment handler inserts where the drop named, not at the end.

    A group dropped between two targets must land between them: the
    step's list is the thing a position in the tree refers to.
    """
    order = ["a", "b", "c"]
    assert uids_with_target_at(order, "g", "b") == ["a", "g", "b", "c"]
    assert uids_with_target_at(order, "g", "a") == ["g", "a", "b", "c"]
    assert uids_with_target_at(order, "g", None) == ["a", "b", "c", "g"]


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
