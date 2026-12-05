"""Tests for placing a target at a position in a step's list."""

from rayforge.doceditor.tree.specs import uids_with_target_at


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
