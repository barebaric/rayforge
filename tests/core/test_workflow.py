from unittest.mock import MagicMock, patch

import pytest
from raygeo.geo import Matrix

from rayforge.core.color import pick_contrasting_color
from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.step import Step
from rayforge.core.workflow import (
    Workflow,
    WorkflowByStep,
    default_workflow,
)
from rayforge.core.workpiece import WorkPiece


@pytest.fixture
def workflow():
    """Provides a real, but detached, Workflow for unit testing."""
    return WorkflowByStep("Test Workflow")


def test_add_step_to_workflow(workflow):
    assert not workflow.steps
    step = Step("Test Step")

    workflow.add_step(step)

    assert len(workflow.steps) == 1
    assert workflow.steps[0] is step
    assert step.parent is workflow


def test_add_step_inherits_workflow_parts(workflow):
    """A new step starts with the parts the workflow already uses."""
    doc = Doc()
    workflow.setup_uid = doc.setups[0].uid
    doc.add_child(workflow)
    wp_a = WorkPiece("A")
    wp_b = WorkPiece("B")
    wp_a.uid = "wp-a"
    wp_b.uid = "wp-b"
    doc.add_child(wp_a)
    doc.add_child(wp_b)
    first = Step("First Step")
    first.set_target_uids(["wp-a", "wp-b"])
    workflow.add_step(first)
    step = Step("Test Step")

    workflow.add_step(step)

    assert step.target_uids == ["wp-a", "wp-b"]


def test_empty_workpiece_list_selects_no_parts(workflow):
    wp = WorkPiece("Part")
    step = Step("Test Step")

    assert step.selected_workpieces([wp]) == []
    assert workflow.workpieces == []


def test_add_step_fires_descendant_added_signal(workflow):
    """Test adding a step fires the descendant_added signal."""
    handler = MagicMock()
    workflow.descendant_added.connect(handler)

    step = Step("Test Step")
    workflow.add_step(step)

    handler.assert_called_once_with(
        workflow, origin=step, parent_of_origin=workflow
    )


def test_remove_step_fires_descendant_removed_signal(workflow):
    """Test removing a step fires the descendant_removed signal."""
    step = Step("Test Step")
    workflow.add_step(step)

    handler = MagicMock()
    workflow.descendant_removed.connect(handler)
    workflow.remove_step(step)

    handler.assert_called_once_with(
        workflow, origin=step, parent_of_origin=workflow
    )


def test_step_change_fires_workflow_descendant_updated_signal(workflow):
    """Test a step change fires the workflow's descendant_updated signal."""
    step = Step("Test Step")
    workflow.add_step(step)

    handler = MagicMock()
    workflow.descendant_updated.connect(handler)

    # Act
    step.set_cut_speed(2000)

    # Assert
    handler.assert_called_once_with(
        workflow, origin=step, parent_of_origin=workflow
    )


def test_workflow_to_dict_serialization():
    """Tests serializing a Workflow to a dictionary."""
    workflow = WorkflowByStep("Test Workflow")

    step1 = Step("Step 1")
    step2 = Step("Step 2")
    workflow.add_step(step1)
    workflow.add_step(step2)

    data = workflow.to_dict()

    assert data["type"] == "workflow"
    assert data["name"] == "Test Workflow"
    assert "matrix" not in data
    assert data["visible"] is True
    assert "children" in data
    assert len(data["children"]) == 2


def test_workflow_ignores_a_saved_matrix():
    """A file carrying a workflow matrix still loads, matrix discarded.

    The field is neither written nor read any more. It stays a known key
    so a legacy value is dropped rather than preserved in ``extra`` and
    written back on the next save.
    """
    data = WorkflowByStep("W").to_dict()
    data["matrix"] = Matrix.translation(5, 10).to_list()

    restored = Workflow.from_dict(data)

    assert restored.name == "W"
    assert restored.matrix == Matrix.identity()
    assert "matrix" not in restored.extra


def test_workflow_visibility_roundtrip():
    """Workflow visibility is independent from its enabled flag."""
    workflow = WorkflowByStep("Hidden Workflow")
    workflow.set_visible(False)
    workflow.set_enabled(False)

    restored = Workflow.from_dict(workflow.to_dict())

    assert restored.visible is False
    assert restored.enabled is False


def test_workflow_from_dict_deserialization():
    """Tests deserializing a Workflow from a dictionary."""
    workflow_dict = {
        "uid": "test-workflow-uid",
        "type": "workflow",
        "workflow_type": "WorkflowByStep",
        "name": "Deserialized Workflow",
        "matrix": [[1, 0, 10], [0, 1, 20], [0, 0, 1]],
        "children": [],
    }

    workflow = Workflow.from_dict(workflow_dict)

    assert isinstance(workflow, Workflow)
    assert workflow.uid == "test-workflow-uid"
    assert workflow.name == "Deserialized Workflow"
    assert workflow.matrix == Matrix.identity()


def test_workflow_from_dict_with_no_children():
    """Tests deserializing a Workflow with no children."""
    workflow_dict = {
        "uid": "empty-workflow-uid",
        "type": "workflow",
        "workflow_type": "WorkflowByStep",
        "name": "Empty Workflow",
        "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "children": [],
    }

    workflow = Workflow.from_dict(workflow_dict)

    assert isinstance(workflow, Workflow)
    assert workflow.uid == "empty-workflow-uid"
    assert workflow.name == "Empty Workflow"
    assert len(workflow.steps) == 0


def test_workflow_from_dict_ignores_non_step_children():
    """Tests that from_dict ignores children that are not steps."""
    workflow_dict = {
        "uid": "mixed-workflow-uid",
        "type": "workflow",
        "workflow_type": "WorkflowByStep",
        "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "children": [
            {
                "uid": "step1-uid",
                "type": "step",
            },
            {
                "uid": "workpiece-uid",
                "type": "workpiece",
            },
        ],
    }

    with patch("rayforge.core.step.Step.from_dict") as mock_step_from_dict:
        mock_step = MagicMock()
        mock_step.get_local_bbox.return_value = None
        mock_step_from_dict.return_value = mock_step

        workflow = Workflow.from_dict(workflow_dict)

        assert isinstance(workflow, Workflow)
        assert len(workflow.children) == 1
        assert workflow.children[0] is mock_step
        mock_step_from_dict.assert_called_once_with(
            {
                "uid": "step1-uid",
                "type": "step",
            }
        )


def test_workflow_roundtrip_serialization():
    """
    Tests that to_dict() and from_dict() produce equivalent objects,
    including the properties of child steps.
    """
    # Create a workflow with steps
    original = WorkflowByStep("Roundtrip Workflow")

    step1 = Step("Step 1")
    step1.set_cut_speed(2000)
    step1.set_travel_speed(8000)

    step2 = Step("Step 2")
    original.add_step(step1)
    original.add_step(step2)

    # Serialize and deserialize
    data = original.to_dict()
    restored = Workflow.from_dict(data)

    # Check that the restored object has the same properties
    assert restored.uid == original.uid
    assert restored.name == original.name
    assert len(restored.steps) == len(original.steps)

    # Check that child step properties were restored
    restored_step1 = restored.steps[0]
    restored_step2 = restored.steps[1]

    assert restored_step1.uid == step1.uid
    assert restored_step1.cut_speed == 2000
    assert restored_step1.travel_speed == 8000

    # Verify the second step (with default values) is also correct
    assert restored_step2.uid == step2.uid
    assert restored_step2.cut_speed == 500  # Default value


def test_workflow_forward_compatibility_with_extra_fields():
    """
    Tests that from_dict() preserves extra fields from newer versions
    and to_dict() re-serializes them.
    """
    workflow_dict = {
        "uid": "workflow-forward-456",
        "type": "workflow",
        "workflow_type": "WorkflowByStep",
        "name": "Future Workflow",
        "matrix": Matrix.identity().to_list(),
        "children": [],
        "future_field_string": "some value",
        "future_field_number": 42,
        "future_field_dict": {"nested": "data"},
    }

    workflow = Workflow.from_dict(workflow_dict)

    # Verify extra fields are stored
    assert workflow.extra["future_field_string"] == "some value"
    assert workflow.extra["future_field_number"] == 42
    assert workflow.extra["future_field_dict"] == {"nested": "data"}

    # Verify extra fields are re-serialized
    data = workflow.to_dict()
    assert data["future_field_string"] == "some value"
    assert data["future_field_number"] == 42
    assert data["future_field_dict"] == {"nested": "data"}


def test_workflow_backward_compatibility_with_missing_optional_fields():
    """
    Tests that from_dict() handles missing optional fields gracefully
    (simulating data from an older version).
    """
    minimal_dict = {
        "uid": "workflow-backward-789",
        "type": "workflow",
        "workflow_type": "WorkflowByStep",
        "matrix": Matrix.identity().to_list(),
        "children": [],
    }

    workflow = Workflow.from_dict(minimal_dict)

    # Verify defaults are applied for missing optional fields
    assert workflow.name == "Workflow"
    assert workflow.extra == {}


def test_bulk_added_steps_bubble_transformer_changes(workflow):
    """Steps added in bulk send per-step transformer changes upward,
    like steps added one by one."""
    handler = MagicMock()
    workflow.per_step_transformer_changed.connect(handler)
    steps = [Step("A"), Step("B")]

    workflow.add_children(steps)
    steps[1].per_step_transformer_changed.send(steps[1])

    assert workflow.steps == steps
    handler.assert_called_once_with(workflow)


def test_bulk_removed_steps_stop_bubbling(workflow):
    handler = MagicMock()
    workflow.per_step_transformer_changed.connect(handler)
    steps = [Step("A"), Step("B")]
    workflow.add_children(steps)

    workflow.remove_children(steps)
    steps[0].per_step_transformer_changed.send(steps[0])

    assert workflow.steps == []
    handler.assert_not_called()


def _doc_with_group() -> tuple[Doc, Workflow, Group, WorkPiece]:
    """A document whose only workflow targets a group."""
    doc = Doc()
    workflow = doc.workflows[0]
    group = Group("Ribs")
    doc.add_child(group)
    left = WorkPiece("Rib L")
    right = WorkPiece("Rib R")
    group.add_child(left)
    group.add_child(right)
    return doc, workflow, group, left


def test_a_group_target_expands_to_its_members():

    _doc, workflow, group, left = _doc_with_group()
    step = Step(typelabel="Contour", name="Cut")
    step.set_target_uids([group.uid])
    workflow.add_child(step)

    assert isinstance(group, Group)
    assert [wp.name for wp in workflow.step_workpieces(step)] == [
        "Rib L",
        "Rib R",
    ]
    assert left in workflow.step_workpieces(step)


def test_a_group_target_makes_the_workflow_cover_its_members():
    _doc, workflow, group, _left = _doc_with_group()
    step = Step(typelabel="Contour", name="Cut")
    step.set_target_uids([group.uid])
    workflow.add_child(step)

    assert workflow.covers_workpiece(workflow.step_workpieces(step)[0].uid)
    assert workflow.has_runnable_steps() is True


def test_the_group_and_its_parts_yield_each_part_once():
    _doc, workflow, group, left = _doc_with_group()
    step = Step(typelabel="Contour", name="Cut")
    step.set_target_uids([group.uid, left.uid])
    workflow.add_child(step)

    assert [wp.name for wp in workflow.step_workpieces(step)] == [
        "Rib L",
        "Rib R",
    ]


def test_a_deleted_target_uid_resolves_to_nothing():
    _doc, workflow, group, _left = _doc_with_group()
    step = Step(typelabel="Contour", name="Cut")
    step.set_target_uids(["gone", group.uid])
    workflow.add_child(step)

    assert [wp.name for wp in workflow.step_workpieces(step)] == [
        "Rib L",
        "Rib R",
    ]


def test_a_new_step_inherits_the_groups_not_their_parts():
    """Assigning a group must not decay into a list of individual parts."""
    _doc, workflow, group, _left = _doc_with_group()
    first = Step(typelabel="Contour", name="First")
    first.set_target_uids([group.uid])
    workflow.add_child(first)

    second = Step(typelabel="Contour", name="Second")
    workflow.add_step(second)

    assert second.target_uids == [group.uid]


def test_a_workflow_keeps_targets_on_its_steps():
    """Assigning a target to the workflow writes it to every step."""
    _doc, workflow, group, _left = _doc_with_group()
    step = Step(typelabel="Contour", name="Cut")
    workflow.add_child(step)

    workflow.add_target(group.uid)
    assert group.uid in step.target_uids

    workflow.remove_target(group.uid)
    assert group.uid not in step.target_uids


def test_loading_steps_in_bulk_colors_them_all_differently():
    """The import and file-load path must color steps too.

    Those paths replace the whole step list at once rather than calling
    add_step, so coloring only in add_step left every step uncolored,
    which showed up as identical toolpaths in a freshly opened file.
    """
    doc = Doc()
    workflow = default_workflow("W")
    doc.add_child(workflow)
    steps = [Step(typelabel="Contour", name=f"S{i}") for i in range(4)]

    workflow.set_children(steps)

    colors = [step.color for step in steps]
    assert all(colors), "every step must get a color"
    assert len(set(colors)) == len(colors), "they must all differ"


def test_a_bulk_load_keeps_colors_the_file_already_had():
    """A colored step was chosen, so a load must not recolor it."""
    doc = Doc()
    workflow = default_workflow("W")
    doc.add_child(workflow)
    chosen = Step(typelabel="Contour", name="Chosen")
    chosen.set_color("#123456")
    fresh = Step(typelabel="Contour", name="Fresh")

    workflow.set_children([chosen, fresh])

    assert chosen.color == "#123456"
    assert fresh.color and fresh.color != "#123456"


def test_the_default_color_is_far_from_the_ones_in_use():
    """Siblings are told apart by hue, not by palette order."""
    used: set[str] = set()
    for _ in range(4):
        used.add(pick_contrasting_color(used))

    assert len(used) == 4


def test_a_detached_workflow_leaves_coloring_to_the_document():
    """A workflow outside a document cannot see its siblings.

    An import builds one workflow per source layer before any of them
    join the document, so a workflow that colored its own step would
    pick the same first color as every other layer. It defers instead,
    and the document colors them all once they are attached.
    """
    workflow = WorkflowByStep("Detached")
    step = Step(typelabel="Contour", name="S")
    workflow.add_step(step)

    assert workflow.doc is None
    assert step.color is None
