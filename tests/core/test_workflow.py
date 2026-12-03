from unittest.mock import MagicMock, patch

import pytest
from raygeo.geo import Matrix

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.step import Step
from rayforge.core.workflow import Workflow
from rayforge.core.workflow_types import (
    PartwiseWorkflow,
    SimplePartwiseWorkflow,
    SimpleStepwiseWorkflow,
    StepwiseWorkflow,
)
from rayforge.core.workpiece import WorkPiece


@pytest.fixture
def workflow():
    """Provides a real, but detached, Workflow for unit testing."""
    return Workflow("Test Workflow")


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
    first.set_workpiece_uids(["wp-a", "wp-b"])
    workflow.add_step(first)
    step = Step("Test Step")

    workflow.add_step(step)

    assert step.workpiece_uids == ["wp-a", "wp-b"]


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
    workflow = Workflow("Test Workflow")
    workflow.matrix = Matrix.translation(5, 10) @ Matrix.rotation(45)

    step1 = Step("Step 1")
    step2 = Step("Step 2")
    workflow.add_step(step1)
    workflow.add_step(step2)

    data = workflow.to_dict()

    expected_matrix = Matrix.translation(5, 10) @ Matrix.rotation(45)

    assert data["type"] == "workflow"
    assert data["name"] == "Test Workflow"
    assert data["matrix"] == expected_matrix.to_list()
    assert data["visible"] is True
    assert "children" in data
    assert len(data["children"]) == 2


def test_workflow_visibility_roundtrip():
    """Workflow visibility is independent from its enabled flag."""
    workflow = Workflow("Hidden Workflow")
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
        "name": "Deserialized Workflow",
        "matrix": [[1, 0, 10], [0, 1, 20], [0, 0, 1]],
        "children": [],
    }

    workflow = Workflow.from_dict(workflow_dict)

    assert isinstance(workflow, Workflow)
    assert workflow.uid == "test-workflow-uid"
    assert workflow.name == "Deserialized Workflow"
    assert workflow.matrix == Matrix.translation(10, 20)


def test_workflow_from_dict_with_no_children():
    """Tests deserializing a Workflow with no children."""
    workflow_dict = {
        "uid": "empty-workflow-uid",
        "type": "workflow",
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
    original = Workflow("Roundtrip Workflow")
    original.matrix = Matrix.translation(5, 10) @ Matrix.rotation(30)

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
    assert restored.matrix == original.matrix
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


def _structure_doc(workflow):
    doc = Doc()
    doc.set_children([doc.setups[0], workflow])
    workflow.setup_uid = doc.setups[0].uid
    first = WorkPiece("First")
    second = WorkPiece("Second")
    doc.add_child(first)
    doc.add_child(second)
    return doc, first, second


def test_stepwise_workflow_targets_group_and_part():
    """A stepwise step can target a group and a standalone part."""
    workflow = StepwiseWorkflow("W")
    doc, part, member = _structure_doc(workflow)
    group = Group("Group")
    group.add_child(member)
    doc.add_child(group)
    step = Step("Cut")
    step.set_part_target_uids([group.uid, part.uid])
    workflow.add_step(step)

    plan = workflow.execution_plan()

    assert len(plan) == 1
    step_run, workpieces = plan[0]
    assert step_run is step
    assert workpieces == (member, part)


def test_partwise_workflow_runs_targets_in_order():
    """Each target runs its own steps for all of its parts."""
    workflow = PartwiseWorkflow("W")
    doc, first, second = _structure_doc(workflow)
    group = Group("Group")
    group.add_child(second)
    doc.add_child(group)
    workflow.set_target_uids([group.uid, first.uid])
    step_a = Step("A")
    step_b = Step("B")
    step_c = Step("A")
    workflow.add_step(step_a, group.uid)
    workflow.add_step(step_b, group.uid)
    workflow.add_step(step_c, first.uid)

    plan = workflow.execution_plan()

    assert [
        (step.name, [wp.name for wp in workpieces])
        for step, workpieces in plan
    ] == [
        ("A", ["Second"]),
        ("B", ["Second"]),
        ("A", ["First"]),
    ]


def test_simple_partwise_runs_all_steps_per_target():
    workflow = SimplePartwiseWorkflow("W")
    _doc, first, second = _structure_doc(workflow)
    workflow.set_target_uids([first.uid, second.uid])
    step_a = Step("A")
    step_b = Step("B")
    workflow.add_step(step_a)
    workflow.add_step(step_b)

    plan = workflow.execution_plan()

    assert [
        (step.name, [wp.name for wp in workpieces])
        for step, workpieces in plan
    ] == [
        ("A", ["First"]),
        ("B", ["First"]),
        ("A", ["Second"]),
        ("B", ["Second"]),
    ]


def test_simple_stepwise_runs_all_targets_per_step():
    workflow = SimpleStepwiseWorkflow("W")
    _doc, first, second = _structure_doc(workflow)
    workflow.set_target_uids([first.uid, second.uid])
    workflow.add_step(Step("A"))
    workflow.add_step(Step("B"))

    plan = workflow.execution_plan()

    assert [
        (step.name, [wp.name for wp in workpieces])
        for step, workpieces in plan
    ] == [
        ("A", ["First", "Second"]),
        ("B", ["First", "Second"]),
    ]


def test_workflow_structure_serialization_roundtrip():
    for cls in (
        StepwiseWorkflow,
        PartwiseWorkflow,
        SimpleStepwiseWorkflow,
        SimplePartwiseWorkflow,
    ):
        workflow = cls("W")
        restored = Workflow.from_dict(workflow.to_dict())
        assert isinstance(restored, cls)
        assert restored.TYPELABEL == cls.TYPELABEL


def test_workflow_conversion_to_simple_partwise():
    from rayforge.core.workflow_conversion import build_converted_workflow

    workflow = StepwiseWorkflow("W")
    doc, first, second = _structure_doc(workflow)
    step = Step("Cut")
    step.set_part_target_uids([first.uid, second.uid])
    workflow.add_step(step)

    converted = build_converted_workflow(workflow, "SimplePartwiseWorkflow")
    doc.set_children([doc.setups[0], first, second, converted])

    plan = converted.execution_plan()
    assert [
        (step.name, [wp.name for wp in workpieces])
        for step, workpieces in plan
    ] == [
        ("Cut", ["First"]),
        ("Cut", ["Second"]),
    ]
