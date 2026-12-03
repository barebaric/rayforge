"""Tests for workflow editing commands."""

import pytest

from rayforge.core.doc import Doc
from rayforge.core.setup import Setup
from rayforge.core.step import Step
from rayforge.core.workflow import Workflow
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.workflow_cmd import WorkflowCmd


@pytest.fixture
def workflow_cmd(doc_editor):
    return WorkflowCmd(doc_editor)


def test_set_workflow_enabled_invalidates_the_job_output(
    workflow_cmd, monkeypatch
):
    """Toggling a workflow must drop any cached G-code, also on undo."""
    calls = []
    monkeypatch.setattr(
        workflow_cmd._editor.pipeline,
        "invalidate_job_output",
        lambda: calls.append(True),
    )
    workflow = workflow_cmd._editor.doc.workflows[0]

    workflow_cmd.set_workflow_enabled(workflow, False)
    assert workflow.enabled is False
    workflow_cmd._editor.history_manager.undo()
    assert workflow.enabled is True
    assert len(calls) == 2


def test_add_workflow_uses_the_setup(workflow_cmd):
    doc = workflow_cmd._editor.doc
    setup = doc.setups[0]
    workflow = Workflow("Second")

    workflow_cmd.add_workflow(setup, workflow)

    assert workflow.setup_uid == setup.uid
    assert workflow in doc.workflows
    workflow_cmd._editor.history_manager.undo()
    assert workflow not in doc.workflows


def test_set_workflow_setup(workflow_cmd):
    doc = workflow_cmd._editor.doc
    workflow = doc.workflows[0]
    other = Setup("Other")
    doc.add_setup(other)

    workflow_cmd.set_workflow_setup(workflow, other)

    assert workflow.setup_uid == other.uid
    workflow_cmd._editor.history_manager.undo()
    assert workflow.setup_uid == doc.setups[0].uid


def test_reorder_workflows(workflow_cmd):
    doc = workflow_cmd._editor.doc
    first = doc.workflows[0]
    second = Workflow("Second")
    second.setup_uid = doc.setups[0].uid
    doc.add_child(second)

    workflow_cmd.reorder_workflows([second, first])

    assert doc.workflows == [second, first]
    workflow_cmd._editor.history_manager.undo()
    assert doc.workflows == [first, second]


def test_workflow_parts_follow_step_order():
    doc = Doc()
    first = WorkPiece("First")
    second = WorkPiece("Second")
    doc.add_child(first)
    doc.add_child(second)
    workflow = doc.workflows[0]
    step = Step(typelabel="test")
    step.set_workpiece_uids([second.uid, first.uid])
    workflow.add_step(step)

    assert workflow.workpieces == [second, first]


def _partwise_doc(doc, parts: int = 2):
    """Replaces the doc's workflows with one partwise workflow."""
    from rayforge.core.workflow_types import PartwiseWorkflow

    workflow = PartwiseWorkflow("Partwise")
    workflow.setup_uid = doc.setups[0].uid
    workpieces = [WorkPiece(f"P{index}") for index in range(parts)]
    doc.set_children([doc.setups[0], *workpieces, workflow])
    workflow.set_target_uids([wp.uid for wp in workpieces])
    return workflow, workpieces


def test_remove_target_restores_pruned_steps_on_undo(workflow_cmd):
    """Removing a target drops its steps; undo must bring them back."""
    doc = workflow_cmd._editor.doc
    workflow, parts = _partwise_doc(doc)
    keep = Step("Keep")
    keep.set_part_target_uids([parts[0].uid])
    workflow.add_step(keep)
    dropped = Step("Dropped")
    dropped.set_part_target_uids([parts[1].uid])
    workflow.add_step(dropped)
    history = workflow_cmd._editor.history_manager

    workflow_cmd.remove_target(workflow, parts[1].uid)
    assert [step.name for step in workflow.steps] == ["Keep"]

    history.undo()

    assert [step.name for step in workflow.steps] == ["Keep", "Dropped"]
    assert workflow.target_uids == [parts[0].uid, parts[1].uid]


def test_add_target_keeps_simple_workflow_steps(workflow_cmd):
    """Adding a target to a simple workflow must not prune its steps."""
    from rayforge.core.workflow_types import SimpleStepwiseWorkflow

    doc = workflow_cmd._editor.doc
    workflow = SimpleStepwiseWorkflow("Simple")
    first, second = WorkPiece("First"), WorkPiece("Second")
    doc.set_children([doc.setups[0], first, second, workflow])
    workflow.set_target_uids([first.uid])
    workflow.add_step(Step("Cut"))

    workflow_cmd.add_target(workflow, second.uid)

    assert [step.name for step in workflow.steps] == ["Cut"]
    assert workflow.target_uids == [first.uid, second.uid]


def test_add_target_undo_restores_the_target_list(workflow_cmd):
    doc = workflow_cmd._editor.doc
    workflow, parts = _partwise_doc(doc, parts=1)
    extra = WorkPiece("Extra")
    doc.add_child(extra)

    workflow_cmd.add_target(workflow, extra.uid)
    assert workflow.target_uids == [parts[0].uid, extra.uid]

    workflow_cmd._editor.history_manager.undo()

    assert workflow.target_uids == [parts[0].uid]
