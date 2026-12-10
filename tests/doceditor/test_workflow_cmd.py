"""Tests for workflow editing commands."""

import pytest

from rayforge.core.doc import Doc
from rayforge.core.setup import Setup
from rayforge.core.step import Step
from rayforge.core.workflow import WorkflowByStep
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
    workflow = WorkflowByStep("Second")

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
    second = WorkflowByStep("Second")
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
    step.set_target_uids([second.uid, first.uid])
    workflow.add_step(step)

    assert workflow.workpieces == [second, first]
