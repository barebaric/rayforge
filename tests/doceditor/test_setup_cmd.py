"""Tests for setup editing commands."""

import pytest

from rayforge.core.setup import Setup
from rayforge.core.workflow import WorkflowByStep
from rayforge.doceditor.setup_cmd import SetupCmd


@pytest.fixture
def setup_cmd(doc_editor):
    return SetupCmd(doc_editor)


def test_add_setup_command_execute(setup_cmd):
    doc = setup_cmd._editor.doc
    initial_count = len(doc.setups)
    setup = Setup("Test Setup")

    setup_cmd.add_setup(setup)

    assert len(doc.setups) == initial_count + 1
    assert doc.setups[-1] is setup
    assert len(setup_cmd._editor.history_manager.undo_stack) == 1


def test_add_setup_command_undo(setup_cmd):
    doc = setup_cmd._editor.doc
    setup = Setup("Test Setup")
    setup_cmd.add_setup(setup)

    setup_cmd._editor.history_manager.undo()

    assert setup not in doc.setups


def test_add_default_setup_uses_setup_names(setup_cmd):
    setup_cmd.add_setup()

    assert setup_cmd._editor.doc.setups[-1].name.startswith("Setup")


def test_delete_setup_refuses_when_used_by_workflow(setup_cmd):
    doc = setup_cmd._editor.doc
    setup = Setup("Second")
    doc.add_setup(setup)
    workflow = WorkflowByStep("Second workflow")
    workflow.setup_uid = setup.uid
    doc.add_child(workflow)
    children = list(doc.children)

    assert setup_cmd.delete_setup(setup) is False

    assert setup in doc.setups
    assert workflow.setup is setup
    assert doc.children == children


def test_delete_unused_setup(setup_cmd):
    doc = setup_cmd._editor.doc
    setup = Setup("Second")
    doc.add_setup(setup)

    assert setup_cmd.delete_setup(setup) is True

    assert setup not in doc.setups

    setup_cmd._editor.history_manager.undo()
    assert setup in doc.setups


def test_set_active_setup(setup_cmd):
    doc = setup_cmd._editor.doc
    first = doc.setups[0]
    second = Setup("Second")
    doc.add_setup(second)

    setup_cmd.set_active_setup(second)

    assert doc.active_setup is second
    setup_cmd._editor.history_manager.undo()
    assert doc.active_setup is first


def test_delete_active_setup_restores_it_on_undo(setup_cmd):
    doc = setup_cmd._editor.doc
    first = doc.setups[0]
    second = Setup("Second")
    doc.add_setup(second)
    setup_cmd.set_active_setup(second)

    assert setup_cmd.delete_setup(second) is True
    assert doc.active_setup is first

    setup_cmd._editor.history_manager.undo()
    assert doc.active_setup is second


def test_rename_setup(setup_cmd):
    setup = setup_cmd._editor.doc.setups[0]

    setup_cmd.rename_setup(setup, "Renamed")

    assert setup.name == "Renamed"
    setup_cmd._editor.history_manager.undo()
    assert setup.name == "Setup 1"


def test_set_setup_stock_material(setup_cmd):
    setup = setup_cmd._editor.doc.setups[0]

    setup_cmd.set_setup_stock_material(setup, "mat-1")

    assert setup.stock_material_uid == "mat-1"
    setup_cmd._editor.history_manager.undo()
    assert setup.stock_material_uid is None


def test_reorder_setups(setup_cmd):
    doc = setup_cmd._editor.doc
    first = doc.setups[0]
    second = Setup("Second")
    doc.add_setup(second)

    setup_cmd.reorder_setups([second, first])

    assert doc.setups == [second, first]
    setup_cmd._editor.history_manager.undo()
    assert doc.setups == [first, second]
