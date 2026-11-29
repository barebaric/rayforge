"""Tests for setup editing commands."""

import pytest

from rayforge.core.setup import Setup
from rayforge.core.workflow import Workflow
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


def test_delete_setup_reassigns_workflows(setup_cmd):
    doc = setup_cmd._editor.doc
    setup = Setup("Second")
    doc.add_setup(setup)
    workflow = Workflow("Second workflow")
    workflow.setup_uid = setup.uid
    doc.add_child(workflow)

    setup_cmd.delete_setup(setup)

    assert setup not in doc.setups
    assert workflow.setup is doc.setups[0]

    setup_cmd._editor.history_manager.undo()
    assert setup in doc.setups
    assert workflow.setup_uid == setup.uid


def test_delete_last_setup_creates_a_replacement(setup_cmd):
    doc = setup_cmd._editor.doc
    setup = doc.setups[0]

    setup_cmd.delete_setup(setup)

    assert len(doc.setups) == 1
    assert doc.setups[0] is not setup

    setup_cmd._editor.history_manager.undo()
    assert doc.setups == [setup]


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
