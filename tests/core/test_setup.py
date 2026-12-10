"""Tests for the setup model."""

from rayforge.core.doc import Doc
from rayforge.core.setup import Setup
from rayforge.core.step import Step
from rayforge.core.stock import StockItem
from rayforge.core.workflow import WorkflowByStep
from rayforge.core.workpiece import WorkPiece


def test_setup_serialization_round_trip():
    setup = Setup("Rotary")
    setup.set_rotary_enabled(True)
    setup.set_rotary_diameter(40.0)
    setup.set_rotary_module_uid("module-1")
    setup.set_stock_material_uid("material-1")
    setup.set_wcs("G55")
    setup.set_stock_uids(["stock-1"])

    restored = Setup.from_dict(setup.to_dict())

    assert restored.uid == setup.uid
    assert restored.name == "Rotary"
    assert restored.rotary_enabled is True
    assert restored.rotary_diameter == 40.0
    assert restored.rotary_module_uid == "module-1"
    assert restored.stock_material_uid == "material-1"
    assert restored.wcs == "G55"
    assert restored.stock_uids == ["stock-1"]


def test_setup_workflows_are_derived_from_the_document():
    doc = Doc()
    setup = doc.setups[0]
    workflow = doc.workflows[0]

    assert setup.workflows == [workflow]
    assert workflow.setup is setup


def test_setup_stock_items_are_derived_from_uids():
    doc = Doc()
    setup = doc.setups[0]
    stock = StockItem(stock_asset_uid="asset-1", name="Sheet")
    doc.add_child(stock)
    setup.add_stock_uid(stock.uid)

    assert setup.stock_items == [stock]

    setup.remove_stock_uid(stock.uid)
    assert setup.stock_items == []


def test_setup_workpieces_are_the_union_of_its_workflows():
    doc = Doc()
    setup = doc.setups[0]
    workflow = doc.workflows[0]

    first = WorkPiece("first")
    second = WorkPiece("second")
    doc.add_child(first)
    doc.add_child(second)
    workflow.add_step(_step_with_parts([first.uid]))
    workflow.add_step(_step_with_parts([first.uid, second.uid]))

    assert setup.workpieces == [first, second]


def test_setup_deletion_moves_workflows_to_another_setup():
    doc = Doc()
    setup = doc.setups[0]
    other = Setup("Other")
    doc.add_setup(other)
    workflow = doc.workflows[0]

    doc.remove_setup(setup)

    assert setup not in doc.setups
    assert workflow.setup is other


def test_setup_deletion_of_the_last_setup_creates_a_replacement():
    doc = Doc()
    setup = doc.setups[0]
    workflow = doc.workflows[0]

    doc.remove_setup(setup)

    assert len(doc.setups) == 1
    assert doc.setups[0] is not setup
    assert workflow.setup is doc.setups[0]


def test_setup_names_use_setup_not_layer():
    assert Doc.is_default_setup_name("Setup 1")
    assert not Doc.is_default_setup_name("Layer 1")


def test_setups_are_not_run_order():
    doc = Doc()
    first = doc.setups[0]
    second = Setup("Second")
    doc.add_setup(second)
    second_workflow = WorkflowByStep("Second workflow")
    second_workflow.setup_uid = second.uid
    doc.add_child(second_workflow)

    assert [workflow.uid for workflow in doc.workflows] == [
        doc.workflows[0].uid,
        second_workflow.uid,
    ]
    assert [setup.uid for setup in doc.setups] == [first.uid, second.uid]


def _step_with_parts(uids):
    step = Step(typelabel="test")
    step.set_target_uids(uids)
    return step
