"""Tests for the per-node spec builders."""

import pytest

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.layer import Layer
from rayforge.core.step import Step
from rayforge.core.stock import StockItem
from rayforge.core.stock_asset import StockAsset
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.group_node import GroupNode
from rayforge.doceditor.tree.part_node import AllPartsNode, PartNode
from rayforge.doceditor.tree.step_node import StepNode, step_parts
from rayforge.doceditor.tree.stock_node import StockNode
from rayforge.doceditor.tree.workflow_node import WorkflowNode
from rayforge.doceditor.tree.workpiece_node import WorkPieceNode


class CutStep(Step):
    TYPELABEL = "Contour"
    ICON = "cut-symbolic"

    def __init__(self, name: str | None = None):
        super().__init__(typelabel=self.TYPELABEL, name=name)


class EngraveStep(Step):
    TYPELABEL = "Engrave"
    ICON = "engrave-symbolic"

    def __init__(self, name: str | None = None):
        super().__init__(typelabel=self.TYPELABEL, name=name)


class DitherEngraveStep(EngraveStep):
    def get_operation_mode_short(self):
        return "Dither"


@pytest.fixture
def doc() -> Doc:
    doc = Doc()
    doc.set_children([])

    parts = Layer("Parts")
    doc.add_layer(parts)
    parts_workflow = parts.workflows[0]
    ribs = Group("Ribs")
    parts.add_child(ribs)
    rib_left = WorkPiece("Rib L")
    rib_left.natural_width_mm = 70
    rib_left.natural_height_mm = 40
    ribs.add_child(rib_left)
    rib_right = WorkPiece("Rib R")
    ribs.add_child(rib_right)
    fuselage = WorkPiece("Fuselage")
    fuselage.natural_width_mm = 130
    fuselage.natural_height_mm = 60
    parts.add_child(fuselage)
    parts_workflow.add_step(CutStep(name="Contour outer"))
    inner = CutStep(name="Contour inner")
    inner.workpiece_uids = [rib_left.uid, rib_right.uid]
    parts_workflow.add_step(inner)

    names = Layer("Names")
    doc.add_layer(names)
    names_workflow = names.workflows[0]
    name = WorkPiece("Fuselage name")
    names.add_child(name)
    names_workflow.add_step(EngraveStep(name="Engrave"))

    asset = StockAsset(name="Balsa 3 mm")
    asset.thickness = 3.0
    doc.add_asset(asset)
    doc.layers[0].add_child(
        StockItem(stock_asset_uid=asset.uid, name="Balsa 3 mm")
    )
    return doc


def test_stock_spec(doc):
    stock = doc.stock_items[0]
    spec = StockNode.build_spec(stock, 1, set())
    assert spec.kind == "stock"
    assert spec.label == "Balsa 3 mm"
    assert spec.detail == "3.0 mm"
    assert spec.eye is True and spec.on is True
    assert spec.has_children is False

    stock.visible = False
    spec = StockNode.build_spec(stock, 1, set())
    assert spec.on is False


def test_stock_spec_selection(doc):
    stock = doc.stock_items[0]
    spec = StockNode.build_spec(stock, 1, {stock.uid})
    assert spec.selected is True


def test_group_spec(doc):
    group = doc.layers[0].content_items[0]
    spec = GroupNode.build_spec(group, 1)
    assert spec.kind == "group"
    assert spec.label == "Ribs"
    assert spec.detail == "2 parts"
    assert spec.eye is True and spec.on is True
    assert spec.has_children is True
    assert spec.expanded is False

    spec = GroupNode.build_spec(group, 1, expanded={group.uid})
    assert spec.expanded is True

    group.visible = False
    assert GroupNode.build_spec(group, 1).on is False


def test_workpiece_spec(doc):
    workpiece = doc.layers[0].all_workpieces[0]
    spec = WorkPieceNode.build_spec(workpiece, 2)
    assert spec.kind == "workpiece"
    assert spec.label == "Rib L"
    assert spec.detail == "70 × 40 mm"
    assert spec.eye is True and spec.on is True
    assert spec.has_children is False
    assert spec.expanded is False

    spec = WorkPieceNode.build_spec(workpiece, 2, expanded={workpiece.uid})
    assert spec.expanded is True

    workpiece.visible = False
    assert WorkPieceNode.build_spec(workpiece, 2).on is False


def test_step_parts_respects_step_scoping(doc):
    parts_layer = doc.layers[0]
    rib_left = parts_layer.all_workpieces[0]
    rib_right = parts_layer.all_workpieces[1]
    workflow = parts_layer.workflows[0]
    assert workflow is not None
    outer, inner = workflow.steps

    # A step without a filter applies to all parts; it is represented
    # by a single "All parts" row instead of listing them.
    assert step_parts(outer) == []

    assert [wp.name for wp in step_parts(inner)] == [
        rib_left.name,
        rib_right.name,
    ]


def test_step_parts_is_empty_for_geometry_less_steps(doc):
    class NoPartsStep(CutStep):
        needs_workpieces = False

    workflow = doc.layers[0].workflows[0]
    step = NoPartsStep(name="Command")
    workflow.add_step(step)

    assert step_parts(step) == []


def test_step_spec(doc):
    parts_workflow = doc.layers[0].workflows[0]
    step = parts_workflow.steps[0]
    spec = StepNode.build_spec(step, 2)
    assert spec.kind == "step"
    assert spec.label == "Contour outer"
    assert spec.icon == "cut-symbolic"
    assert spec.detail == ""
    assert spec.on is True
    assert spec.has_children is True
    assert spec.expanded is False

    spec = StepNode.build_spec(step, 2, expanded={step.uid})
    assert spec.expanded is True

    step.visible = False
    assert StepNode.build_spec(step, 2).on is False


def test_step_spec_has_no_children_for_geometry_less_steps(doc):
    class NoPartsStep(CutStep):
        needs_workpieces = False

    step = NoPartsStep(name="Command")
    doc.layers[0].workflows[0].add_step(step)

    assert StepNode.build_spec(step).has_children is False


def test_workflow_spec(doc):
    parts = doc.layers[0]
    workflow = parts.workflows[0]
    spec = WorkflowNode.build_spec(workflow, 1)
    assert spec.kind == "workflow"
    assert spec.label == "Workflow 1"
    assert spec.color == workflow.color
    assert spec.detail == ""
    assert spec.subtitle == "Contour outer, Contour inner"
    assert spec.has_children is True
    assert spec.expanded is False

    spec = WorkflowNode.build_spec(workflow, 1, expanded={workflow.uid})
    assert spec.expanded is True

    workflow.set_visible(False)
    spec = WorkflowNode.build_spec(workflow, 1)
    assert spec.on is False
    assert spec.disabled is False

    workflow.set_enabled(False)
    spec = WorkflowNode.build_spec(workflow, 1)
    assert spec.on is False
    assert spec.disabled is True


def test_workflow_spec_truncates_the_step_subtitle(doc):
    workflow = doc.layers[0].workflows[0]
    workflow.add_step(CutStep(name="Third"))
    workflow.add_step(CutStep(name="Fourth"))

    spec = WorkflowNode.build_spec(workflow, 1)

    assert spec.subtitle == ("Contour outer, Contour inner, Third, … [1 more]")


def test_workflow_spec_includes_the_operation_mode(doc):
    workflow = doc.layers[1].workflows[0]
    workflow.set_steps([DitherEngraveStep(name="Engrave")])

    spec = WorkflowNode.build_spec(workflow, 1)

    assert spec.subtitle == "Engrave (Dither)"


def test_workflow_spec_without_steps_has_no_children(doc):
    workflow = doc.layers[0].workflows[0]
    workflow.set_steps([])

    spec = WorkflowNode.build_spec(workflow, 1)

    assert spec.has_children is False


def test_part_spec(doc):
    parts = doc.layers[0]
    rib_left = parts.all_workpieces[0]
    fuselage = parts.all_workpieces[-1]

    spec = PartNode.build_spec(rib_left, 2)
    assert spec.kind == "part"
    assert spec.label == "Rib L"
    assert spec.icon == "model-symbolic"
    assert spec.detail == ""

    spec = PartNode.build_spec(fuselage, 2)
    assert spec.label == "Fuselage"
    assert spec.icon == "model-symbolic"
    assert spec.detail == ""

    fuselage.visible = False
    assert PartNode.build_spec(fuselage, 2).on is False


def test_all_parts_spec(doc):
    step = doc.layers[0].workflows[0].steps[0]

    spec = AllPartsNode.build_spec(step, 2)

    assert spec.kind == "all-parts"
    assert spec.label == "All parts"
    assert spec.icon == "layers-symbolic"
    assert (
        spec.icon != PartNode.build_spec(doc.layers[0].all_workpieces[0]).icon
    )
    assert spec.selectable is False


def test_part_spec_selection(doc):
    parts = doc.layers[0]
    rib_left = parts.all_workpieces[0]
    spec = PartNode.build_spec(rib_left, 2, {rib_left.uid})
    assert spec.selected is True


def test_workpiece_feature_rows(doc):
    from raygeo.geo import Geometry

    workpiece = doc.layers[0].all_workpieces[0]
    geometry = Geometry()
    geometry.move_to(0, 0)
    geometry.line_to(10, 0)
    geometry.line_to(10, 10)
    geometry.line_to(0, 10)
    geometry.close_path()
    inner = Geometry()
    inner.move_to(2, 2)
    inner.line_to(4, 2)
    inner.line_to(4, 4)
    inner.close_path()
    geometry.extend(inner)
    workpiece._edited_boundaries = geometry

    spec = WorkPieceNode.build_spec(workpiece, 2)
    assert spec.has_children is True
