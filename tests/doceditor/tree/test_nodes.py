"""Tests for the per-node spec builders."""

import pytest

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.step import Step
from rayforge.core.stock import StockItem
from rayforge.core.stock_asset import StockAsset
from rayforge.core.workflow import Workflow
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.context import RowContext
from rayforge.doceditor.tree.expansion import ExpansionState
from rayforge.doceditor.tree.group_node import GroupNode
from rayforge.doceditor.tree.part_node import PartNode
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


def _context(doc, expanded=(), selected=()) -> RowContext:
    """A build context whose only decision is what is unfolded.

    ``expanded`` holds the uids that should be unfolded; the row class
    each belongs to only matters for kinds that start folded, and the
    tests expand them individually.
    """
    expansion = ExpansionState()
    for uid in expanded:
        expansion.expand(uid)
    return RowContext.for_doc(doc, expansion, selected, None)


@pytest.fixture
def doc() -> Doc:
    doc = Doc()

    parts_workflow = doc.workflows[0]
    ribs = Group("Ribs")
    doc.add_child(ribs)
    rib_left = WorkPiece("Rib L")
    rib_left.natural_width_mm = 70
    rib_left.natural_height_mm = 40
    ribs.add_child(rib_left)
    rib_right = WorkPiece("Rib R")
    ribs.add_child(rib_right)
    fuselage = WorkPiece("Fuselage")
    fuselage.natural_width_mm = 130
    fuselage.natural_height_mm = 60
    doc.add_child(fuselage)
    outer = CutStep(name="Contour outer")
    outer.set_workpiece_uids([wp.uid for wp in doc.all_workpieces])
    parts_workflow.add_step(outer)
    inner = CutStep(name="Contour inner")
    inner.set_workpiece_uids([rib_left.uid, rib_right.uid])
    parts_workflow.add_step(inner)

    names_workflow = Workflow("Names")
    names_workflow.setup_uid = doc.setups[0].uid
    doc.add_child(names_workflow)
    name = WorkPiece("Fuselage name")
    doc.add_child(name)
    engrave = EngraveStep(name="Engrave")
    engrave.set_workpiece_uids([name.uid])
    names_workflow.add_step(engrave)

    asset = StockAsset(name="Balsa 3 mm")
    asset.thickness = 3.0
    doc.add_asset(asset)
    stock = StockItem(stock_asset_uid=asset.uid, name="Balsa 3 mm")
    doc.add_child(stock)
    doc.setups[0].add_stock_uid(stock.uid)
    return doc


def test_stock_spec(doc):
    stock = doc.stock_items[0]
    spec = StockNode.build_spec(stock, 1, _context(doc))
    assert spec.kind == "stock"
    assert spec.label == "Balsa 3 mm"
    assert spec.detail == "3.0 mm"
    assert spec.eye is True and spec.on is True
    assert spec.multi_selectable is True
    assert spec.has_children is False

    stock.visible = False
    spec = StockNode.build_spec(stock, 1, _context(doc))
    assert spec.on is False


def test_stock_spec_selection(doc):
    stock = doc.stock_items[0]
    spec = StockNode.build_spec(stock, 1, _context(doc, selected={stock.uid}))
    assert spec.selected is True


def test_group_spec(doc):
    group = doc.content_items[0]
    spec = GroupNode.build_spec(group, 1, _context(doc))
    assert spec.kind == "group"
    assert spec.label == "Ribs"
    assert spec.detail == "2 parts"
    assert spec.eye is True and spec.on is True
    assert spec.multi_selectable is True
    assert spec.has_children is True
    # A group starts unfolded, like it always has in the tree.
    assert spec.expanded is True

    group.visible = False
    assert GroupNode.build_spec(group, 1, _context(doc)).on is False


def test_workpiece_spec(doc):
    workpiece = doc.all_workpieces[0]
    spec = WorkPieceNode.build_spec(workpiece, 2, _context(doc))
    assert spec.kind == "workpiece"
    assert spec.label == "Rib L"
    assert spec.detail == "70 × 40 mm"
    assert spec.eye is True and spec.on is True
    assert spec.multi_selectable is True
    assert spec.has_children is False
    assert spec.expanded is False

    spec = WorkPieceNode.build_spec(
        workpiece, 2, _context(doc, expanded=[workpiece.uid])
    )
    assert spec.expanded is True

    workpiece.visible = False
    assert WorkPieceNode.build_spec(workpiece, 2, _context(doc)).on is False


def test_step_parts_respects_step_scoping(doc):
    workflow = doc.workflows[0]
    assert workflow is not None
    outer, inner = workflow.steps

    # A step without a filter applies to all of the workflow's parts.
    assert [wp.name for wp in step_parts(outer)] == [
        "Rib L",
        "Rib R",
        "Fuselage",
    ]
    assert [wp.name for wp in step_parts(inner)] == ["Rib L", "Rib R"]


def test_step_parts_is_empty_for_geometry_less_steps(doc):
    class NoPartsStep(CutStep):
        needs_workpieces = False

    workflow = doc.workflows[0]
    step = NoPartsStep(name="Command")
    workflow.add_step(step)

    assert step_parts(step) == []


def test_step_spec(doc):
    parts_workflow = doc.workflows[0]
    step = parts_workflow.steps[0]
    spec = StepNode.build_spec(step, 2, _context(doc))
    assert spec.kind == "step"
    assert spec.label == "Contour outer"
    assert spec.icon == "cut-symbolic"
    assert spec.detail == ""
    assert spec.on is True
    assert spec.multi_selectable is False
    assert spec.has_children is True
    # A step starts unfolded so its parts are visible right away.
    assert spec.expanded is True

    step.visible = False
    assert StepNode.build_spec(step, 2, _context(doc)).on is False


def test_step_spec_has_no_children_for_geometry_less_steps(doc):
    class NoPartsStep(CutStep):
        needs_workpieces = False

    step = NoPartsStep(name="Command")
    doc.workflows[0].add_step(step)

    assert StepNode.build_spec(step, 2, _context(doc)).has_children is False


def test_workflow_spec(doc):
    parts = doc
    workflow = parts.workflows[0]
    spec = WorkflowNode.build_spec(workflow, 1, _context(doc))
    assert spec.kind == "workflow"
    assert spec.label == "Workflow 1"
    assert spec.color == workflow.color
    assert spec.detail == ""
    assert spec.subtitle == "Contour outer, Contour inner"
    assert spec.multi_selectable is False
    assert spec.has_children is True
    # A workflow starts unfolded, like it always has in the tree.
    assert spec.expanded is True

    workflow.set_visible(False)
    spec = WorkflowNode.build_spec(workflow, 1, _context(doc))
    assert spec.on is False
    assert spec.disabled is False

    workflow.set_enabled(False)
    spec = WorkflowNode.build_spec(workflow, 1, _context(doc))
    assert spec.on is False
    assert spec.disabled is True


def test_workflow_spec_truncates_the_step_subtitle(doc):
    workflow = doc.workflows[0]
    workflow.add_step(CutStep(name="Third"))
    workflow.add_step(CutStep(name="Fourth"))

    spec = WorkflowNode.build_spec(workflow, 1, _context(doc))

    assert spec.subtitle == ("Contour outer, Contour inner, Third, … [1 more]")


def test_workflow_spec_includes_the_operation_mode(doc):
    workflow = doc.workflows[1]
    workflow.set_steps([DitherEngraveStep(name="Engrave")])

    spec = WorkflowNode.build_spec(workflow, 1, _context(doc))

    assert spec.subtitle == "Engrave (Dither)"


def test_workflow_spec_without_steps_has_no_children(doc):
    workflow = doc.workflows[0]
    workflow.set_steps([])

    spec = WorkflowNode.build_spec(workflow, 1, _context(doc))

    assert spec.has_children is False


def test_part_spec(doc):
    workflow = doc.workflows[0]
    rib_left = doc.all_workpieces[0]
    fuselage = next(wp for wp in doc.all_workpieces if wp.name == "Fuselage")

    spec = PartNode.build_spec((workflow, rib_left), 2, _context(doc))
    assert spec.kind == "part"
    assert spec.label == "Rib L"
    assert spec.icon == "model-symbolic"
    assert spec.eye is True and spec.on is True
    assert spec.multi_selectable is True
    assert spec.detail == ""

    spec = PartNode.build_spec((workflow, fuselage), 2, _context(doc))
    assert spec.label == "Fuselage"
    assert spec.icon == "model-symbolic"
    assert spec.eye is True
    assert spec.detail == ""

    fuselage.visible = False
    assert (
        PartNode.build_spec((workflow, fuselage), 2, _context(doc)).on is False
    )


def test_part_spec_selection(doc):
    workflow = doc.workflows[0]
    rib_left = doc.all_workpieces[0]
    spec = PartNode.build_spec(
        (workflow, rib_left), 2, _context(doc, selected={rib_left.uid})
    )
    assert spec.selected is True


def test_workpiece_feature_rows(doc):
    from raygeo.geo import Geometry

    workpiece = doc.all_workpieces[0]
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

    spec = WorkPieceNode.build_spec(workpiece, 2, _context(doc))
    assert spec.has_children is True
