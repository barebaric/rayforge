"""Tests for the per-node spec builders."""

import pytest

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.import_spec import ImportSpec
from rayforge.core.source_asset_segment import SourceAssetSegment
from rayforge.core.step import Step
from rayforge.core.step_target import StepTarget
from rayforge.core.stock import StockItem
from rayforge.core.stock_asset import StockAsset
from rayforge.core.vectorization_spec import PassthroughSpec
from rayforge.core.workflow import WorkflowByPart, WorkflowByStep
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.nodes import build_rows, node_registry
from rayforge.doceditor.tree.specs import (
    TreeState,
    group_spec,
    step_spec,
    step_targets,
    stock_spec,
    target_spec,
    workflow_spec,
    workpiece_spec,
)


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


def _state(doc, expanded=(), selected=()) -> TreeState:
    """The state one spec build needs: fold overrides and the selection.

    The default comes from the registry, exactly as the real walk passes
    it, so a builder under test folds the way it does in the tree.
    """
    overrides = {uid: True for uid in expanded}
    return TreeState(
        doc,
        overrides,
        selected,
        default_expanded=node_registry.expanded_default,
    )


def step_rows(doc, step):
    """The step's own row and the rows underneath it."""
    rows = build_rows(doc)
    start = next(
        index
        for index, row in enumerate(rows)
        if row.kind == "step" and row.uid == step.uid
    )
    depth = rows[start].depth
    out = [rows[start]]
    for row in rows[start + 1 :]:
        if row.depth <= depth:
            break
        out.append(row)
    return out


def find_step_row(doc, step):
    """The spec for one step, found in the full build."""
    for spec in build_rows(doc):
        if spec.kind == "step" and spec.uid == step.uid:
            return spec
    raise AssertionError("step has no row")


@pytest.fixture
def doc() -> Doc:
    doc = Doc()

    # Steps name their own targets, which these tests scope differently.
    parts_workflow = WorkflowByStep("Parts")
    parts_workflow.setup_uid = doc.setups[0].uid
    doc.add_child(parts_workflow)
    doc.remove_child(doc.workflows[0])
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
    outer.set_target_uids([wp.uid for wp in doc.all_workpieces])
    parts_workflow.add_step(outer)
    inner = CutStep(name="Contour inner")
    inner.set_target_uids([rib_left.uid, rib_right.uid])
    parts_workflow.add_step(inner)

    names_workflow = WorkflowByStep("Names")
    names_workflow.setup_uid = doc.setups[0].uid
    doc.add_child(names_workflow)
    name = WorkPiece("Fuselage name")
    doc.add_child(name)
    engrave = EngraveStep(name="Engrave")
    engrave.set_target_uids([name.uid])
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
    spec = stock_spec(stock, 1, _state(doc))
    assert spec.kind == "stock"
    assert spec.label == "Balsa 3 mm"
    assert spec.detail == "3.0 mm"
    assert spec.eye is True and spec.on is True
    assert spec.multi_selectable is True
    assert spec.has_children is False

    stock.visible = False
    spec = stock_spec(stock, 1, _state(doc))
    assert spec.on is False


def test_stock_spec_selection(doc):
    stock = doc.stock_items[0]
    spec = stock_spec(stock, 1, _state(doc, selected={stock.uid}))
    assert spec.selected is True


def test_group_spec(doc):
    group = doc.content_items[0]
    spec = group_spec(group, 1, _state(doc))
    assert spec.kind == "group"
    assert spec.label == "Ribs"
    assert spec.detail == "2 parts"
    assert spec.eye is True and spec.on is True
    assert spec.multi_selectable is True
    assert spec.has_children is True
    # A group starts unfolded, like it always has in the tree.
    assert spec.expanded is True

    group.visible = False
    assert group_spec(group, 1, _state(doc)).on is False


def test_workpiece_spec(doc):
    workpiece = doc.all_workpieces[0]
    spec = workpiece_spec(workpiece, 2, _state(doc))
    assert spec.kind == "workpiece"
    assert spec.label == "Rib L"
    assert spec.detail == "70 × 40 mm"
    assert spec.eye is True and spec.on is True
    assert spec.multi_selectable is True
    assert spec.has_children is False
    assert spec.expanded is False

    spec = workpiece_spec(workpiece, 2, _state(doc, expanded=[workpiece.uid]))
    assert spec.expanded is True

    workpiece.visible = False
    assert workpiece_spec(workpiece, 2, _state(doc)).on is False


def test_step_targets_respects_step_scoping(doc):
    """A step that names its own targets runs for only those."""
    workflow = doc.workflows[0]
    assert workflow is not None
    outer, inner = workflow.steps
    outer.set_target_uids(
        [wp.uid for wp in doc.all_workpieces if wp.name != "Fuselage name"]
    )
    inner.set_target_uids([wp.uid for wp in doc.all_workpieces[:2]])

    assert [item.name for item in step_targets(outer, doc)] == [
        "Rib L",
        "Rib R",
        "Fuselage",
    ]
    assert [item.name for item in step_targets(inner, doc)] == [
        "Rib L",
        "Rib R",
    ]


def test_a_new_step_targets_every_part_of_its_workflow():
    """A step added without targets takes the workflow's own."""
    doc = Doc()
    doc.remove_child(doc.workflows[0])
    part = WorkPiece("P")
    doc.add_child(part)
    workflow = WorkflowByStep("Stepwise")
    workflow.setup_uid = doc.setups[0].uid
    doc.add_child(workflow)
    first = CutStep(name="First")
    second = CutStep(name="Second")
    workflow.add_step(first)
    workflow.add_step(second)

    assert first.target_uids == [part.uid]
    assert second.target_uids == [part.uid]

    assert [item.name for item in step_targets(first, doc)] == ["P"]
    assert [item.name for item in step_targets(second, doc)] == ["P"]


def test_step_targets_is_empty_for_geometry_less_steps(doc):
    class NoPartsStep(CutStep):
        needs_workpieces = False

    workflow = doc.workflows[0]
    step = NoPartsStep(name="Command")
    workflow.add_step(step)

    assert step_targets(step, doc) == []


def test_step_spec(doc):
    parts_workflow = doc.workflows[0]
    step = parts_workflow.steps[0]
    spec = find_step_row(doc, step)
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
    assert (
        build_rows(doc, _state(doc).overrides)[0]
        and find_step_row(doc, step).on is False
    )


def test_step_spec_has_no_children_for_geometry_less_steps(doc):
    class NoPartsStep(CutStep):
        needs_workpieces = False

    step = NoPartsStep(name="Command")
    doc.workflows[0].add_step(step)

    assert (
        build_rows(doc, _state(doc).overrides)[0]
        and find_step_row(doc, step).has_children is False
    )


def test_workflow_spec(doc):
    parts = doc
    workflow = parts.workflows[0]
    spec = workflow_spec(workflow, 1, _state(doc))
    assert spec.kind == "workflow"
    assert spec.label == "Parts"
    assert spec.color == workflow.color
    assert spec.detail == ""
    assert spec.subtitle == "Step by Step"
    assert spec.icon == "layers-symbolic"
    assert spec.multi_selectable is False
    assert spec.has_children is True
    # A workflow starts unfolded, like it always has in the tree.
    assert spec.expanded is True

    workflow.set_visible(False)
    spec = workflow_spec(workflow, 1, _state(doc))
    assert spec.on is False
    assert spec.disabled is False

    workflow.set_enabled(False)
    spec = workflow_spec(workflow, 1, _state(doc))
    assert spec.on is False
    assert spec.disabled is True


def test_workflow_spec_shows_the_run_order(doc):
    partwise = WorkflowByPart("Partwise")
    doc.add_child(partwise)

    spec = workflow_spec(partwise, 1, _state(doc))

    assert spec.subtitle == "Part by Part"
    assert spec.icon == "batch-symbolic"


def test_workflow_spec_without_steps_has_no_children(doc):
    workflow = doc.workflows[0]
    workflow.set_steps([])

    spec = workflow_spec(workflow, 1, _state(doc))

    assert spec.has_children is False


def test_target_spec(doc):
    workflow = doc.workflows[0]
    rib_left = doc.all_workpieces[0]
    fuselage = next(wp for wp in doc.all_workpieces if wp.name == "Fuselage")

    spec = target_spec(
        (workflow.steps[0], rib_left),
        2,
        _state(doc, expanded=[workflow.steps[0].uid]),
    )
    assert spec.kind == "target"
    assert spec.label == "Rib L"
    assert spec.icon == "model-symbolic"
    assert spec.eye is True and spec.on is True
    assert spec.multi_selectable is True
    # A part row says which group holds it: imported parts are all
    # named after their layer, so the group is what tells them apart.
    assert spec.detail == "Ribs"

    spec = target_spec(
        (workflow.steps[0], fuselage),
        2,
        _state(doc, expanded=[workflow.steps[0].uid]),
    )
    assert spec.label == "Fuselage"
    assert spec.icon == "model-symbolic"
    assert spec.eye is True
    assert spec.detail == ""

    fuselage.visible = False
    assert (
        target_spec(
            (workflow.steps[0], fuselage),
            2,
            _state(doc, expanded=[workflow.steps[0].uid]),
        ).on
        is False
    )


def test_a_target_inside_a_group_names_its_group(doc):
    """Every part of one layer is called CUT, so the group tells them apart."""
    workflow = doc.workflows[0]
    step = workflow.steps[0]
    part = doc.all_workpieces[0]
    group = Group("Plate")
    doc.add_child(group)
    group.add_child(part)

    spec = target_spec((step, part), 2, _state(doc, expanded=[step.uid]))

    assert spec.label == part.name
    assert spec.detail == "Plate"


def test_a_scoped_group_target_shows_which_layer_it_runs(doc):
    """The row names the layer the step runs inside the group."""
    workflow = doc.workflows[0]
    step = workflow.steps[0]
    group = Group("block1")
    doc.add_child(group)
    for name, layer in (("Name", "name"), ("Inside", "inside")):
        part = WorkPiece(name)
        part.source_segment = SourceAssetSegment(
            source_asset_uid="asset",
            import_spec=ImportSpec(PassthroughSpec()),
            layer_id=layer,
        )
        group.add_child(part)
    step.set_targets([StepTarget(group.uid, ("name",))])

    spec = target_spec((step, group), 2, _state(doc, expanded=[step.uid]))

    assert spec.label == "block1"
    assert spec.detail == "Name"


def test_a_scope_that_selects_the_whole_group_shows_the_part_count(doc):
    """A scope that keeps every part reads like an unscoped group."""
    workflow = doc.workflows[0]
    step = workflow.steps[0]
    group = Group("block1")
    doc.add_child(group)
    for name in ("Name", "Inside"):
        part = WorkPiece(name)
        part.source_segment = SourceAssetSegment(
            source_asset_uid="asset",
            import_spec=ImportSpec(PassthroughSpec()),
            layer_id="cut",
        )
        group.add_child(part)
    step.set_targets([StepTarget(group.uid, ("cut",))])

    spec = target_spec((step, group), 2, _state(doc, expanded=[step.uid]))

    assert spec.detail == "2 parts"


def test_target_spec_selection(doc):
    workflow = doc.workflows[0]
    rib_left = doc.all_workpieces[0]
    step = workflow.steps[0]
    spec = target_spec(
        (step, rib_left),
        2,
        _state(doc, expanded=[step.uid], selected={rib_left.uid}),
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

    spec = workpiece_spec(workpiece, 2, _state(doc))
    assert spec.has_children is True


def test_folding_a_section_hides_its_children(doc):
    """The fold key must match what the model asks about.

    A section row's uid is namespaced (``section:stock``) while the model
    asks by section name; when the two disagreed a toggle was stored
    under a key nothing read and folding did nothing.
    """
    unfolded = build_rows(doc)
    folded = build_rows(doc, {"stock": False})

    assert any(spec.kind == "stock" for spec in unfolded)
    assert not any(spec.kind == "stock" for spec in folded)

    header = next(spec for spec in folded if spec.section == "stock")
    assert header.expanded is False


def test_folding_a_workflow_hides_its_steps(doc):
    workflow = doc.workflows[0]

    folded = build_rows(doc, {workflow.uid: False})

    assert not any(
        spec.kind == "step" and spec.uid == workflow.steps[0].uid
        for spec in folded
    )
    header = next(spec for spec in folded if spec.uid == workflow.uid)
    assert header.expanded is False


def test_assigning_a_group_to_a_step_renders_one_target_row(doc):
    """The whole gesture end to end, from the step to the rows."""
    workflow = doc.workflows[0]
    step = workflow.steps[0]
    ribs = doc.content_items[0]
    step.set_target_uids([ribs.uid])

    rows = [
        row
        for row in build_rows(doc, {step.uid: True})
        if row.kind == "target" and row.parent_uid == step.uid
    ]

    assert len(rows) == 1
    assert rows[0].label == "Ribs"
    assert rows[0].has_children is False
    # The group is still listed once in the Parts section as well.
    parts_rows = [
        row
        for row in build_rows(doc, {"parts": True})
        if row.kind == "group" and row.uid == ribs.uid
    ]
    assert len(parts_rows) == 1


def test_a_group_target_is_a_single_row(doc):
    """A group assignment is one row; its members are not listed.

    The assignment is the group, so listing the parts inside it would
    suggest each can be removed on its own when only the group can.
    """
    workflow = doc.workflows[0]
    step = workflow.steps[0]
    ribs = doc.content_items[0]
    step.set_target_uids([ribs.uid])

    rows = step_rows(doc, step)

    assert [row.kind for row in rows] == ["step", "target"]
    target = rows[1]
    assert target.label == "Ribs"
    assert target.icon == "layers-symbolic"
    assert target.detail == "2 parts"
    assert target.depth == rows[0].depth + 1
    assert target.multi_selectable is True
    assert target.has_children is False


def test_a_group_target_offers_nothing_to_fold(doc):
    """No row under a step has children to expand."""
    workflow = doc.workflows[0]
    step = workflow.steps[0]
    ribs = doc.content_items[0]
    step.set_target_uids([ribs.uid])

    rows = step_rows(doc, step)

    assert all(row.has_children is False for row in rows[1:])


def test_target_rows_follow_the_steps_own_order(doc):
    """A group and a part keep the order the step names them in."""
    workflow = doc.workflows[0]
    step = workflow.steps[0]
    ribs = doc.content_items[0]
    fuselage = next(
        item for item in doc.content_items if item.name == "Fuselage"
    )
    step.set_target_uids([fuselage.uid, ribs.uid])

    rows = step_rows(doc, step)

    assert [row.label for row in rows[1:]] == ["Fuselage", "Ribs"]


def test_a_step_row_shows_only_the_steps_own_color(doc):
    """A step row shows the step's color, never its workflow's.

    The workflow's color appears on the workflow's own row; repeating it
    on every child would say the step had chosen it. A step that has
    cleared its color shows no bar, which is also what tells the two
    apart at a glance.
    """
    workflow = doc.workflows[0]
    step = workflow.steps[0]
    step.set_color("#ff6600")

    assert step_spec(step, 1, _state(doc)).color == "#ff6600"

    step.set_color(None)
    assert step_spec(step, 1, _state(doc)).color is None


def test_a_step_color_falls_back_to_the_workflow():
    """The effective color is the step's own, or the workflow's."""
    step = Step(typelabel="Contour", name="Cut")

    assert step.effective_color("#00ccff") == "#00ccff"

    step.set_color("#ff6600")
    assert step.effective_color("#00ccff") == "#ff6600"
