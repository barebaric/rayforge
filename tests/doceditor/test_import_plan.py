"""Tests for how an import's work becomes a workflow."""

from raygeo.geo import Geometry

from rayforge.core.group import Group
from rayforge.core.source_asset_segment import SourceAssetSegment
from rayforge.core.vectorization_spec import (
    LayerImportMode,
    PassthroughSpec,
    RunOrder,
)
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.import_plan import (
    ImportPlan,
    describe_plan,
    plan_import,
)
from rayforge.image.structures import SourceLayerInfo


def _spec() -> PassthroughSpec:
    return PassthroughSpec(layer_import_mode=LayerImportMode.NEW_WORKFLOWS)


def _outline() -> Geometry:
    geo = Geometry()
    geo.move_to(0, 0)
    geo.line_to(10, 0)
    geo.line_to(10, 10)
    geo.line_to(0, 0)
    geo.close_path()
    return geo


def _part(name: str, layer_id: str | None, geometry: Geometry) -> WorkPiece:
    segment = SourceAssetSegment(
        source_asset_uid="asset",
        vectorization_spec=_spec(),
        layer_id=layer_id,
        pristine_geometry=geometry,
    )
    part = WorkPiece(name, source_segment=segment)
    part.natural_width_mm = 10.0
    part.natural_height_mm = 10.0
    return part


def _layer(
    layer_id: str,
    name: str,
    *parts: WorkPiece,
    engraving: bool = False,
) -> SourceLayerInfo:
    settings = {"_is_image_layer": True} if engraving else None
    return SourceLayerInfo(
        layer_id=layer_id,
        name=name,
        workpieces=list(parts),
        settings=settings,
    )


def test_without_a_run_order_the_import_keeps_one_workflow_per_layer():
    part = _part("Cut", "cut", _outline())
    plan = plan_import([part], [_layer("cut", "Cut", part)], None)

    assert plan.one_workflow is False
    assert plan.steps == []


def test_each_layer_becomes_one_step():
    cut = _part("Cut", "cut", _outline())
    engrave = _part("Engrave", "engrave", _outline())
    layers = [_layer("cut", "Cut", cut), _layer("engrave", "Engrave", engrave)]

    plan = plan_import([cut, engrave], layers, RunOrder.LAYER_BY_LAYER)

    assert plan.one_workflow is True
    assert [step.name for step in plan.steps] == ["Cut", "Engrave"]
    assert [step.targets for step in plan.steps] == [[cut], [engrave]]
    assert plan.run_order is RunOrder.LAYER_BY_LAYER
    assert plan.structure == "WorkflowByStepAdvanced"


def test_engraving_layers_run_before_cutting_ones():
    cut = _part("Cut", "cut", _outline())
    engrave = _part("Engrave", "engrave", _outline())
    layers = [
        _layer("cut", "Cut", cut),
        _layer("engrave", "Engrave", engrave, engraving=True),
    ]

    plan = plan_import([cut, engrave], layers, RunOrder.LAYER_BY_LAYER)

    assert [step.name for step in plan.steps] == ["Engrave", "Cut"]
    assert [step.engraving for step in plan.steps] == [True, False]


def test_a_layer_the_source_does_not_call_engraving_is_cut():
    part = _part("Both", "both", _outline())
    plan = plan_import(
        [part], [_layer("both", "Both", part)], RunOrder.LAYER_BY_LAYER
    )

    assert [step.engraving for step in plan.steps] == [False]


def test_auto_runs_layer_by_layer_when_no_group_spans_layers():
    cut = _part("Cut", "cut", _outline())
    engrave = _part("Engrave", "cut", _outline())
    group = Group("Part")
    group.add_child(cut)
    group.add_child(engrave)
    layers = [_layer("cut", "Cut", cut, engrave)]

    plan = plan_import([group], layers, RunOrder.AUTO)

    assert plan.run_order is RunOrder.LAYER_BY_LAYER
    assert plan.structure == "WorkflowByStepAdvanced"


def test_auto_runs_part_by_part_when_a_group_spans_layers():
    part = _part("Part", "cut", _outline())
    other = _part("Part", "engrave", _outline())
    group = Group("Assembly")
    group.add_child(part)
    group.add_child(other)
    layers = [_layer("cut", "Cut", part), _layer("engrave", "Engrave", other)]

    plan = plan_import([group], layers, RunOrder.PART_BY_PART)

    assert plan.run_order is RunOrder.PART_BY_PART
    assert plan.structure == "WorkflowByPartAdvanced"


def test_auto_picks_part_by_part_for_a_group_that_spans_layers():
    part = _part("Part", "cut", _outline())
    other = _part("Part", "engrave", _outline())
    group = Group("Assembly")
    group.add_child(part)
    group.add_child(other)
    layers = [_layer("cut", "Cut", part), _layer("engrave", "Engrave", other)]

    plan = plan_import([group], layers, RunOrder.AUTO)

    assert plan.run_order is RunOrder.PART_BY_PART
    assert plan.structure == "WorkflowByPartAdvanced"


def test_a_layer_without_parts_gets_no_step():
    part = _part("Cut", "cut", _outline())
    layers = [_layer("cut", "Cut", part), _layer("empty", "Empty")]

    plan = plan_import([part], layers, RunOrder.LAYER_BY_LAYER)

    assert [step.layer_id for step in plan.steps] == ["cut"]


def test_a_part_without_a_layer_is_not_a_step_of_its_own():
    part = _part("Loose", None, _outline())
    plan = plan_import([part], [], RunOrder.LAYER_BY_LAYER)

    assert plan.steps == []


def test_the_plan_describes_itself_for_the_dialog():
    assert describe_plan(
        ImportPlan(structure="", run_order=RunOrder.LAYER_BY_LAYER)
    )
    assert describe_plan(
        ImportPlan(structure="", run_order=RunOrder.PART_BY_PART)
    )
    assert describe_plan(ImportPlan(structure="", one_workflow=False))
