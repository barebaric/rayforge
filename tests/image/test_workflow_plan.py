"""Tests for the workflow plan Phase 5 builds a workflow from."""

from raygeo.geo import Geometry

from rayforge.core.group import Group
from rayforge.core.import_spec import ImportSpec, LayerImportMode, RunOrder
from rayforge.core.source_asset_segment import SourceAssetSegment
from rayforge.core.vectorization_spec import (
    PassthroughSpec,
)
from rayforge.core.workpiece import WorkPiece
from rayforge.image.assembler import ItemAssembler
from rayforge.image.structures import SourceLayerInfo


def _spec() -> ImportSpec:
    return ImportSpec(
        PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
    )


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
        import_spec=_spec(),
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
    settings = {"step_type": "EngraveStep"} if engraving else None
    return SourceLayerInfo(
        layer_id=layer_id,
        name=name,
        target_uids=[part.uid for part in parts],
        settings=settings,
    )


def test_a_layer_with_no_targets_gets_no_step():
    """A plan has one step per layer that actually covers something."""
    part = _part("Cut", "cut", _outline())
    plan = ItemAssembler.plan_workflow(
        [part], [_layer("cut", "Cut", part)], RunOrder.LAYER_BY_LAYER
    )

    assert [step.name for step in plan.steps] == ["Cut"]
    assert plan.run_order is RunOrder.LAYER_BY_LAYER


def test_each_layer_becomes_one_step():
    cut = _part("Cut", "cut", _outline())
    engrave = _part("Engrave", "engrave", _outline())
    layers = [_layer("cut", "Cut", cut), _layer("engrave", "Engrave", engrave)]

    plan = ItemAssembler.plan_workflow(
        [cut, engrave], layers, RunOrder.LAYER_BY_LAYER
    )

    assert [step.name for step in plan.steps] == ["Cut", "Engrave"]
    assert [step.target_uids for step in plan.steps] == [
        [cut.uid],
        [engrave.uid],
    ]
    assert plan.run_order is RunOrder.LAYER_BY_LAYER


def test_engraving_layers_run_before_cutting_ones():
    cut = _part("Cut", "cut", _outline())
    engrave = _part("Engrave", "engrave", _outline())
    layers = [
        _layer("cut", "Cut", cut),
        _layer("engrave", "Engrave", engrave, engraving=True),
    ]

    plan = ItemAssembler.plan_workflow(
        [cut, engrave], layers, RunOrder.LAYER_BY_LAYER
    )

    assert [step.name for step in plan.steps] == ["Engrave", "Cut"]
    assert [step.engraving for step in plan.steps] == [True, False]


def test_a_color_rule_can_make_a_layer_engraving():
    """A colour rule naming an engrave class moves that layer first."""
    cut = _part("Cut", "#00ff00", _outline())
    engrave = _part("Engrave", "#ff0000", _outline())
    layers = [
        SourceLayerInfo(
            layer_id="#00ff00",
            name="Color #00ff00",
            color="#00ff00",
            target_uids=[cut.uid],
        ),
        SourceLayerInfo(
            layer_id="#ff0000",
            name="Color #ff0000",
            color="#ff0000",
            target_uids=[engrave.uid],
        ),
    ]

    plan = ItemAssembler.plan_workflow(
        [cut, engrave],
        layers,
        RunOrder.LAYER_BY_LAYER,
        step_type_of=lambda color: (
            "EngraveStep" if color == "#ff0000" else None
        ),
    )

    assert [step.layer_id for step in plan.steps] == ["#ff0000", "#00ff00"]
    assert [step.engraving for step in plan.steps] == [True, False]


def test_a_layer_the_source_does_not_call_engraving_is_cut():
    part = _part("Both", "both", _outline())
    plan = ItemAssembler.plan_workflow(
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

    plan = ItemAssembler.plan_workflow([group], layers, RunOrder.AUTO)

    assert plan.run_order is RunOrder.LAYER_BY_LAYER


def test_auto_runs_part_by_part_when_a_group_spans_layers():
    part = _part("Part", "cut", _outline())
    other = _part("Part", "engrave", _outline())
    group = Group("Assembly")
    group.add_child(part)
    group.add_child(other)
    layers = [_layer("cut", "Cut", part), _layer("engrave", "Engrave", other)]

    plan = ItemAssembler.plan_workflow([group], layers, RunOrder.PART_BY_PART)

    assert plan.run_order is RunOrder.PART_BY_PART


def test_auto_picks_part_by_part_for_a_group_that_spans_layers():
    part = _part("Part", "cut", _outline())
    other = _part("Part", "engrave", _outline())
    group = Group("Assembly")
    group.add_child(part)
    group.add_child(other)
    layers = [_layer("cut", "Cut", part), _layer("engrave", "Engrave", other)]

    plan = ItemAssembler.plan_workflow([group], layers, RunOrder.AUTO)

    assert plan.run_order is RunOrder.PART_BY_PART


def test_a_layer_without_parts_gets_no_step():
    part = _part("Cut", "cut", _outline())
    layers = [_layer("cut", "Cut", part), _layer("empty", "Empty")]

    plan = ItemAssembler.plan_workflow([part], layers, RunOrder.LAYER_BY_LAYER)

    assert [step.layer_id for step in plan.steps] == ["cut"]


def test_a_part_without_a_layer_is_not_a_step_of_its_own():
    part = _part("Loose", None, _outline())
    plan = ItemAssembler.plan_workflow([part], [], RunOrder.LAYER_BY_LAYER)

    assert plan.steps == []
