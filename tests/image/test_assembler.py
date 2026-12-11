from unittest.mock import MagicMock

import pytest
from raygeo.geo import Geometry, Matrix

from rayforge.core.group import Group
from rayforge.core.import_spec import ImportSpec, LayerImportMode, RunOrder
from rayforge.core.source_asset import SourceAsset
from rayforge.core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
)
from rayforge.core.workflow import WorkflowByStep
from rayforge.core.workpiece import WorkPiece
from rayforge.image.assembler import ItemAssembler
from rayforge.image.structures import LayoutItem, SourceLayer


@pytest.fixture
def assembler():
    return ItemAssembler()


@pytest.fixture
def source():
    src = MagicMock(spec=SourceAsset)
    src.uid = "test-uid"
    return src


@pytest.fixture
def spec():
    return ImportSpec(PassthroughSpec())


@pytest.fixture
def mock_geo():
    geo = Geometry()
    geo.move_to(0, 0)
    geo.line_to(1, 1)
    return geo


def test_single_item_creation(assembler, source, spec, mock_geo):
    """
    Verifies that a single layout item creates a WorkPiece.
    """
    plan = [
        LayoutItem(
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 100, 100),
        )
    ]
    geometries: dict[str | None, Geometry] = {"some_layer": mock_geo}

    items, _workflows, source_layers = assembler.create_items(
        source, plan, spec, "TestFile", geometries
    )

    assert len(items) == 1
    assert source_layers == []
    wp = items[0]
    assert isinstance(wp, WorkPiece)
    assert wp.name == "TestFile"

    if isinstance(wp, WorkPiece) and wp.source_segment:
        assert wp.source_segment.source_asset_uid == "test-uid"
        assert wp.source_segment.crop_window_px == (0, 0, 100, 100)
        assert wp.source_segment.pristine_geometry is not None
        assert wp.source_segment.pristine_geometry is not mock_geo


def test_a_layerless_import_builds_no_workflow(
    assembler, source, spec, mock_geo
):
    """A file with no layers leaves the workflow to the caller."""
    spec = ImportSpec(PassthroughSpec(), run_order=RunOrder.LAYER_BY_LAYER)
    plan = [
        LayoutItem(
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 100, 100),
        )
    ]

    items, workflows, source_layers = assembler.create_items(
        source,
        plan,
        spec,
        "TestFile",
        {"some_layer": mock_geo},
    )

    assert len(items) == 1
    assert source_layers == []
    assert workflows == []


def test_a_flat_import_leaves_the_workflow_to_the_caller(
    assembler, source, mock_geo
):
    """Flat import merges the layers, so the file gives no steps."""
    spec = ImportSpec(
        PassthroughSpec(layer_source=LayerSource.FLAT),
        run_order=RunOrder.LAYER_BY_LAYER,
    )
    plan = [
        LayoutItem(
            layer_ids=["LayerA"],
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 10, 10),
        )
    ]

    items, workflows, source_layers = assembler.create_items(
        source,
        plan,
        spec,
        "TestFile",
        {"LayerA": mock_geo},
    )

    assert len(items) == 1
    assert source_layers
    assert workflows == []


def test_split_layers_creation(assembler, source, mock_geo):
    """
    Verifies that layout items with layer_ids create WorkPieces and
    report their source layers.
    """
    mock_geo_a = MagicMock(spec=Geometry)
    mock_geo_b = MagicMock(spec=Geometry)
    spec = ImportSpec(
        PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
    )
    plan = [
        LayoutItem(
            layer_ids=["LayerA"],
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 10, 10),
        ),
        LayoutItem(
            layer_ids=["LayerB"],
            world_matrix=Matrix.translation(10, 10),
            normalization_matrix=Matrix.identity(),
            crop_window=(20, 20, 10, 10),
        ),
    ]
    geometries: dict[str | None, Geometry] = {
        "LayerA": mock_geo_a,
        "LayerB": mock_geo_b,
    }

    items, _workflows, source_layers = assembler.create_items(
        source, plan, spec, "TestFile", geometries
    )

    assert len(items) == 2
    assert [info.layer_id for info in source_layers] == ["LayerA", "LayerB"]
    assert [info.name for info in source_layers] == ["LayerA", "LayerB"]

    wp_a = items[0]
    assert isinstance(wp_a, WorkPiece)
    assert wp_a.source_segment is not None
    assert wp_a.source_segment.layer_id == "LayerA"
    assert wp_a.source_segment.pristine_geometry is mock_geo_a

    wp_b = items[1]
    assert isinstance(wp_b, WorkPiece)
    assert wp_b.source_segment is not None
    assert wp_b.source_segment.pristine_geometry is mock_geo_b
    tx, ty = wp_b.matrix.get_translation()
    assert tx == 10.0
    assert ty == 10.0


def test_grouped_items_stay_in_one_group(assembler, source):
    """A block spanning layers stays a single group."""
    spec = ImportSpec(
        PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
    )
    loose = Geometry()
    loose.move_to(0, 0)
    loose.line_to(5, 5)
    piece_a = Geometry()
    piece_a.move_to(10, 10)
    piece_a.line_to(20, 20)
    piece_b = Geometry()
    piece_b.move_to(60, 60)
    piece_b.line_to(70, 70)
    plan = [
        LayoutItem(
            layer_ids=["A"],
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 20, 20),
            geometry=loose,
        ),
        LayoutItem(
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(10, 10, 60, 60),
            node_id="block-0",
            node_name="Block",
            geometry=piece_a,
            children=[
                LayoutItem(
                    layer_ids=["A"],
                    world_matrix=Matrix.identity(),
                    normalization_matrix=Matrix.identity(),
                    crop_window=(10, 10, 10, 10),
                    node_id="s-a",
                    geometry=piece_a,
                ),
                LayoutItem(
                    layer_ids=["B"],
                    world_matrix=Matrix.identity(),
                    normalization_matrix=Matrix.identity(),
                    crop_window=(60, 60, 10, 10),
                    node_id="s-b",
                    geometry=piece_b,
                ),
            ],
        ),
    ]

    items, _workflows, source_layers = assembler.create_items(
        source, plan, spec, "TestFile", {}
    )

    assert [info.layer_id for info in source_layers] == ["A", "B"]
    assert len(items) == 2
    loose_wp, group = items
    assert isinstance(loose_wp, WorkPiece)
    assert loose_wp.source_segment is not None
    assert loose_wp.source_segment.pristine_geometry is loose

    assert isinstance(group, Group)
    assert group.name == "Block"
    group_wp_a, group_wp_b = group.children
    assert isinstance(group_wp_a, WorkPiece)
    assert group_wp_a.source_segment is not None
    assert group_wp_a.source_segment.pristine_geometry is piece_a

    assert isinstance(group_wp_b, WorkPiece)
    assert group_wp_b.source_segment is not None
    assert group_wp_b.source_segment.pristine_geometry is piece_b


def test_flattened_groups_stay_at_the_top_level(assembler, source):
    spec = ImportSpec(PassthroughSpec(layer_source=LayerSource.FLAT))
    block = Geometry()
    block.move_to(10, 10)
    block.line_to(20, 20)
    loose = Geometry()
    loose.move_to(0, 0)
    loose.line_to(5, 5)
    plan = [
        LayoutItem(
            world_matrix=Matrix.translation(10, 10) @ Matrix.scale(10, 10),
            normalization_matrix=Matrix.identity(),
            crop_window=(10, 10, 10, 10),
            node_id="block-0",
            node_name="Block",
            geometry=block,
            as_group=True,
        ),
        LayoutItem(
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 5, 5),
            geometry=loose,
        ),
    ]

    items, _workflows, source_layers = assembler.create_items(
        source, plan, spec, "TestFile", {}
    )

    assert source_layers == []
    assert len(items) == 2
    assert isinstance(items[0], Group)
    assert items[0].name == "Block"
    assert items[0].matrix.get_translation() == pytest.approx((10.0, 10.0))
    assert items[0].matrix.get_abs_scale() == pytest.approx((10.0, 10.0))
    assert isinstance(items[1], WorkPiece)


def _layer_item(layer_id: str) -> LayoutItem:
    return LayoutItem(
        layer_ids=[layer_id],
        world_matrix=Matrix.identity(),
        normalization_matrix=Matrix.identity(),
        crop_window=(0, 0, 10, 10),
    )


def _colors_by_layer(
    assembler, source, active: list[str], layer_order: list[str]
) -> dict[str, str]:
    """The color each active source layer is given for an import.

    ``layer_order`` is the file's full layer list, which the importer
    passes so colors do not depend on the active selection.
    """
    plan = [_layer_item(layer_id) for layer_id in active]
    geometries = {layer_id: MagicMock(spec=Geometry) for layer_id in active}
    spec = ImportSpec(
        PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
    )

    _, _workflows, source_layers = assembler.create_items(
        source,
        plan,
        spec,
        "TestFile",
        geometries,
        layers=[
            SourceLayer(layer_id=layer_id, order=index)
            for index, layer_id in enumerate(layer_order)
        ],
    )
    return {info.layer_id: info.color for info in source_layers}


def test_a_layers_color_does_not_change_when_another_is_hidden(
    assembler, source
):
    """Toggling a layer must not recolor the layers that stay active.

    The import dialog regenerates the preview on every layer toggle, so
    a color assigned by position in the active set would make the whole
    preview shuffle whenever a user hides one layer.
    """
    all_layers = ["A", "B", "C"]
    full = _colors_by_layer(assembler, source, all_layers, all_layers)
    without_b = _colors_by_layer(assembler, source, ["A", "C"], all_layers)

    assert without_b["A"] == full["A"]
    assert without_b["C"] == full["C"]
    assert full["A"] != full["B"] != full["C"]


def test_colors_hold_when_the_first_layer_is_hidden(assembler, source):
    """Hiding the first layer does not shift the rest of the palette."""
    all_layers = ["A", "B", "C"]
    full = _colors_by_layer(assembler, source, all_layers, all_layers)
    without_a = _colors_by_layer(assembler, source, ["B", "C"], all_layers)

    assert without_a["B"] == full["B"]
    assert without_a["C"] == full["C"]


def test_an_explicit_layer_color_wins(assembler, source):
    """A color the source file defines is not replaced by the palette."""
    plan = [
        LayoutItem(
            layer_ids=["A"],
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 10, 10),
            color="#123456",
        ),
        _layer_item("B"),
    ]
    geometries = {"A": MagicMock(spec=Geometry), "B": MagicMock(spec=Geometry)}
    spec = ImportSpec(
        PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
    )

    _, _workflows, source_layers = assembler.create_items(
        source,
        plan,
        spec,
        "TestFile",
        geometries,
        layers=[SourceLayer(layer_id="A"), SourceLayer(layer_id="B")],
    )

    colors = {info.layer_id: info.color for info in source_layers}
    assert colors["A"] == "#123456"
    assert colors["B"] != "#123456"


def test_a_layer_without_a_listed_order_still_gets_a_color(assembler, source):
    """An importer that reports no layer list falls back to the plan."""
    colors = _colors_by_layer(assembler, source, ["A", "B"], [])

    assert set(colors) == {"A", "B"}
    assert colors["A"] != colors["B"]


def test_a_step_is_named_after_its_operation_and_layer(
    context_initializer,
):
    """A layer's step says what it does and which layer it does it to."""
    workflow = WorkflowByStep("wf")

    ItemAssembler.apply_settings_to_workflow(workflow, "Inside", {})

    assert [step.name for step in workflow.steps] == ["Contour Inside"]


def test_a_color_layer_is_named_after_the_operation_and_color(
    context_initializer,
):
    """A colour layer carries its color, not its generated label."""
    workflow = WorkflowByStep("wf")

    ItemAssembler.apply_settings_to_workflow(
        workflow,
        "Color #ff0000",
        {},
        name_is_color=True,
        layer_id="#ff0000",
    )

    assert [step.name for step in workflow.steps] == ["Contour #ff0000"]


def test_a_nameless_layer_is_named_after_its_operation(
    context_initializer,
):
    """A layer with no name has nothing to append to the operation."""
    workflow = WorkflowByStep("wf")

    ItemAssembler.apply_settings_to_workflow(workflow, "", {})

    assert [step.name for step in workflow.steps] == ["Contour"]
