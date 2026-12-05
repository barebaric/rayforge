from unittest.mock import MagicMock

import pytest
from raygeo.geo import Geometry, Matrix

from rayforge.core.group import Group
from rayforge.core.source_asset import SourceAsset
from rayforge.core.vectorization_spec import LayerImportMode, PassthroughSpec
from rayforge.core.workpiece import WorkPiece
from rayforge.image.assembler import ItemAssembler
from rayforge.image.structures import LayoutItem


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
    return PassthroughSpec()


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
            layer_id=None,
            layer_name=None,
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 100, 100),
        )
    ]
    geometries: dict[str | None, Geometry] = {"some_layer": mock_geo}

    items, source_layers = assembler.create_items(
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


def test_split_layers_creation(assembler, source, mock_geo):
    """
    Verifies that layout items with layer_ids create WorkPieces and
    report their source layers.
    """
    mock_geo_a = MagicMock(spec=Geometry)
    mock_geo_b = MagicMock(spec=Geometry)
    spec = PassthroughSpec(layer_import_mode=LayerImportMode.NEW_WORKFLOWS)
    plan = [
        LayoutItem(
            layer_id="LayerA",
            layer_name="LayerA",
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 10, 10),
        ),
        LayoutItem(
            layer_id="LayerB",
            layer_name="LayerB",
            world_matrix=Matrix.translation(10, 10),
            normalization_matrix=Matrix.identity(),
            crop_window=(20, 20, 10, 10),
        ),
    ]
    geometries: dict[str | None, Geometry] = {
        "LayerA": mock_geo_a,
        "LayerB": mock_geo_b,
    }

    items, source_layers = assembler.create_items(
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
    spec = PassthroughSpec(layer_import_mode=LayerImportMode.NEW_WORKFLOWS)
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
            layer_id="A",
            layer_name="A",
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 20, 20),
            geometry=loose,
        ),
        LayoutItem(
            layer_id="A",
            layer_name="A",
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(10, 10, 10, 10),
            group_id="block-0",
            group_name="Block",
            geometry=piece_a,
        ),
        LayoutItem(
            layer_id="B",
            layer_name="B",
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(60, 60, 10, 10),
            group_id="block-0",
            group_name="Block",
            geometry=piece_b,
        ),
    ]

    items, source_layers = assembler.create_items(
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
    spec = PassthroughSpec(layer_import_mode=LayerImportMode.FLATTEN)
    block = Geometry()
    block.move_to(10, 10)
    block.line_to(20, 20)
    loose = Geometry()
    loose.move_to(0, 0)
    loose.line_to(5, 5)
    plan = [
        LayoutItem(
            layer_id=None,
            layer_name=None,
            world_matrix=Matrix.translation(10, 10) @ Matrix.scale(10, 10),
            normalization_matrix=Matrix.identity(),
            crop_window=(10, 10, 10, 10),
            group_id="block-0",
            group_name="Block",
            geometry=block,
        ),
        LayoutItem(
            layer_id=None,
            layer_name=None,
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 5, 5),
            geometry=loose,
        ),
    ]

    items, source_layers = assembler.create_items(
        source, plan, spec, "TestFile", {}
    )

    assert source_layers == []
    assert len(items) == 2
    assert isinstance(items[0], Group)
    assert items[0].name == "Block"
    assert items[0].matrix.get_translation() == pytest.approx((10.0, 10.0))
    assert items[0].matrix.get_abs_scale() == pytest.approx((10.0, 10.0))
    assert isinstance(items[1], WorkPiece)


def test_group_imported_layers_wraps_all_parts(assembler, source):
    """The import option turns the imported layers into one group."""
    spec = PassthroughSpec(
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
        group_imported_layers=True,
    )
    geo_a = MagicMock(spec=Geometry)
    geo_b = MagicMock(spec=Geometry)
    plan = [
        LayoutItem(
            layer_id="A",
            layer_name="A",
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 10, 10),
        ),
        LayoutItem(
            layer_id="B",
            layer_name="B",
            world_matrix=Matrix.translation(10, 10),
            normalization_matrix=Matrix.identity(),
            crop_window=(10, 10, 10, 10),
        ),
    ]

    items, source_layers = assembler.create_items(
        source, plan, spec, "TestFile", {"A": geo_a, "B": geo_b}
    )

    assert len(items) == 1
    group = items[0]
    assert isinstance(group, Group)
    assert group.name == "TestFile"
    assert [info.layer_id for info in source_layers] == ["A", "B"]
    assert [child.name for child in group.children] == ["A", "B"]

    # Wrapping must not move the parts in world space.
    pos_a = group.children[0].get_world_transform()
    assert pos_a.get_translation() == pytest.approx((0.0, 0.0))
    assert pos_a.get_abs_scale() == pytest.approx((1.0, 1.0))
    pos_b = group.children[1].get_world_transform()
    assert pos_b.get_translation() == pytest.approx((10.0, 10.0))
    assert pos_b.get_abs_scale() == pytest.approx((1.0, 1.0))


def test_group_imported_layers_needs_multiple_parts(assembler, source):
    """A single imported part is not wrapped in a one-child group."""
    spec = PassthroughSpec(group_imported_layers=True)
    plan = [
        LayoutItem(
            layer_id="A",
            layer_name="A",
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 10, 10),
        )
    ]

    items, _ = assembler.create_items(
        source, plan, spec, "TestFile", {"A": MagicMock(spec=Geometry)}
    )

    assert len(items) == 1
    assert isinstance(items[0], WorkPiece)


def _layer_item(layer_id: str) -> LayoutItem:
    return LayoutItem(
        layer_id=layer_id,
        layer_name=layer_id,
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
    spec = PassthroughSpec(layer_import_mode=LayerImportMode.NEW_WORKFLOWS)

    _, source_layers = assembler.create_items(
        source, plan, spec, "TestFile", geometries, layer_order=layer_order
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
            layer_id="A",
            layer_name="A",
            world_matrix=Matrix.identity(),
            normalization_matrix=Matrix.identity(),
            crop_window=(0, 0, 10, 10),
            color="#123456",
        ),
        _layer_item("B"),
    ]
    geometries = {"A": MagicMock(spec=Geometry), "B": MagicMock(spec=Geometry)}
    spec = PassthroughSpec(layer_import_mode=LayerImportMode.NEW_WORKFLOWS)

    _, source_layers = assembler.create_items(
        source,
        plan,
        spec,
        "TestFile",
        geometries,
        layer_order=["A", "B"],
    )

    colors = {info.layer_id: info.color for info in source_layers}
    assert colors["A"] == "#123456"
    assert colors["B"] != "#123456"


def test_a_layer_without_a_listed_order_still_gets_a_color(assembler, source):
    """An importer that reports no layer list falls back to the plan."""
    colors = _colors_by_layer(assembler, source, ["A", "B"], [])

    assert set(colors) == {"A", "B"}
    assert colors["A"] != colors["B"]


def _children_of_type(item, kind):
    return [child for child in item.children if isinstance(child, kind)]


def _item(
    layer_id: str,
    group_id: str | None = None,
    group_name: str | None = None,
    parent_groups: list[tuple[str, str]] | None = None,
) -> LayoutItem:
    return LayoutItem(
        layer_id=layer_id,
        layer_name=layer_id,
        world_matrix=Matrix.identity(),
        normalization_matrix=Matrix.identity(),
        crop_window=(0, 0, 10, 10),
        group_id=group_id,
        group_name=group_name,
        parent_groups=parent_groups or [],
    )


def _create(assembler, source, plan):
    spec = PassthroughSpec(layer_import_mode=LayerImportMode.NEW_WORKFLOWS)
    geometries = {"A": MagicMock(spec=Geometry)}
    return assembler.create_items(source, plan, spec, "TestFile", geometries)


def test_a_group_sits_inside_the_groups_above_it(assembler, source):
    """An item naming ancestors nests its group inside them."""
    plan = [
        _item("A", "outer", "Outer"),
        _item("A", "inner", "Inner", parent_groups=[("outer", "Outer")]),
    ]

    items, _ = _create(assembler, source, plan)

    (outer,) = items
    assert isinstance(outer, Group)
    assert outer.name == "Outer"
    (inner,) = [c for c in outer.children if isinstance(c, Group)]
    assert inner.name == "Inner"
    assert len(_children_of_type(inner, WorkPiece)) == 1


def test_a_group_the_item_does_not_name_is_created_for_its_parent(
    assembler, source
):
    """A part names its ancestors, so a group-only parent still exists."""
    plan = [
        _item("A", "inner", "Inner", parent_groups=[("outer", "Outer")]),
    ]

    items, _ = _create(assembler, source, plan)

    (outer,) = items
    assert isinstance(outer, Group)
    assert outer.name == "Outer"
    (inner,) = _children_of_type(outer, Group)
    assert inner.name == "Inner"


def test_a_group_remembers_the_identifier_the_import_gave_it(
    assembler, source
):
    """A reload finds the group again by the id it came in with."""
    plan = [_item("A", "outer", "Outer")]

    items, _ = _create(assembler, source, plan)

    (outer,) = items
    assert outer.import_group_id == "outer"


def test_a_part_outside_every_group_stays_at_the_top(assembler, source):
    plan = [_item("A"), _item("A", "outer", "Outer")]

    items, _ = _create(assembler, source, plan)

    assert len(items) == 2
    assert isinstance(items[0], WorkPiece)
    assert isinstance(items[1], Group)
