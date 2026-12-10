import pytest
from raygeo.geo import Geometry, Matrix
from raygeo.geo.types import Rect

from rayforge.core.import_spec import ImportSpec, LayerImportMode
from rayforge.core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
)
from rayforge.image.engine import NormalizationEngine
from rayforge.image.structures import (
    LayerGeometry,
    ParsingResult,
    Shape,
    ShapeGroup,
    VectorizationResult,
)


@pytest.fixture
def engine():
    return NormalizationEngine()


def create_vec_result(
    document_bounds: Rect,
    layers: list[tuple[str, Rect]],
    is_y_down: bool = True,
    unit_scale: float = 1.0,
) -> VectorizationResult:
    """
    Helper to construct a ParsingResult and wrap it in a
    VectorizationResult.
    """
    layer_geos = [
        LayerGeometry(layer_id=lid, name=lid, content_bounds=bounds)
        for lid, bounds in layers
    ]
    x, _y, w, h = document_bounds
    world_frame = (x * unit_scale, 0.0, w * unit_scale, h * unit_scale)
    parse_result = ParsingResult(
        document_bounds=document_bounds,
        native_unit_to_mm=unit_scale,
        is_y_down=is_y_down,
        layers=layer_geos,
        world_frame_of_reference=world_frame,
        background_world_transform=Matrix.identity(),
    )
    # The engine currently doesn't use the geometry, so we can mock it.
    geometries: dict[str | None, Geometry] = {
        layer.layer_id: Geometry() for layer in parse_result.layers
    }
    return VectorizationResult(
        geometries_by_layer=geometries, source_parse_result=parse_result
    )


def test_single_layer_y_down(engine):
    """
    Verifies standard behavior for SVG/Images (Y-Down).
    Content should be positioned relative to the bottom-left of the page
    in World Space.
    """
    # Page: 100x100
    # Content: 10x10 square at (10, 10) from top-left.
    # Bottom of content is at Y=20.
    # Distance from bottom of page = 100 - 20 = 80.
    vec_result = create_vec_result(
        document_bounds=(0, 0, 100, 100),
        layers=[("layer1", (10, 10, 10, 10))],
        is_y_down=True,
    )

    # By default, should merge into one item
    plan = engine.calculate_layout(
        vec_result, ImportSpec(PassthroughSpec(layer_source=LayerSource.FLAT))
    )

    assert len(plan) == 1
    item = plan[0]

    # 1. Check Crop Window (should match content)
    assert item.crop_window == (10, 10, 10, 10)

    # 2. Check Normalization (Native -> 0-1 Y-up)
    # Top-Left of content (10, 10) should map to (0, 1) in Y-up
    p_norm = item.normalization_matrix.transform_point((10, 10))
    assert p_norm[0] == pytest.approx(0.0)
    assert p_norm[1] == pytest.approx(1.0)

    # Bottom-Right of content (20, 20) should map to (1, 0) in Y-up
    p_norm_end = item.normalization_matrix.transform_point((20, 20))
    assert p_norm_end[0] == pytest.approx(1.0)
    assert p_norm_end[1] == pytest.approx(0.0)

    # 3. Check World Position (0-1 -> mm)
    # WorkPiece origin (0,0) in Rayforge is Bottom-Left.
    # Based on Y-Down logic, Y=80.
    # X is unchanged = 10.
    tx, ty = item.world_matrix.get_translation()
    assert tx == pytest.approx(10.0)
    assert ty == pytest.approx(80.0)

    # Check Size
    w, h = item.world_matrix.get_abs_scale()
    assert w == pytest.approx(10.0)
    assert h == pytest.approx(10.0)


def test_single_layer_y_up(engine):
    """
    Verifies standard behavior for DXF (Y-Up).
    Coordinates should map directly.
    """
    # Content: 10x10 square at (10, 10) from bottom-left.
    vec_result = create_vec_result(
        document_bounds=(0, 0, 100, 100),
        layers=[("layer1", (10, 10, 10, 10))],
        is_y_down=False,  # DXF style
    )
    spec = ImportSpec(PassthroughSpec(layer_source=LayerSource.FLAT))
    plan = engine.calculate_layout(vec_result, spec)
    item = plan[0]

    # Y position should be 10 directly
    tx, ty = item.world_matrix.get_translation()
    assert tx == pytest.approx(10.0)
    assert ty == pytest.approx(10.0)


def test_merge_layers_union(engine):
    """
    Verifies that multiple layers are merged into a single item
    representing their union bounding box when specified.
    """
    # Layer A: (0, 0, 10, 10)
    # Layer B: (20, 20, 10, 10)
    # Union: (0, 0, 30, 30)
    vec_result = create_vec_result(
        document_bounds=(0, 0, 100, 100),
        layers=[
            ("A", (0, 0, 10, 10)),
            ("B", (20, 20, 10, 10)),
        ],
    )

    spec = ImportSpec(PassthroughSpec(layer_source=LayerSource.FLAT))
    plan = engine.calculate_layout(vec_result, spec)

    assert len(plan) == 1
    item = plan[0]

    # Check Union Crop Window
    assert item.crop_window == (0, 0, 30, 30)

    # Check World Size (30x30)
    w, h = item.world_matrix.get_abs_scale()
    assert w == pytest.approx(30.0)
    assert h == pytest.approx(30.0)


def test_split_layers_alignment(engine):
    """
    Verifies that splitting layers maintains their relative visual
    positions in the World.
    """
    # Page Height: 100
    # Layer Top: (10, 10, 10, 10). Bottom Y = 20. World Y = 80.
    # Layer Bottom: (10, 80, 10, 10). Bottom Y = 90. World Y = 10.
    # Visual distance: 70 units vertically.
    vec_result = create_vec_result(
        document_bounds=(0, 0, 100, 100),
        layers=[
            ("Top", (10, 10, 10, 10)),
            ("Bottom", (10, 80, 10, 10)),
        ],
    )

    spec = ImportSpec(
        PassthroughSpec(),
        active_layer_ids=["Top", "Bottom"],
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
    )
    plan = engine.calculate_layout(vec_result, spec)

    assert len(plan) == 2

    # Identify items
    item_top = next(i for i in plan if i.layer_ids == ["Top"])
    item_bottom = next(i for i in plan if i.layer_ids == ["Bottom"])

    _, y_top = item_top.world_matrix.get_translation()
    _, y_bottom = item_bottom.world_matrix.get_translation()

    assert y_top == pytest.approx(80.0)
    assert y_bottom == pytest.approx(10.0)
    assert y_top - y_bottom == pytest.approx(70.0)


def test_unit_conversion(engine):
    """
    Verifies that native units are correctly converted to mm.
    """
    # 1 Native Unit = 2.0 mm
    vec_result = create_vec_result(
        document_bounds=(0, 0, 100, 100),
        layers=[("L1", (0, 0, 10, 10))],
        unit_scale=2.0,
    )
    spec = ImportSpec(PassthroughSpec(layer_source=LayerSource.FLAT))
    plan = engine.calculate_layout(vec_result, spec)
    item = plan[0]

    # Size should be 10 * 2.0 = 20mm
    w, h = item.world_matrix.get_abs_scale()
    assert w == pytest.approx(20.0)
    assert h == pytest.approx(20.0)


def test_empty_content_fallback(engine):
    """
    Verifies that if content bounds are missing/zero, it falls back
    to the page bounds.
    """
    vec_result = create_vec_result(
        document_bounds=(0, 0, 100, 100),
        layers=[],  # No layers
    )

    plan = engine.calculate_layout(vec_result, None)

    assert len(plan) == 1
    item = plan[0]
    # Should match page bounds
    assert item.crop_window == (0, 0, 100, 100)


def test_degenerate_layer_bounds_expand_around_content(engine):
    """A line-only layer gets a renderable crop instead of a zero bbox."""
    vec_result = create_vec_result(
        document_bounds=(0, 0, 100, 100),
        layers=[("line", (50, 10, 0, 20))],
        is_y_down=False,
    )
    spec = ImportSpec(
        PassthroughSpec(),
        active_layer_ids=["line"],
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
    )

    (item,) = engine.calculate_layout(vec_result, spec)

    assert item.crop_window == pytest.approx((49.5, 10, 1, 20))
    width_mm, height_mm = item.world_matrix.get_abs_scale()
    assert width_mm == pytest.approx(1.0)
    assert height_mm == pytest.approx(20.0)
    # The line sits in the middle of the expanded crop.
    x_norm, _y_norm = item.normalization_matrix.transform_point(50, 10)
    assert x_norm == pytest.approx(0.5)


def _line_geometry(x1, y1, x2, y2) -> Geometry:
    geometry = Geometry()
    geometry.move_to(x1, y1)
    geometry.line_to(x2, y2)
    return geometry


def test_group_layout_keeps_the_tree_and_one_item_per_node(engine):
    """A group is one item, sized to its content, holding its children.

    The layers reference the nodes; they do not copy them. A group
    covered by two layers is still one group.
    """
    vec_result = create_vec_result(
        document_bounds=(0, 0, 100, 100),
        layers=[
            ("A", (0, 0, 20, 20)),
            ("B", (50, 50, 20, 20)),
        ],
        is_y_down=False,
    )
    loose = _line_geometry(0, 0, 5, 5)
    piece_a = _line_geometry(10, 10, 20, 20)
    piece_b = _line_geometry(60, 60, 70, 70)
    vec_result.nodes = [
        ShapeGroup(
            "block-0",
            "Block",
            children=[
                Shape("s-a", piece_a),
                Shape("s-b", piece_b),
            ],
        )
    ]
    vec_result.layer_node_ids = {
        "A": ["s-a", "block-0"],
        "B": ["s-b", "block-0"],
    }
    vec_result.standalone_by_layer = {"A": loose}

    plan = engine.calculate_layout(
        vec_result,
        ImportSpec(
            PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
        ),
    )

    # The loose geometry first, then the one group.
    assert [item.node_id for item in plan] == [None, "block-0"]
    assert plan[0].crop_window == pytest.approx((0, 0, 5, 5))

    group = plan[1]
    assert group.node_name == "Block"
    assert group.crop_window == pytest.approx((10, 10, 60, 60))
    # One child per shape, not one per layer.
    assert [child.node_id for child in group.children] == ["s-a", "s-b"]
    assert group.children[0].layer_ids == ["A"]
    assert group.children[1].layer_ids == ["B"]


def test_a_node_referenced_by_two_layers_is_not_duplicated(engine):
    """Layers point at a node; they never copy it.

    This is the guard for the model's central rule: splitting a node per
    layer makes "one group, two layers" impossible and duplicates the
    document object.
    """
    vec_result = create_vec_result(
        document_bounds=(0, 0, 100, 100),
        layers=[("A", (0, 0, 20, 20)), ("B", (50, 50, 20, 20))],
        is_y_down=False,
    )
    vec_result.nodes = [Shape("s-a", _line_geometry(10, 10, 20, 20))]
    vec_result.layer_node_ids = {"A": ["s-a"], "B": ["s-a"]}

    plan = engine.calculate_layout(
        vec_result,
        ImportSpec(
            PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
        ),
    )

    assert len(plan) == 1
    assert plan[0].node_id == "s-a"


def test_flat_import_keeps_the_group_tree(engine):
    vec_result = create_vec_result(
        document_bounds=(0, 0, 100, 100),
        layers=[
            ("A", (0, 0, 20, 20)),
            ("B", (50, 50, 20, 20)),
        ],
        is_y_down=False,
    )
    vec_result.nodes = [
        ShapeGroup(
            "block-0",
            "Block",
            children=[
                Shape("s-a", _line_geometry(10, 10, 20, 20)),
                Shape("s-b", _line_geometry(60, 60, 70, 70)),
            ],
        )
    ]
    vec_result.layer_node_ids = {"A": ["s-a"], "B": ["s-b"]}
    vec_result.standalone_by_layer = {"A": _line_geometry(0, 0, 5, 5)}

    plan = engine.calculate_layout(
        vec_result,
        ImportSpec(PassthroughSpec(layer_source=LayerSource.FLAT)),
    )

    # A flat import decides the steps, not the document: the group keeps
    # its children exactly as it has them under any other source.
    assert len(plan) == 2
    loose = next(item for item in plan if item.node_id is None)
    assert loose.crop_window == pytest.approx((0, 0, 5, 5))

    group = next(item for item in plan if item.node_id == "block-0")
    assert [child.node_id for child in group.children] == ["s-a", "s-b"]
    assert group.crop_window == pytest.approx((10, 10, 60, 60))


def test_group_layout_respects_layer_selection(engine):
    vec_result = create_vec_result(
        document_bounds=(0, 0, 100, 100),
        layers=[
            ("A", (0, 0, 20, 20)),
            ("B", (50, 50, 20, 20)),
        ],
        is_y_down=False,
    )
    vec_result.nodes = [
        ShapeGroup(
            "block-0",
            "Block",
            children=[
                Shape("s-a", _line_geometry(10, 10, 20, 20)),
                Shape("s-b", _line_geometry(60, 60, 70, 70)),
            ],
        )
    ]
    vec_result.layer_node_ids = {
        "A": ["s-a", "block-0"],
        "B": ["s-b", "block-0"],
    }
    vec_result.standalone_by_layer = {
        "A": _line_geometry(0, 0, 5, 5),
        "B": _line_geometry(50, 50, 55, 55),
    }

    plan = engine.calculate_layout(
        vec_result,
        ImportSpec(
            PassthroughSpec(),
            active_layer_ids=["B"],
            layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
        ),
    )

    assert [item.node_id for item in plan] == [None, "block-0"]
    # Only the shape on the selected layer survives inside the group.
    assert [child.node_id for child in plan[1].children] == ["s-b"]
    assert plan[1].children[0].layer_ids == ["B"]
