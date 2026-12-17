from pathlib import Path

import pytest
from raygeo.formats.svg.color import ColorAttr

from rayforge.core.group import Group
from rayforge.core.import_spec import ImportSpec, LayerImportMode
from rayforge.core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
)
from rayforge.core.workpiece import WorkPiece
from rayforge.image.svg.importer import SvgImporter
from rayforge.image.svg.svg_vector import SvgVectorImporter
from rayforge.image.svg.svgutil import NO_LAYER_KEY

SVG_BASIC = b"""
<svg width="100mm" height="100mm" viewBox="0 0 100 100"
     xmlns="http://www.w3.org/2000/svg">
    <rect x="10" y="10" width="20" height="20" />
</svg>
"""

SVG_GROUPS = b"""
<svg width="100mm" height="100mm" viewBox="0 0 100 100"
     xmlns="http://www.w3.org/2000/svg">
    <g id="g1"><rect x="0" y="0" width="10" height="10"/></g>
    <g id="g2"><rect x="90" y="90" width="10" height="10"/></g>
</svg>
"""

SVG_COLORS = b"""
<svg width="100mm" height="100mm" viewBox="0 0 100 100"
     xmlns="http://www.w3.org/2000/svg">
    <rect x="0" y="0" width="10" height="10" fill="#ff0000"/>
    <rect x="20" y="20" width="10" height="10" fill="#ff0000"/>
    <rect x="50" y="50" width="10" height="10" fill="#00ff00"/>
</svg>
"""

SVG_NO_COLOR = b"""
<svg width="100mm" height="100mm" viewBox="0 0 100 100"
     xmlns="http://www.w3.org/2000/svg">
    <rect x="0" y="0" width="10" height="10" fill="#ff0000"/>
    <rect x="50" y="50" width="10" height="10"/>
</svg>
"""

SVG_TRANSFORM = b"""
<svg width="100mm" height="100mm" viewBox="0 0 100 100"
     xmlns="http://www.w3.org/2000/svg">
    <g transform="translate(10, 10)">
        <rect x="10" y="10" width="20" height="20" />
    </g>
</svg>
"""

SVG_ORPHANS = b"""
<svg width="100mm" height="100mm" viewBox="0 0 100 100"
     xmlns="http://www.w3.org/2000/svg">
    <g id="g1"><rect x="0" y="0" width="10" height="10"/></g>
    <rect x="20" y="20" width="30" height="5" stroke="#0000ff"/>
    <g transform="translate(10, 0)">
        <rect x="50" y="20" width="30" height="5" stroke="#0000ff"/>
    </g>
</svg>
"""


@pytest.fixture
def vector_importer():
    return SvgVectorImporter(SVG_BASIC, Path("vector.svg"))


def test_parse_valid_vector_data(vector_importer):
    result = vector_importer.parse()
    assert result is not None

    # Content 20x20, padding 0.2. New viewbox is padded.
    px, py, pw, ph = result.document_bounds
    assert px == pytest.approx(9.8, abs=1e-3)
    assert py == pytest.approx(9.8, abs=1e-3)
    assert pw == pytest.approx(20.4, abs=1e-3)
    assert ph == pytest.approx(20.4, abs=1e-3)
    assert result.native_unit_to_mm == pytest.approx(1.0)
    assert result.is_y_down is True
    # The parse method now extracts actual layers, it doesn't create a default
    # for layerless SVGs.
    assert len(result.layers) == 0


def test_get_doc_items_alignment(vector_importer):
    """Verifies World Space alignment."""
    # Use a spec that forces merge, which is the default for layerless SVGs
    spec = ImportSpec(PassthroughSpec(layer_source=LayerSource.FLAT))
    import_result = vector_importer.get_doc_items(spec)
    assert import_result is not None
    payload = import_result.payload

    assert payload is not None
    item = payload.items[0]
    assert isinstance(item, WorkPiece)

    # Natural size should match padded content bounds
    assert item.natural_width_mm == pytest.approx(20.4)
    assert item.natural_height_mm == pytest.approx(20.4)

    # The workpiece is positioned at the top-left of the padded
    # bounds (9.8, 9.8), Y-inverted relative to the 100mm page.
    #   100 - (9.8 + 20.4) = 69.8
    wx, wy = item.matrix.transform_point((0, 0))
    assert wx == pytest.approx(9.8, abs=1e-3)
    assert wy == pytest.approx(69.8, abs=1e-3)


def test_layer_separation_and_positioning():
    """Test importing layers creates separate items positioned correctly."""
    importer = SvgVectorImporter(SVG_GROUPS, Path("groups.svg"))
    manifest = importer.scan()
    layer_ids = [layer.id for layer in manifest.layers]
    spec = ImportSpec(
        PassthroughSpec(),
        active_layer_ids=layer_ids,
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
    )
    import_result = importer.get_doc_items(spec)
    assert import_result is not None
    payload = import_result.payload

    assert payload is not None
    assert len(payload.items) == 2

    # Find workpieces by name to make test robust to order
    wp1 = next(item for item in payload.items if item.name == "g1")
    wp2 = next(item for item in payload.items if item.name == "g2")
    assert isinstance(wp1, WorkPiece)
    assert isinstance(wp2, WorkPiece)
    assert [info.name for info in payload.source_layers] == ["g1", "g2"]

    # Position (0,0), Y-inverted: 100 - (0+10) = 90
    wx1, wy1 = wp1.get_world_transform().transform_point((0, 0))
    assert wx1 == pytest.approx(0.0, abs=1e-4)
    assert wy1 == pytest.approx(90.0, abs=1e-4)

    # Position (90,90), Y-inverted: 100 - (90+10) = 0
    wx2, wy2 = wp2.get_world_transform().transform_point((0, 0))
    assert wx2 == pytest.approx(90.0, abs=1e-4)
    assert wy2 == pytest.approx(0.0, abs=1e-4)


def test_scan_detects_color_layers():
    """Scan finds distinct colors and groups them as layers."""
    importer = SvgVectorImporter(SVG_COLORS, Path("colors.svg"))
    manifest = importer.scan()
    assert manifest is not None
    assert manifest.color_layers is not None
    by_id = {layer.id: layer for layer in manifest.color_layers}
    assert set(by_id) == {"#ff0000", "#00ff00"}
    assert by_id["#ff0000"].feature_count == 2
    assert by_id["#00ff00"].feature_count == 1
    # LayerInfo.color is an RGB 0-1 tuple
    assert by_id["#ff0000"].color == pytest.approx((1.0, 0.0, 0.0))
    assert by_id["#00ff00"].color == pytest.approx((0.0, 1.0, 0.0))


def test_scan_no_color_bucket():
    """Shapes without a color attribute go into the no-color bucket."""
    importer = SvgVectorImporter(SVG_NO_COLOR, Path("nocolor.svg"))
    manifest = importer.scan()
    assert manifest is not None
    by_id = {layer.id: layer for layer in manifest.color_layers}
    assert "#ff0000" in by_id
    assert "_no_color" in by_id
    assert by_id["_no_color"].color is None


def test_parse_by_color_sets_layer_color():
    """Parse with COLORS source returns layer geometries with colors."""
    importer = SvgVectorImporter(SVG_COLORS, Path("colors.svg"))
    import_result = importer.get_doc_items(
        ImportSpec(PassthroughSpec(layer_source=LayerSource.COLORS))
    )
    assert import_result is not None
    assert import_result.parse_result is not None
    by_id = {
        layer.layer_id: layer for layer in import_result.parse_result.layers
    }
    assert set(by_id) == {"#ff0000", "#00ff00"}
    assert by_id["#ff0000"].color == "#ff0000"
    assert by_id["#00ff00"].color == "#00ff00"


def test_import_by_color_creates_colored_layers():
    """Importing by color creates one layer per color, tinted accordingly."""
    importer = SvgVectorImporter(SVG_COLORS, Path("colors.svg"))
    spec = ImportSpec(
        PassthroughSpec(layer_source=LayerSource.COLORS),
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
    )
    import_result = importer.get_doc_items(spec)
    assert import_result is not None
    payload = import_result.payload
    assert payload is not None
    assert len(payload.items) == 2

    by_name = {
        item.name: item
        for item in payload.items
        if isinstance(item, WorkPiece)
    }
    red_wp = by_name["Color #ff0000"]
    green_wp = by_name["Color #00ff00"]
    assert red_wp.source_segment is not None
    assert red_wp.source_segment.layer_id == "#ff0000"
    assert green_wp.source_segment is not None
    assert green_wp.source_segment.layer_id == "#00ff00"
    colors_by_id = {
        info.layer_id: info.color for info in payload.source_layers
    }
    assert colors_by_id == {"#ff0000": "#ff0000", "#00ff00": "#00ff00"}


def test_import_by_color_filters_deselected():
    """Only colors present in active_layer_ids are imported."""
    importer = SvgVectorImporter(SVG_COLORS, Path("colors.svg"))
    spec = ImportSpec(
        PassthroughSpec(layer_source=LayerSource.COLORS),
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
        active_layer_ids=["#ff0000"],
    )
    import_result = importer.get_doc_items(spec)
    assert import_result is not None
    payload = import_result.payload
    assert payload is not None
    assert len(payload.items) == 1
    item = payload.items[0]
    assert isinstance(item, WorkPiece)
    assert item.name == "Color #ff0000"
    assert item.source_segment is not None
    assert item.source_segment.layer_id == "#ff0000"


def test_import_by_color_stroke_attribute():
    """Shapes are grouped by the chosen color attribute."""
    svg = b"""
    <svg width="100mm" height="100mm" viewBox="0 0 100 100"
         xmlns="http://www.w3.org/2000/svg">
        <rect x="0" y="0" width="10" height="10" stroke="#0000ff"/>
        <rect x="50" y="50" width="10" height="10" stroke="#00ff00"/>
    </svg>
    """
    importer = SvgVectorImporter(svg, Path("stroke.svg"))
    spec = ImportSpec(
        PassthroughSpec(
            layer_source=LayerSource.COLORS, color_attr=ColorAttr.STROKE
        ),
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
    )
    import_result = importer.get_doc_items(spec)
    assert import_result is not None
    payload = import_result.payload
    assert payload is not None
    by_name = {
        item.name: item
        for item in payload.items
        if isinstance(item, WorkPiece)
    }
    assert set(by_name) == {"Color #0000ff", "Color #00ff00"}
    blue_wp = by_name["Color #0000ff"]
    assert blue_wp.source_segment is not None
    assert blue_wp.source_segment.layer_id == "#0000ff"


def test_facade_imports_by_color():
    """The SvgImporter facade preserves the color layer source."""
    importer = SvgImporter(SVG_COLORS, Path("colors.svg"))
    spec = ImportSpec(
        PassthroughSpec(layer_source=LayerSource.COLORS),
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
    )
    import_result = importer.get_doc_items(spec)
    assert import_result is not None
    payload = import_result.payload
    assert payload is not None
    by_name = {
        item.name: item
        for item in payload.items
        if isinstance(item, WorkPiece)
    }
    assert set(by_name) == {"Color #ff0000", "Color #00ff00"}
    red_wp = by_name["Color #ff0000"]
    green_wp = by_name["Color #00ff00"]
    assert red_wp.source_segment is not None
    assert red_wp.source_segment.layer_id == "#ff0000"
    assert green_wp.source_segment is not None
    assert green_wp.source_segment.layer_id == "#00ff00"


def test_facade_default_spec_merges():
    """A default PassthroughSpec still merges everything into one item."""
    importer = SvgImporter(SVG_COLORS, Path("colors.svg"))
    import_result = importer.get_doc_items(ImportSpec(PassthroughSpec()))
    assert import_result is not None
    payload = import_result.payload
    assert payload is not None
    assert len(payload.items) == 1


def test_any_mode_splits_fill_and_stroke():
    """Shapes with differing fill and stroke yield two color layers."""
    svg = b"""
    <svg width="100mm" height="100mm" viewBox="0 0 100 100"
         xmlns="http://www.w3.org/2000/svg">
        <rect x="0" y="0" width="10" height="10"
              fill="#ff0000" stroke="#0000ff"/>
    </svg>
    """
    importer = SvgVectorImporter(svg, Path("dual.svg"))
    manifest = importer.scan()
    by_id = {layer.id: layer for layer in manifest.color_layers}
    assert set(by_id) == {"#ff0000", "#0000ff"}

    spec = ImportSpec(
        PassthroughSpec(layer_source=LayerSource.COLORS),
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
    )
    import_result = importer.get_doc_items(spec)
    assert import_result is not None
    payload = import_result.payload
    assert payload is not None
    by_name = {
        item.name: item
        for item in payload.items
        if isinstance(item, WorkPiece)
    }
    assert set(by_name) == {"Color #ff0000", "Color #0000ff"}
    red_wp = by_name["Color #ff0000"]
    blue_wp = by_name["Color #0000ff"]
    assert red_wp.source_segment is not None
    assert red_wp.source_segment.layer_id == "#ff0000"
    assert blue_wp.source_segment is not None
    assert blue_wp.source_segment.layer_id == "#0000ff"


def test_any_mode_uses_stroke_color_by_default():
    """Stroke colors are captured without selecting a color attribute."""
    svg = b"""
    <svg width="100mm" height="100mm" viewBox="0 0 100 100"
         xmlns="http://www.w3.org/2000/svg">
        <rect x="0" y="0" width="10" height="10" stroke="#0000ff"/>
        <rect x="50" y="50" width="10" height="10" stroke="#00ff00"/>
    </svg>
    """
    importer = SvgVectorImporter(svg, Path("stroke.svg"))
    manifest = importer.scan()
    by_id = {layer.id: layer for layer in manifest.color_layers}
    assert set(by_id) == {"#0000ff", "#00ff00"}

    spec = ImportSpec(
        PassthroughSpec(layer_source=LayerSource.COLORS),
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
    )
    import_result = importer.get_doc_items(spec)
    assert import_result is not None
    payload = import_result.payload
    assert payload is not None
    by_name = {
        item.name: item
        for item in payload.items
        if isinstance(item, WorkPiece)
    }
    assert set(by_name) == {"Color #0000ff", "Color #00ff00"}


def test_scan_lists_orphan_geometry_as_layer():
    """Root-level geometry outside named layers is selectable."""
    importer = SvgVectorImporter(SVG_ORPHANS, Path("orphans.svg"))
    manifest = importer.scan()
    by_id = {layer.id: layer for layer in manifest.layers}
    assert set(by_id) == {"g1", NO_LAYER_KEY}
    assert by_id[NO_LAYER_KEY].feature_count == 2
    assert by_id[NO_LAYER_KEY].name == "Ungrouped"


def test_vectorize_extracts_orphan_geometry():
    """The pseudo-layer carries the transformed orphan geometry."""
    importer = SvgVectorImporter(SVG_ORPHANS, Path("orphans.svg"))
    parse_res = importer.parse()
    assert parse_res is not None
    spec = PassthroughSpec()
    result = importer.vectorize(parse_res, spec)
    assert set(result.geometries_by_layer) == {"g1", NO_LAYER_KEY}
    assert result.geometries_by_layer["g1"].rect() == pytest.approx(
        (0, 0, 10, 10)
    )
    assert result.geometries_by_layer[NO_LAYER_KEY].rect() == pytest.approx(
        (20, 20, 90, 25)
    )


def test_orphan_geometry_imported_as_own_layer():
    """Orphan geometry becomes a workpiece instead of being dropped."""
    importer = SvgVectorImporter(SVG_ORPHANS, Path("orphans.svg"))
    spec = ImportSpec(
        PassthroughSpec(),
        active_layer_ids=["g1", NO_LAYER_KEY],
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
    )
    import_result = importer.get_doc_items(spec)
    assert import_result is not None
    payload = import_result.payload
    assert payload is not None
    by_name = {
        item.name: item
        for item in payload.items
        if isinstance(item, WorkPiece)
    }
    assert set(by_name) == {"g1", "Ungrouped"}
    wp = by_name["Ungrouped"]
    assert isinstance(wp, WorkPiece)
    assert wp.source_segment is not None
    assert wp.source_segment.layer_id == NO_LAYER_KEY
    geometry = wp.source_segment.pristine_geometry
    assert geometry is not None
    assert geometry.rect() == pytest.approx((20, 20, 90, 25))


def test_orphan_geometry_deselected_stays_out():
    """Deselecting the pseudo-layer imports only the named layers."""
    importer = SvgVectorImporter(SVG_ORPHANS, Path("orphans.svg"))
    spec = ImportSpec(
        PassthroughSpec(),
        active_layer_ids=["g1"],
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
    )
    import_result = importer.get_doc_items(spec)
    assert import_result is not None
    payload = import_result.payload
    assert payload is not None
    assert [item.name for item in payload.items] == ["g1"]


SVG_NESTED = b"""
<svg width="100mm" height="100mm" viewBox="0 0 100 100"
     xmlns="http://www.w3.org/2000/svg"
     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">
  <g inkscape:groupmode="layer" id="L1" inkscape:label="Cut">
    <g id="outer" inkscape:label="Outer">
      <rect x="0" y="0" width="10" height="10"/>
      <g id="inner" inkscape:label="Inner">
        <rect x="20" y="0" width="5" height="5"/>
      </g>
    </g>
  </g>
</svg>
"""


class TestSvgNestedGroups:
    """A <g> that is not a layer becomes a group in the document."""

    @staticmethod
    def _import():
        importer = SvgVectorImporter(SVG_NESTED, Path("nested.svg"))
        spec = ImportSpec(PassthroughSpec(), active_layer_ids=["L1"])
        result = importer.get_doc_items(spec)
        assert result is not None and result.payload is not None
        return result.payload

    def test_a_group_inside_a_layer_becomes_a_group(self):
        payload = self._import()
        (layer,) = payload.items
        (group,) = layer.children
        assert isinstance(group, Group)
        assert group.name == "Outer"

    def test_a_nested_group_stays_inside_its_parent(self):
        payload = self._import()
        (layer,) = payload.items
        (outer,) = [c for c in layer.children if isinstance(c, Group)]
        (inner,) = [c for c in outer.children if isinstance(c, Group)]
        assert inner.name == "Inner"
        (part,) = inner.children
        assert isinstance(part, WorkPiece)
        segment = part.source_segment
        assert segment is not None
        assert segment.layer_id == "L1"

    def test_a_layer_holding_groups_is_a_document_group(self):
        """The layer holds groups, so it is a group of the file too."""
        payload = self._import()
        (layer,) = payload.items
        assert layer.name == "Cut"

    def test_the_layer_covers_the_whole_group_once(self):
        """One layer covers the whole tree, so it names the outer group."""
        payload = self._import()
        (group,) = payload.items
        (info,) = payload.source_layers
        (target,) = info.targets
        assert target.uid == group.uid
        assert target.source_layer_ids == (info.layer_id,)


SVG_TWO_GROUPS_AND_EMPTY = b"""
<svg width="100mm" height="100mm" viewBox="0 0 100 100"
     xmlns="http://www.w3.org/2000/svg"
     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">
  <g inkscape:groupmode="layer" id="layer1" inkscape:label="Image">
    <g id="g68">
      <path id="path-a" d="M0 0 L10 0 L10 10 Z" style="fill:#ff0000"/>
      <path id="path-b" d="M20 0 L30 0 L30 10 Z" style="fill:#00ff00"/>
    </g>
    <g id="g55" transform="translate(-10,-10)"/>
  </g>
</svg>
"""


class TestSvgGroupShapes:
    """Each path is its own part, and empty groups are kept."""

    def _import(self, source=LayerSource.LAYERS):
        importer = SvgVectorImporter(
            SVG_TWO_GROUPS_AND_EMPTY, Path("groups.svg")
        )
        result = importer.get_doc_items(
            ImportSpec(
                PassthroughSpec(layer_source=source),
                active_layer_ids=["layer1"],
            )
        )
        assert result is not None and result.payload is not None
        return result.payload

    def test_each_path_becomes_its_own_part(self):
        """A path is the smallest thing the file draws."""
        payload = self._import()
        (layer,) = payload.items
        groups = [c for c in layer.children if isinstance(c, Group)]
        assert [group.name for group in groups] == ["g68", "g55"]
        parts = [c for c in groups[0].children if isinstance(c, WorkPiece)]
        assert len(parts) == 2

    def test_a_group_that_draws_nothing_is_kept(self):
        """The file states the group, so the document keeps it."""
        payload = self._import()
        (layer,) = payload.items
        empty = [c for c in layer.children if c.name == "g55"]
        assert len(empty) == 1
        assert empty[0].children == []

    def test_a_part_is_named_after_its_path(self):
        """The path is what the part is; the layer is not its name."""
        payload = self._import()
        (layer,) = payload.items
        group = next(c for c in layer.children if c.name == "g68")
        names = [c.name for c in group.children if isinstance(c, WorkPiece)]
        assert names == ["path-a", "path-b"]

    def test_a_flat_import_keeps_the_group_tree(self):
        """A flat import decides the steps, not the document."""
        payload = self._import(LayerSource.FLAT)
        (layer,) = payload.items
        groups = [c for c in layer.children if isinstance(c, Group)]
        assert [group.name for group in groups] == ["g68", "g55"]
        parts = [c for c in groups[0].children if isinstance(c, WorkPiece)]
        assert len(parts) == 2


class TestLayerSourceLeavesGroupsAlone:
    """The layer source decides the steps, never the document objects."""

    def _tree(self, source):
        importer = SvgVectorImporter(SVG_NESTED, Path("nested.svg"))
        # A color source keys its layers by color, so naming the layer
        # would filter everything out; the sources are compared with all
        # layers of the file selected.
        result = importer.get_doc_items(
            ImportSpec(PassthroughSpec(layer_source=source))
        )
        assert result is not None and result.payload is not None
        payload = result.payload

        def shape_of(item):
            # Names are the source's business (a color source names a
            # part after its color), so only the structure is compared.
            return (
                type(item).__name__,
                [shape_of(child) for child in item.children],
            )

        return [shape_of(item) for item in payload.items], payload

    def test_every_source_produces_the_same_tree(self):
        """The file's structure survives whatever the source decides."""
        trees = [
            self._tree(source)[0]
            for source in (
                LayerSource.LAYERS,
                LayerSource.COLORS,
                LayerSource.FLAT,
            )
        ]
        assert trees[0] == trees[1] == trees[2]

    def test_a_flat_source_still_reports_its_layers(self):
        """Flat decides the steps, so the parts still say where they are."""
        _, payload = self._tree(LayerSource.FLAT)
        assert payload.source_layers


SVG_TWO_CORNERS = b"""
<svg width="100mm" height="100mm" viewBox="0 0 100 100"
     xmlns="http://www.w3.org/2000/svg"
     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">
  <g inkscape:groupmode="layer" id="L1" inkscape:label="Left">
    <rect x="10" y="10" width="10" height="10"/>
  </g>
  <g inkscape:groupmode="layer" id="L2" inkscape:label="Right">
    <rect x="80" y="80" width="20" height="20"/>
  </g>
</svg>
"""


class TestHiddenLayerNarrowsTheFrame:
    """Hiding a layer narrows the frame preview and layout share."""

    @staticmethod
    def _frame(active_layer_ids):
        importer = SvgVectorImporter(SVG_TWO_CORNERS, Path("corners.svg"))
        result = importer.get_doc_items(
            ImportSpec(PassthroughSpec(), active_layer_ids=active_layer_ids)
        )
        assert result is not None and result.parse_result is not None
        return result.parse_result

    def test_a_hidden_layer_no_longer_sets_the_frame(self):
        frame = self._frame(["L1"])

        assert frame.document_bounds == pytest.approx((10, 10, 10, 10))
        assert frame.world_frame_of_reference == pytest.approx(
            (10, 10, 10, 10)
        )

    def test_the_frame_covers_the_content_of_the_selected_layers(self):
        frame = self._frame(["L1", "L2"])

        assert frame.document_bounds == pytest.approx((10, 10, 90, 90))
