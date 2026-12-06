from __future__ import annotations

import logging
from gettext import gettext as _
from typing import ClassVar

from raygeo.formats.svg import (
    GroupKey,
    SvgGroup,
    svg_string_to_geometries,
    svg_string_to_geometries_by_color,
    svg_string_to_geometry_by_color,
    svg_string_to_geometry_by_layer,
    svg_string_to_group_tree,
)
from raygeo.formats.svg.color import ColorAttr
from raygeo.geo import Geometry

from ...core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
    VectorizationSpec,
)
from ..base_importer import ImporterFeature
from ..engine import NormalizationEngine
from ..structures import (
    LayerGeometry,
    ParsingResult,
    Shape,
    ShapeGroup,
    VectorizationResult,
)
from .svg_base import SvgImporterBase
from .svgutil import (
    NO_COLOR_KEY,
    NO_LAYER_KEY,
    extract_layer_manifest,
    filter_svg_layers,
)

logger = logging.getLogger(__name__)


class SvgVectorImporter(SvgImporterBase):
    """
    Imports SVG files by parsing vector paths directly.
    """

    label = "SVG (Vector Strategy)"
    mime_types = ()
    extensions = ()
    features: ClassVar[set[ImporterFeature]] = {
        ImporterFeature.DIRECT_VECTOR,
        ImporterFeature.LAYER_SELECTION,
        ImporterFeature.GEOMETRY_REPAIR,
    }

    layer_sources = (
        LayerSource.LAYERS,
        LayerSource.COLORS,
        LayerSource.FLAT,
    )

    def parse(self) -> ParsingResult | None:
        # 1. Use base class to get dimensions, units, and the parsed SVG object
        basics = self._calculate_parsing_basics()
        if not basics:
            return None

        # Unpack. Both trimmed and untrimmed bounds are now available.
        (
            document_bounds,
            unit_to_mm,
            untrimmed_document_bounds,
            world_frame,
        ) = basics

        # 2. Extract layer geometry from trimmed data.
        assert self.trimmed_data is not None
        svg_str = self.trimmed_data.decode("utf-8")
        spec = self._vectorization_spec
        if (
            isinstance(spec, PassthroughSpec)
            and spec.layer_source == LayerSource.COLORS
        ):
            use_color_layers = True
            color_attr = spec.color_attr
        else:
            use_color_layers = False
            color_attr = ColorAttr.ANY

        # 3. Build layer geometries with names from manifest.
        if use_color_layers:
            layer_geometries = self._layer_geometries_by_color(
                svg_str, color_attr
            )
        else:
            layer_geometries = self._layer_geometries_by_svg(svg_str)

        # Create temporary result to calculate background transform
        temp_result = ParsingResult(
            document_bounds=document_bounds,
            native_unit_to_mm=unit_to_mm,
            is_y_down=True,
            layers=[],
            untrimmed_document_bounds=untrimmed_document_bounds,
            world_frame_of_reference=world_frame,
            background_world_transform=None,  # type: ignore
        )

        bg_item = NormalizationEngine.calculate_layout_item(
            document_bounds, temp_result
        )

        return ParsingResult(
            document_bounds=document_bounds,
            native_unit_to_mm=unit_to_mm,
            is_y_down=True,
            layers=layer_geometries,
            untrimmed_document_bounds=untrimmed_document_bounds,
            geometry_is_relative_to_bounds=False,
            is_cropped_to_content=True,
            world_frame_of_reference=world_frame,
            background_world_transform=bg_item.world_matrix,
        )

    def vectorize(
        self,
        parse_result: ParsingResult,
        spec: VectorizationSpec,
    ) -> VectorizationResult:
        """
        Extracts vector geometry from SVG for direct import.
        """
        if not isinstance(spec, PassthroughSpec):
            spec = PassthroughSpec()

        assert self.trimmed_data is not None

        svg_str = self.trimmed_data.decode("utf-8")
        all_layer_ids = [layer.layer_id for layer in parse_result.layers]

        target_layer_ids = (
            spec.active_layer_ids
            if spec.active_layer_ids is not None
            else all_layer_ids
        )

        geometries_by_layer: dict[str | None, Geometry] = {}
        if spec.layer_source == LayerSource.COLORS:
            # Extract one merged geometry per resolved color.
            buckets_raw = svg_string_to_geometry_by_color(
                svg_str, 1.0, 1.0, spec.color_attr
            )
            for color_key, geo in buckets_raw:
                if color_key in target_layer_ids and not geo.is_empty():
                    geometries_by_layer[color_key] = geo
        else:
            # Extract per-layer geometries via raygeo (already in user space).
            layers_raw = svg_string_to_geometry_by_layer(svg_str, 1.0, 1.0)
            for layer_id, geo in layers_raw:
                if layer_id in target_layer_ids and not geo.is_empty():
                    geometries_by_layer[layer_id] = geo
            if NO_LAYER_KEY in target_layer_ids:
                geo = self._orphan_geometry(svg_str)
                if not geo.is_empty():
                    geometries_by_layer[NO_LAYER_KEY] = geo

        # If no layers found, fall back to the whole SVG.
        if not geometries_by_layer:
            logger.debug(
                "No layer-specific geometry found, parsing entire SVG as "
                "default."
            )
            geos = svg_string_to_geometries(svg_str, 1.0, 1.0)
            if geos:
                geo = Geometry()
                for g in geos:
                    geo.extend(g)
                if not geo.is_empty():
                    geometries_by_layer[None] = geo

        nodes, layer_node_ids = self._read_structure(
            svg_str, spec, parse_result, target_layer_ids, geometries_by_layer
        )
        return VectorizationResult(
            geometries_by_layer=geometries_by_layer,
            source_parse_result=parse_result,
            nodes=nodes,
            layer_node_ids=layer_node_ids,
        )

    def _read_structure(
        self,
        svg_str: str,
        spec: PassthroughSpec,
        parse_result: ParsingResult,
        target_layers: list[str],
        geometries_by_layer: dict[str | None, Geometry],
    ) -> tuple[list[ShapeGroup | Shape], dict[str | None, list[str]]]:
        """The file's nested groups, and the layers that cover each node.

        Grouping a layer's shapes by color, or by the layer itself, is
        the layer pass's job, so a ``<g>`` that is a layer is not
        reported as a document group: a layer is already a layer. What it
        holds is reported, in the layer's own order.

        The tree is always read by top-level group. A layer source only
        decides which steps the imported parts get, never how the parts
        are nested or the order they are drawn in, so grouping the read
        by color would reorder the document for no reason.

        Geometry the tree does not account for, which is what a file
        outside every named group holds, is reported as one top-level
        shape per layer, taken from the layer's own geometry. That keeps
        the ungrouped content in the same shape the layer pass gave it.
        """
        try:
            _loose, roots = svg_string_to_group_tree(
                svg_str, 1.0, 1.0, GroupKey.TOP_LEVEL_GROUP, spec.color_attr
            )
        except Exception:
            logger.exception("Could not read the SVG group structure")
            return [], {}
        layer_ids = {layer.layer_id for layer in parse_result.layers}
        nodes: list[ShapeGroup | Shape] = []
        for root in roots:
            if root.id in layer_ids and root.children:
                # A layer holding groups is a group of the file too, so it
                # becomes a group of the document, with the groups inside
                # it. A layer that only holds shapes stays a flat layer,
                # because it is then just the layer.
                nodes.append(_group_node(root))
                continue
            if root.id in layer_ids:
                _append_children(root, nodes)
                continue
            if not root.id and not root.label:
                # An unnamed top-level group is the wrapper a file puts
                # around content no group holds, which is the ungrouped
                # layer; it is added below like any other layer's rest.
                continue
            nodes.append(_group_node(root))

        by_color = spec.layer_source == LayerSource.COLORS
        layer_node_ids = _layer_coverage(
            roots, spec.color_attr if by_color else None
        )
        self._add_uncovered_layers(
            target_layers, geometries_by_layer, layer_node_ids, nodes
        )
        return nodes, layer_node_ids

    @staticmethod
    def _add_uncovered_layers(
        target_layers: list[str],
        geometries_by_layer: dict[str | None, Geometry],
        layer_node_ids: dict[str | None, list[str]],
        nodes: list[ShapeGroup | Shape],
    ) -> None:
        """Report a shape for each layer whose content the tree missed."""
        for layer_id in target_layers:
            if layer_node_ids.get(layer_id):
                continue
            geometry = geometries_by_layer.get(layer_id)
            if geometry is None or geometry.is_empty():
                continue
            shape_id = f"svg-ungrouped-{layer_id}"
            nodes.append(Shape(shape_id=shape_id, geometry=geometry))
            _add_covered(layer_node_ids, layer_id, shape_id)

    def _layer_geometries_by_svg(self, svg_str: str) -> list[LayerGeometry]:
        """Builds LayerGeometry entries from top-level SVG layer groups."""
        layers_raw = svg_string_to_geometry_by_layer(svg_str, 1.0, 1.0)
        assert self.trimmed_data is not None
        layer_manifest = extract_layer_manifest(self.trimmed_data)
        layer_names_by_id = {
            layer["id"]: layer["name"] for layer in layer_manifest
        }

        layer_geometries: list[LayerGeometry] = []
        for layer_id, geo in layers_raw:
            if not geo.is_empty():
                layer_name = layer_names_by_id.get(layer_id, layer_id)
                layer_geometries.append(
                    self._layer_geometry(layer_id, layer_name, geo)
                )
        if NO_LAYER_KEY in layer_names_by_id:
            geo = self._orphan_geometry(svg_str)
            if not geo.is_empty():
                layer_geometries.append(
                    self._layer_geometry(
                        NO_LAYER_KEY, layer_names_by_id[NO_LAYER_KEY], geo
                    )
                )
        return layer_geometries

    def _orphan_geometry(self, svg_str: str) -> Geometry:
        """Merged geometry of root-level content outside any named layer."""
        orphan_svg = filter_svg_layers(svg_str.encode("utf-8"), [NO_LAYER_KEY])
        geo = Geometry()
        for g in svg_string_to_geometries(
            orphan_svg.decode("utf-8"), 1.0, 1.0
        ):
            geo.extend(g)
        return geo

    def _layer_geometries_by_color(
        self, svg_str: str, color_attr: ColorAttr
    ) -> list[LayerGeometry]:
        """Builds LayerGeometry entries from resolved SVG colors."""
        buckets_raw = svg_string_to_geometries_by_color(
            svg_str, 1.0, 1.0, color_attr
        )
        layer_geometries: list[LayerGeometry] = []
        for color_key, geos in buckets_raw:
            geo = Geometry()
            for g in geos:
                geo.extend(g)
            if not geo.is_empty():
                layer_geometries.append(
                    self._layer_geometry(
                        color_key,
                        f"Color {color_key}",
                        geo,
                        color=(
                            None if color_key == NO_COLOR_KEY else color_key
                        ),
                    )
                )
        return layer_geometries

    def _layer_geometry(
        self,
        layer_id: str,
        name: str,
        geo: Geometry,
        color: str | None = None,
    ) -> LayerGeometry:
        min_x, min_y, max_x, max_y = geo.rect()
        w = max_x - min_x
        h = max_y - min_y
        return LayerGeometry(
            layer_id=layer_id,
            name=name,
            content_bounds=(min_x, min_y, w, h),
            color=color,
        )


def _layer_key(node_key: str) -> str:
    """The layer id a tree key stands for.

    A shape outside every named group is keyed by the empty string, which
    is the layer the manifest calls ungrouped.
    """
    return node_key or NO_LAYER_KEY


def _layer_coverage(
    roots: list[SvgGroup],
    color_attr: ColorAttr | None,
) -> dict[str | None, list[str]]:
    """Which layers cover which nodes of the tree.

    A layer covers a shape when the shape belongs to it, and a group when
    it covers everything the group holds, so a step can be named after the
    group instead of after each part inside it.

    What a shape belongs to depends only on how the import is divided:
    its colors when the layers are colors, else the top-level group it
    sits in. The colors come from the shape itself, so reading them asks
    the document nothing further. A ``None`` attribute means the layers
    are the file's groups.

    Only nodes the document actually gets are named. Content outside
    every group is not reported one shape per path: it is one shape per
    layer, added below from the layer's own geometry, so naming its
    paths here would claim nodes that never exist.
    """
    covered: dict[str | None, list[str]] = {}
    for root in roots:
        if not root.id and not root.label:
            continue
        _cover_group(root, color_attr, covered, None)
    return covered


def _color_keys(path, color_attr: ColorAttr) -> list[str]:
    """The color layers a shape belongs to, as its layer keys.

    Mirrors how the color pass buckets the shapes: fill, stroke, fill
    falling back to stroke, or either color on its own. A shape painted
    with neither lands in the bucket for content with no color.
    """
    fill, stroke = path.fill_color, path.stroke_color
    if color_attr is ColorAttr.FILL:
        keys = [fill]
    elif color_attr is ColorAttr.STROKE:
        keys = [stroke]
    elif color_attr is ColorAttr.FILL_ELSE_STROKE:
        keys = [fill or stroke]
    else:
        keys = [fill, stroke]
    present = list(dict.fromkeys(k for k in keys if k))
    return present or [NO_COLOR_KEY]


def _cover_group(
    group: SvgGroup,
    color_attr: ColorAttr | None,
    covered: dict[str | None, list[str]],
    owned_by: str | None,
) -> list[str | None]:
    """Record a group's coverage and return the layers below it."""
    covering: list[str | None] = []
    for bucket_index, (key, paths) in enumerate(group.buckets):
        for path_index, path in enumerate(paths):
            if path.geometry.is_empty():
                continue
            shape_id = _shape_id(group, bucket_index, path_index, path)
            if color_attr is None:
                keys: list[str | None] = [_layer_key(key)]
            else:
                keys = list(_color_keys(path, color_attr))
            for layer_key in keys:
                _add_covered(covered, layer_key, shape_id)
                if layer_key not in covering:
                    covering.append(layer_key)
    if not covering and owned_by is not None:
        # A group nested in a layer belongs to that layer even when it
        # draws nothing, so the layer still reaches it.
        covering = [owned_by]
    for child in group.children:
        nested = _cover_group(child, color_attr, covered, owned_by)
        for layer_key in nested:
            if layer_key not in covering:
                covering.append(layer_key)
    for layer_key in covering:
        _add_covered(covered, layer_key, _group_id(group))
    return covering


def _append_children(
    group: SvgGroup,
    nodes: list[ShapeGroup | Shape],
) -> None:
    """Report what a layer holds, without reporting the layer itself.

    The layer's own shapes come first, in the layer's order, then the
    groups inside it as groups.
    """
    nodes.extend(_shape_nodes(group))
    nodes.extend(_group_node(child) for child in group.children)


def _shape_nodes(group: SvgGroup) -> list[Shape]:
    """One shape per path a group draws.

    A path is the smallest thing the file draws, so it becomes its own
    part rather than being merged with the paths beside it.
    """
    shapes: list[Shape] = []
    for bucket_index, (_key, paths) in enumerate(group.buckets):
        for path_index, path in enumerate(paths):
            if path.geometry.is_empty():
                continue
            shapes.append(
                Shape(
                    shape_id=_shape_id(group, bucket_index, path_index, path),
                    geometry=path.geometry,
                    name=path.label or None,
                )
            )
    return shapes


def _shape_id(
    group: SvgGroup | None,
    bucket_index: int,
    path_index: int,
    path,
) -> str:
    """The id the document gives one path of the file."""
    if path.id:
        return f"svg-shape-{path.id}"
    owner = group.id if group is not None else "loose"
    return f"svg-shape-{owner}-{bucket_index}-{path_index}"


def _group_node(group: SvgGroup) -> ShapeGroup:
    """One ``<g>`` of the file, with the groups and shapes inside it.

    A group is one unit, so it becomes one ``ShapeGroup`` whose children
    are its own shapes followed by the groups nested in it. A group that
    draws nothing is still reported: the file states it, so the document
    keeps it.
    """
    children: list[ShapeGroup | Shape] = list(_shape_nodes(group))
    children.extend(_group_node(child) for child in group.children)
    name = group.label or group.id or _("Group")
    return ShapeGroup(
        group_id=_group_id(group), name=str(name), children=children
    )


def _group_id(group: SvgGroup) -> str:
    """A stable identifier for one ``<g>`` of the file."""
    return f"svg-group-{group.id}" if group.id else f"svg-group-{id(group)}"


def _add_covered(
    covered: dict[str | None, list[str]],
    key: str | None,
    node_id: str,
) -> None:
    """Record that a key covers a node, once."""
    node_ids = covered.setdefault(key, [])
    if node_id not in node_ids:
        node_ids.append(node_id)
