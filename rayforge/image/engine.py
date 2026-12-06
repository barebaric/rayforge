import logging
from collections.abc import Callable
from typing import Any

from raygeo.geo import Geometry, Matrix
from raygeo.geo.types import Rect

from ..core.vectorization_spec import (
    LayerImportMode,
    PassthroughSpec,
    TraceSpec,
    VectorizationSpec,
)
from .structures import (
    LayerGeometry,
    LayoutItem,
    ParsingResult,
    Shape,
    ShapeGroup,
    VectorizationResult,
)

logger = logging.getLogger(__name__)


class NormalizationEngine:
    """
    Phase 4: Layout Engine.

    Pure logic component that calculates how to map Native Coordinates
    (ParsingResult) to Rayforge World Coordinates (LayoutPlan) based on
    user intent (VectorizationSpec).

    Coordinate System Contract:
    --------------------------
    All inputs and outputs follow a strict coordinate system convention:

    **Native Coordinates (Input):**
    - File-specific coordinate system (e.g., SVG user units, DXF units)
    - Y-axis orientation varies by format (is_y_down flag indicates this)
    - Bounds are always absolute within the document's coordinate space
    - Units are converted to mm via native_unit_to_mm factor

    **World Coordinates (Output):**
    - Physical world coordinates in millimeters (mm)
    - Y-axis points UP (Y-Up convention)
    - Origin (0,0) is at the bottom-left of the workpiece
    - All positions are absolute in the world coordinate system

    **Normalized Coordinates (Intermediate):**
    - Unit square from (0,0) to (1,1)
    - Y-axis points UP (Y-Up convention)
    - Used as intermediate representation between native and world

    Frame of Reference:
    ------------------
    - Native bounds are relative to the document's origin
    - For Y-Down formats (SVG, images): origin is at top-left
    - For Y-Up formats (DXF): origin is at bottom-left
    - World positions preserve the original document's spatial relationships
    - untrimmed_document_bounds provides reference for Y-inversion

    Error Handling:
    ---------------
    This class does not collect errors. It assumes valid input and handles
    edge cases gracefully (e.g., degenerate bounds by normalizing to minimum
    size). Invalid inputs may produce undefined results.
    """

    @staticmethod
    def calculate_layout_item(
        bounds: Rect,
        parse_result: ParsingResult,
        layer_id: str | None = None,
        layer_name: str | None = None,
        settings: dict[str, Any] | None = None,
        color: str | None = None,
        node_id: str | None = None,
        group_name: str | None = None,
        geometry: Geometry | None = None,
        children: list["LayoutItem"] | None = None,
        as_group: bool = False,
        layer_ids: list[str | None] | None = None,
    ) -> LayoutItem:
        """
        Generates the transformation matrices for a specific bounding box.

        This is the central layout algorithm that maps Native Coordinates to
        World Coordinates through Normalized Coordinates.

        Args:
            bounds: Bounding box (x, y, width, height) in Native Coordinates.
                    These are absolute coordinates within the document's native
                    coordinate system.
            parse_result: ParsingResult containing coordinate system metadata.
            layer_id: Optional layer identifier for this item.
            layer_name: Optional human-readable layer name.
            node_id: Optional identifier of the group or shape this item
                    stands for.
            group_name: Optional human-readable group name.
            geometry: Optional explicit geometry for this item.

        Returns:
            LayoutItem containing:
            - normalization_matrix: Native -> Unit Square (0-1, Y-Up)
            - world_matrix: Unit Square (0-1, Y-Up) -> World (mm, Y-Up)
            - crop_window: The bounds in Native Coordinates

        Coordinate Transformations:
        ---------------------------
        1. Normalization Matrix:
           - Scales content to fit within unit square (0-1)
           - Translates content to origin if geometry_is_relative_to_bounds
           - Flips Y-axis if is_y_down to ensure Y-Up output

        2. World Matrix:
           - Scales unit square to physical dimensions (mm)
           - Translates to correct world position based on Y-inversion
           - For Y-Down: position measured from bottom of reference frame
           - For Y-Up: position measured from origin directly
        """
        bx, by, bw, bh = bounds

        # Protect against degenerate bounds. A zero-width or zero-height
        # bbox (e.g. a single vertical line) still needs a renderable
        # crop window, so expand it around the content instead of only
        # substituting a size for the scale.
        if bw <= 0:
            bw = 1.0
            bx -= 0.5
        if bh <= 0:
            bh = 1.0
            by -= 0.5

        # 1. Normalization Matrix: Native -> Unit Square (0-1, Y-Up)
        scale_matrix = Matrix.scale(1.0 / bw, 1.0 / bh)
        if parse_result.geometry_is_relative_to_bounds:
            # Geometry is already at its local origin (0,0) due to trimming.
            # No translation needed for normalization.
            norm_matrix = scale_matrix
        else:
            # Geometry is in global coords. Translate it to its origin first.
            norm_matrix = scale_matrix @ Matrix.translation(-bx, -by)

        # The contract is that the normalization_matrix MUST produce a Y-UP,
        # 0-1 coordinate space for the WorkPiece.
        if parse_result.is_y_down:
            # Source (SVG, PNG) is Y-Down. We need to flip it to become Y-Up.
            flip_matrix = Matrix.translation(0, 1) @ Matrix.scale(1, -1)
            norm_matrix = flip_matrix @ norm_matrix

        # 2. World Matrix: Unit Square (0-1, Y-Up) -> Physical World (mm, Y-Up)
        width_mm = bw * parse_result.native_unit_to_mm
        height_mm = bh * parse_result.native_unit_to_mm

        pos_x_mm = bx * parse_result.native_unit_to_mm

        # The frame of reference for Y-inversion is the original,
        # untrimmed page.
        ref_bounds = (
            parse_result.untrimmed_document_bounds
            or parse_result.document_bounds
        )
        _ref_x_native, ref_y_native, _ref_w_native, ref_h_native = ref_bounds

        if parse_result.is_y_down:
            # Native is Y-Down (0 at top). We invert relative to the full page.
            # The bottom of the content in native coords is by + bh.
            # The bottom of the reference frame in native coords is
            # ref_y + ref_h
            dist_from_bottom_native = (ref_y_native + ref_h_native) - (by + bh)
            pos_y_mm = dist_from_bottom_native * parse_result.native_unit_to_mm
        else:
            # Native is Y-Up (DXF). Origin is already at the bottom.
            pos_y_mm = by * parse_result.native_unit_to_mm

        world_matrix = Matrix.translation(pos_x_mm, pos_y_mm) @ Matrix.scale(
            width_mm, height_mm
        )

        return LayoutItem(
            layer_id=layer_id,
            layer_name=layer_name,
            world_matrix=world_matrix,
            normalization_matrix=norm_matrix,
            crop_window=(bx, by, bw, bh),
            settings=settings,
            color=color,
            node_id=node_id,
            group_name=group_name,
            geometry=geometry,
            children=children or [],
            as_group=as_group,
            layer_ids=list(layer_ids or []),
        )

    def calculate_layout(
        self,
        vec_result: VectorizationResult,
        spec: VectorizationSpec | None,
    ) -> list[LayoutItem]:
        """
        Calculates the layout plan for creating WorkPieces.

        Determines how vector geometry should be positioned and sized in the
        world based on the VectorizationSpec.

        Args:
            vec_result: VectorizationResult containing vectorized geometry
                        and source parse metadata.
            spec: Optional VectorizationSpec specifying layout strategy.
                  Defaults to PassthroughSpec if None.

        Returns:
            List of LayoutItem objects, each representing one WorkPiece
            configuration. May be empty if no valid geometry exists.

        Layout Strategies:
        ------------------
        For TraceSpec:
        - Single WorkPiece sized to document_bounds
        - Uses the bitmap's coordinate system as reference
        - Fallback to union of geometry bounds if document invalid

        For PassthroughSpec:
        - If create_new_layers: One WorkPiece per layer, sized to content
        - Otherwise: Single WorkPiece sized to union of all layer bounds
        - Respects active_layer_ids filter if specified
        - Falls back to document_bounds if no layers or geometry
        """
        result = vec_result.source_parse_result
        spec = spec or PassthroughSpec()

        if isinstance(spec, TraceSpec):
            # Check if we have any valid geometries
            has_valid_geo = any(
                geo and not geo.is_empty()
                for geo in vec_result.geometries_by_layer.values()
            )
            if not has_valid_geo:
                return []

            # For traced results, the coordinate system and overall bounds are
            # defined by the bitmap that was rendered for tracing. This is
            # described in the source_parse_result. The actual vector geometry
            # is just content within that frame. Using the document_bounds
            # ensures the final workpiece size matches the background image
            # size.
            bounds_to_use = result.document_bounds

            # Fallback in case the document bounds are invalid
            if bounds_to_use[2] <= 1e-6 or bounds_to_use[3] <= 1e-6:
                all_rects = []
                for geo in vec_result.geometries_by_layer.values():
                    if geo and not geo.is_empty():
                        min_x, min_y, max_x, max_y = geo.rect()
                        all_rects.append(
                            (min_x, min_y, max_x - min_x, max_y - min_y)
                        )
                if not all_rects:
                    # No geometry and no valid page bounds, return empty plan
                    return []
                bounds_to_use = self._calculate_union_rect(all_rects)

            return [
                self.calculate_layout_item(
                    bounds_to_use, result, layer_id=None, layer_name=None
                )
            ]

        # For direct vector imports (PassthroughSpec), bounds from parse phase
        # are authoritative.
        split_layers = False
        active_layers = None
        if isinstance(spec, PassthroughSpec):
            split_layers = spec.layer_import_mode != LayerImportMode.FLATTEN
            if spec.active_layer_ids:
                active_layers = set(spec.active_layer_ids)

        # Importers that report groups (such as DXF blocks) lay out each
        # group from its own geometry instead of using whole-layer bounds.
        if vec_result.nodes or vec_result.standalone_by_layer is not None:
            return self._calculate_structured_layout(
                vec_result, split_layers, active_layers
            )

        # Filter relevant layers
        target_layers: list[LayerGeometry] = result.layers
        if active_layers:
            target_layers = [
                geo for geo in result.layers if geo.layer_id in active_layers
            ]

        if not target_layers:
            # Fallback for empty files or no matching layers: use page bounds.
            # But if page bounds are effectively zero-sized, return empty plan.
            _bx, _by, bw, bh = result.document_bounds
            if bw <= 1e-6 or bh <= 1e-6:
                return []
            return [
                self.calculate_layout_item(
                    result.document_bounds,
                    result,
                    layer_id=None,
                    layer_name=None,
                )
            ]

        if split_layers:
            # Strategy: Each layer gets its own workpiece, sized to its
            # content and positioned correctly in the world.
            plan = []
            for layer in target_layers:
                settings = vec_result.layer_settings.get(layer.layer_id)
                plan.append(
                    self.calculate_layout_item(
                        layer.content_bounds,
                        result,
                        layer_id=layer.layer_id,
                        layer_name=layer.name,
                        settings=settings,
                        color=layer.color,
                    )
                )
            return plan
        else:
            # Strategy: Merged (Union Rect)
            # Calculate union of all content bounds
            union_rect = self._calculate_union_rect(
                [geo.content_bounds for geo in target_layers]
            )

            # If union is zero/invalid (e.g. empty layers), fallback to page
            if union_rect[2] <= 0 or union_rect[3] <= 0:
                union_rect = result.document_bounds

            return [
                self.calculate_layout_item(
                    union_rect, result, layer_id=None, layer_name=None
                )
            ]

    def _calculate_structured_layout(
        self,
        vec_result: VectorizationResult,
        split_layers: bool,
        active_layers: set[str] | None,
    ) -> list[LayoutItem]:
        """Lays out the file's node tree.

        Each group is sized to its own content, so a block keeps its
        bounds instead of being stretched to its layer's. The tree is
        walked once and a node's children land in that node's
        ``children``, so the layout has the same shape as the tree.

        A node becomes exactly one item, however many layers reference it:
        a layer points at nodes, it does not own or copy them. With layers
        kept apart, an item is placed on the first layer that references
        it, which is what gives it its settings; the remaining layers are
        still recorded on the node, for whoever needs them later.
        """
        result = vec_result.source_parse_result
        names: dict[str | None, str] = {
            layer.layer_id: layer.name for layer in result.layers
        }
        colors: dict[str | None, str | None] = {
            layer.layer_id: layer.color for layer in result.layers
        }
        layers_of = self._layers_by_node(vec_result.layer_node_ids)
        ordered_layers: list[str | None] = [
            layer.layer_id for layer in result.layers
        ]

        def is_active(layer_id: str | None) -> bool:
            return active_layers is None or layer_id in active_layers

        def layout_node(node: "ShapeGroup | Shape") -> list[LayoutItem]:
            if isinstance(node, Shape):
                if node.geometry.is_empty():
                    return []
                covering = self._covering_layers(
                    node.shape_id, layers_of, ordered_layers, is_active
                )
                # A shape whose layers were all deselected is not imported.
                if layers_of.get(node.shape_id) and not covering:
                    return []
                layer_id = covering[0] if covering else None
                return [
                    self._structured_item(
                        result,
                        node.geometry,
                        layer_id,
                        names.get(layer_id),
                        colors.get(layer_id),
                        vec_result.layer_settings.get(layer_id),
                        node_id=node.shape_id,
                        layer_ids=covering,
                    )
                ]

            children: list[LayoutItem] = []
            for child in node.children:
                children.extend(layout_node(child))
            if not children:
                return []
            # A group's children follow layer order, which is the order
            # they were laid out in when a group was one row per layer.
            rank = {layer_id: i for i, layer_id in enumerate(ordered_layers)}
            children.sort(
                key=lambda child: rank.get(child.layer_id, len(rank))
            )
            if split_layers and not children:
                return []

            if not split_layers:
                # Flattened: the group's content is one WorkPiece on one
                # layer, so the children collapse into a single item
                # rather than being kept apart.
                geometry = self._items_geometry(children)
                return [
                    self._structured_item(
                        result,
                        geometry,
                        None,
                        None,
                        None,
                        None,
                        node_id=node.group_id,
                        group_name=node.name,
                        children=None,
                        as_group=True,
                    )
                ]

            # A group is not on a layer. Its content is, and the covering
            # layers are the union of its children's, so the document
            # stage can still see every layer the group reaches.
            covering: list[str | None] = []
            for child in children:
                for layer_id in child.layer_ids:
                    if layer_id not in covering:
                        covering.append(layer_id)
            geometry = self._items_geometry(children)
            return [
                self._structured_item(
                    result,
                    geometry,
                    None,
                    None,
                    None,
                    None,
                    node_id=node.group_id,
                    group_name=node.name,
                    children=children,
                    layer_ids=covering,
                )
            ]

        # Layers are walked in layer order, and each layer contributes its
        # own geometry followed by the nodes that layer references. That
        # is the order the importer has always produced, so a plan stays
        # stable as the group model changes underneath it.
        plan: list[LayoutItem] = []
        if not split_layers:
            # Flattened: one layer's worth of content. The nodes come
            # first, then the loose geometry, which is the order a
            # flattened import has always produced.
            for node in vec_result.nodes:
                plan.extend(layout_node(node))
            loose = Geometry()
            for geometry in (vec_result.standalone_by_layer or {}).values():
                if not geometry.is_empty():
                    loose.extend(geometry)
            if not loose.is_empty():
                plan.append(
                    self._structured_item(
                        result, loose, None, None, None, None
                    )
                )
            return plan

        standalone = vec_result.standalone_by_layer or {}
        # A node is placed once, at the first layer that covers it, so a
        # node covered by several layers is not duplicated. It still
        # records every covering layer, which is what the document stage
        # turns into one step per layer.
        nodes_by_layer: dict[str | None, list] = {}
        for node in vec_result.nodes:
            covering = self._covering_layers(
                self._node_id(node),
                layers_of,
                ordered_layers,
                is_active,
            )
            placement = covering[0] if covering else None
            nodes_by_layer.setdefault(placement, []).append(node)

        seen_layers: list[str | None] = []
        for layer_id in ordered_layers:
            if layer_id not in seen_layers:
                seen_layers.append(layer_id)
        for layer_id in list(standalone) + list(nodes_by_layer):
            if layer_id not in seen_layers:
                seen_layers.append(layer_id)

        for layer_id in seen_layers:
            if not is_active(layer_id):
                continue
            geometry = standalone.get(layer_id)
            if geometry is not None and not geometry.is_empty():
                plan.append(
                    self._structured_item(
                        result,
                        geometry,
                        layer_id,
                        names.get(layer_id),
                        colors.get(layer_id),
                        vec_result.layer_settings.get(layer_id),
                    )
                )
            for node in nodes_by_layer.get(layer_id, []):
                plan.extend(layout_node(node))
        return plan

    @staticmethod
    def _node_id(node: "ShapeGroup | Shape") -> str:
        """The identifier of a node, whichever kind it is."""
        if isinstance(node, Shape):
            return node.shape_id
        return node.group_id

    @staticmethod
    def _covering_layers(
        node_id: str,
        layers_of: dict[str, list[str | None]],
        ordered_layers: list[str | None],
        is_active: Callable[[str | None], bool],
    ) -> list[str | None]:
        """The active layers that cover a node, in layer order.

        The layers point at the node, so this is that relation read for
        one node. It returns every covering layer, not one: a node is one
        thing and may be covered by several layers, and the document
        stage builds a step per layer over it. A node no layer names gets
        no layers, and is still laid out so a reported structure is never
        silently dropped.
        """
        wanted = layers_of.get(node_id)
        if not wanted:
            return []
        found = [
            layer_id
            for layer_id in ordered_layers
            if layer_id in wanted and is_active(layer_id)
        ]
        found.extend(
            layer_id
            for layer_id in wanted
            if layer_id not in found and is_active(layer_id)
        )
        return found

    @staticmethod
    def _items_geometry(items: list[LayoutItem]) -> Geometry:
        """The geometry of every leaf item, merged, for sizing a group."""
        merged = Geometry()
        for item in items:
            for leaf in item.children or [item]:
                if leaf.geometry is not None:
                    merged.extend(leaf.geometry)
        return merged

    @staticmethod
    def _layers_by_node(
        layer_node_ids: dict[str | None, list[str]],
    ) -> dict[str, list[str | None]]:
        """Invert the layer-to-node map into node-to-layers.

        The reference points from the layer to the node, which is what
        lets one node be covered by several layers. The layout needs the
        other direction to ask "which layers does this shape appear on",
        so it inverts the map rather than the map being stored both ways.
        """
        inverted: dict[str, list[str | None]] = {}
        for layer_id, node_ids in layer_node_ids.items():
            for node_id in node_ids:
                inverted.setdefault(node_id, []).append(layer_id)
        return inverted

    def _structured_item(
        self,
        parse_result: ParsingResult,
        geometry: Geometry,
        layer_id: str | None,
        layer_name: str | None,
        color: str | None,
        settings: dict[str, Any] | None,
        node_id: str | None = None,
        group_name: str | None = None,
        children: list[LayoutItem] | None = None,
        as_group: bool = False,
        layer_ids: list[str | None] | None = None,
    ) -> LayoutItem:
        """A layout item sized to the bounds of one geometry."""
        min_x, min_y, max_x, max_y = geometry.rect()
        bounds = (min_x, min_y, max_x - min_x, max_y - min_y)
        return self.calculate_layout_item(
            bounds,
            parse_result,
            layer_id=layer_id,
            layer_name=layer_name,
            settings=settings,
            color=color,
            node_id=node_id,
            group_name=group_name,
            geometry=geometry,
            children=children or [],
            as_group=as_group,
            layer_ids=list(layer_ids or []),
        )

    def _calculate_union_rect(self, rects: list[Rect]) -> Rect:
        if not rects:
            return (0.0, 0.0, 0.0, 0.0)

        min_x = rects[0][0]
        min_y = rects[0][1]
        max_x = min_x + rects[0][2]
        max_y = min_y + rects[0][3]

        for x, y, w, h in rects[1:]:
            min_x = min(min_x, x)
            min_y = min(min_y, y)
            max_x = max(max_x, x + w)
            max_y = max(max_y, y + h)

        return (min_x, min_y, max_x - min_x, max_y - min_y)
