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
    GroupGeometry,
    LayerGeometry,
    LayoutItem,
    ParsingResult,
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
        group_id: str | None = None,
        group_name: str | None = None,
        geometry: Geometry | None = None,
        parent_groups: list[tuple[str, str]] | None = None,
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
            group_id: Optional identifier of the group this item joins.
            group_name: Optional group name.
            geometry: Optional explicit geometry for this item.
            parent_groups: The groups that group sits in, outermost first.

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
            group_id=group_id,
            group_name=group_name,
            geometry=geometry,
            parent_groups=parent_groups or [],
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
        if vec_result.groups or vec_result.standalone_by_layer is not None:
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
        """Lays out grouped and standalone geometry.

        Each group is sized to its own content, so a block keeps its
        bounds instead of being stretched to its layer's. When layers are
        kept apart, a group that contributes to several layers produces
        one item per layer; otherwise its pieces merge into one item.
        """
        result = vec_result.source_parse_result
        names: dict[str | None, str] = {
            layer.layer_id: layer.name for layer in result.layers
        }
        colors: dict[str | None, str | None] = {
            layer.layer_id: layer.color for layer in result.layers
        }
        standalone = vec_result.standalone_by_layer or {}
        chains = self._group_chains(vec_result.groups)

        def is_active(layer_id: str | None) -> bool:
            return active_layers is None or layer_id in active_layers

        if not split_layers:
            return self._flattened_group_layout(
                vec_result, standalone, is_active, chains
            )

        pieces_by_layer: dict[str | None, list[GroupGeometry]] = {}
        for piece in vec_result.groups:
            if piece.geometry.is_empty() or not is_active(piece.layer_id):
                continue
            pieces_by_layer.setdefault(piece.layer_id, []).append(piece)

        plan: list[LayoutItem] = []
        ordered = [layer.layer_id for layer in result.layers]
        for layer_id in ordered:
            if not is_active(layer_id):
                continue
            plan.extend(
                self._layer_structured_items(
                    result,
                    layer_id,
                    names.get(layer_id),
                    colors.get(layer_id),
                    vec_result.layer_settings.get(layer_id),
                    standalone.get(layer_id),
                    pieces_by_layer.pop(layer_id, []),
                    chains,
                )
            )
        for layer_id, pieces in pieces_by_layer.items():
            plan.extend(
                self._layer_structured_items(
                    result,
                    layer_id,
                    names.get(layer_id),
                    colors.get(layer_id),
                    vec_result.layer_settings.get(layer_id),
                    standalone.get(layer_id),
                    pieces,
                    chains,
                )
            )
        for layer_id, geometry in standalone.items():
            if layer_id in ordered:
                continue
            plan.extend(
                self._layer_structured_items(
                    result,
                    layer_id,
                    names.get(layer_id),
                    colors.get(layer_id),
                    vec_result.layer_settings.get(layer_id),
                    geometry,
                    [],
                    chains,
                )
            )
        return plan

    @staticmethod
    def _group_chains(
        groups: list[GroupGeometry],
    ) -> dict[str, list[tuple[str, str]]]:
        """The groups enclosing each group, outermost first.

        Each ancestor is an (id, name) pair. A group that only holds
        other groups gets no item of its own in a layout, so it reaches
        the document only through the groups inside it; that is why
        every ancestor is listed and not only the closest one.
        """
        parents = {piece.group_id: piece for piece in groups}
        chains: dict[str, list[tuple[str, str]]] = {}
        for group_id, piece in parents.items():
            chain: list[tuple[str, str]] = []
            seen = {group_id}
            ancestor = piece.parent_id
            while ancestor is not None and ancestor in parents:
                if ancestor in seen:
                    break
                seen.add(ancestor)
                chain.append((ancestor, parents[ancestor].name))
                ancestor = parents[ancestor].parent_id
            chain.reverse()
            chains[group_id] = chain
        return chains

    def _layer_structured_items(
        self,
        parse_result: ParsingResult,
        layer_id: str | None,
        layer_name: str | None,
        color: str | None,
        settings: dict[str, Any] | None,
        loose: Geometry | None,
        pieces: list[GroupGeometry],
        chains: dict[str, list[tuple[str, str]]],
    ) -> list[LayoutItem]:
        """One layer's standalone item followed by its group items."""
        items = []
        if loose is not None and not loose.is_empty():
            items.append(
                self._structured_item(
                    parse_result,
                    loose,
                    layer_id,
                    layer_name,
                    color,
                    settings,
                )
            )
        for piece in pieces:
            items.append(
                self._structured_item(
                    parse_result,
                    piece.geometry,
                    layer_id,
                    layer_name,
                    color,
                    settings,
                    group_id=piece.group_id,
                    group_name=piece.name,
                    parent_groups=chains.get(piece.group_id, []),
                )
            )
        return items

    def _flattened_group_layout(
        self,
        vec_result: VectorizationResult,
        standalone: dict[str | None, Geometry],
        is_active: Callable[[str | None], bool],
        chains: dict[str, list[tuple[str, str]]],
    ) -> list[LayoutItem]:
        """Merges each top-level group with the groups inside it, and
        the loose content, into one item each."""
        result = vec_result.source_parse_result
        merged: dict[str, Geometry] = {}
        order: list[str] = []
        names: dict[str, str] = {}
        for piece in vec_result.groups:
            if not is_active(piece.layer_id):
                continue
            if piece.geometry.is_empty():
                continue
            chain = chains.get(piece.group_id, [])
            top_id, top_name = (
                chain[0] if chain else (piece.group_id, piece.name)
            )
            if top_id not in merged:
                merged[top_id] = Geometry()
                order.append(top_id)
                names[top_id] = top_name
            merged[top_id].extend(piece.geometry)

        plan = []
        for group_id in order:
            geometry = merged[group_id]
            if geometry.is_empty():
                continue
            plan.append(
                self._structured_item(
                    result,
                    geometry,
                    None,
                    None,
                    None,
                    None,
                    group_id=group_id,
                    group_name=names[group_id],
                )
            )

        loose = Geometry()
        for layer_id, geometry in standalone.items():
            if not is_active(layer_id) or geometry.is_empty():
                continue
            loose.extend(geometry)
        if not loose.is_empty():
            plan.append(
                self._structured_item(result, loose, None, None, None, None)
            )
        return plan

    def _structured_item(
        self,
        parse_result: ParsingResult,
        geometry: Geometry,
        layer_id: str | None,
        layer_name: str | None,
        color: str | None,
        settings: dict[str, Any] | None,
        group_id: str | None = None,
        group_name: str | None = None,
        parent_groups: list[tuple[str, str]] | None = None,
    ) -> LayoutItem:
        """A layout item sized to the bounds of one piece of geometry."""
        min_x, min_y, max_x, max_y = geometry.rect()
        bounds = (min_x, min_y, max_x - min_x, max_y - min_y)
        return self.calculate_layout_item(
            bounds,
            parse_result,
            layer_id=layer_id,
            layer_name=layer_name,
            settings=settings,
            color=color,
            group_id=group_id,
            group_name=group_name,
            geometry=geometry,
            parent_groups=parent_groups or [],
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
