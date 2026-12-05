import logging
from gettext import gettext as _
from typing import Any

from raygeo.geo import Geometry, Matrix
from raygeo.geo.types import Rect

from ..core.color import pick_unused_color
from ..core.group import Group
from ..core.item import DocItem
from ..core.source_asset import SourceAsset
from ..core.source_asset_segment import SourceAssetSegment
from ..core.step_registry import step_registry
from ..core.vectorization_spec import (
    LayerImportMode,
    PassthroughSpec,
    VectorizationSpec,
)
from ..core.workpiece import WorkPiece
from .structures import LayoutItem, SourceLayerInfo

logger = logging.getLogger(__name__)


class ItemAssembler:
    """
    Phase 5: Object Assembly.

    Factory that instantiates Rayforge domain objects (WorkPieces)
    based on the LayoutPlan calculated by the NormalizationEngine.

    Coordinate System Contract:
    --------------------------
    Input (LayoutItem):
    - crop_window: Native Coordinates (file-specific units)
    - normalization_matrix: Transforms Native -> Normalized (0-1, Y-Up)
    - world_matrix: Transforms Normalized (0-1, Y-Up) -> World (mm, Y-Up)

    Output (DocItems):
    - WorkPieces are positioned in World Coordinates (mm, Y-Up)
    - The transformation matrices are applied to the WorkPiece.matrix
    - Origin (0,0) is at the bottom-left of the workpiece

    Frame of Reference:
    ------------------
    - crop_window is absolute in the document's native coordinate space
    - The world_matrix positions the workpiece in the world coordinate system
    - All output DocItems are ready for insertion into the document

    Error Handling:
    ---------------
    This class does not collect errors. It assumes valid input from the
    NormalizationEngine. Invalid inputs may produce undefined results.
    """

    def create_items(
        self,
        source_asset: SourceAsset,
        layout_plan: list[LayoutItem],
        spec: VectorizationSpec,
        source_name: str,
        geometries: dict[str | None, Geometry],
        document_bounds: Rect | None = None,
        layer_order: list[str] | None = None,
    ) -> tuple[list[DocItem], list[SourceLayerInfo]]:
        """
        Creates WorkPieces from the layout plan.

        Instantiates WorkPieces based on the LayoutItem configurations
        calculated by the NormalizationEngine. For imports that split
        per source layer, the source layers' metadata is returned
        alongside so the caller can create a workflow per source layer.

        Coordinate System:
        ------------------
        Input:
        - layout_plan: LayoutItems with transformation matrices
        - geometries: Geometry in Native Coordinates
        - document_bounds: Optional bounds in Native Coordinates

        Output:
        - WorkPieces positioned in World Coordinates (mm, Y-Up) with
          transformation matrices applied

        Args:
            source_asset: The SourceAsset representing the imported file.
            layout_plan: List of LayoutItem configurations from
                         NormalizationEngine. Each contains transformation
                         matrices and crop windows.
            spec: VectorizationSpec describing the vectorization approach.
            source_name: Base name for the resulting DocItems.
            geometries: Dict of Geometry objects keyed by layer ID.
                        Geometry is in Native Coordinates.
            document_bounds: Optional document bounds in Native Coordinates.
                            Used for debugging and reference.
            layer_order: Every source layer of the file, in the order the
                         source defines them, active or not. A layer's
                         color is assigned from this order rather than
                         from the active selection, so hiding a layer
                         does not recolor the ones that stay visible.

        Returns:
            A (items, source_layers) tuple. items is the list of
            WorkPieces ready for insertion into the document; it holds
            one Group instead when the spec asks to group the imported
            layers. May be empty if layout_plan is empty.
            source_layers carries the per-source-layer metadata in
            import order.

        Frame of Reference:
        ------------------
        - crop_window in LayoutItem is absolute in native coordinate space
        - For raster sources: crop_window contains pixel coordinates
        - For vector sources (SVG): crop_window contains native user-units
        - The WorkPiece/Renderer logic handles the distinction

        Error Handling:
        ---------------
        This method assumes valid input from the NormalizationEngine.
        Invalid inputs may produce undefined results.
        """
        if not layout_plan:
            return [], []

        items: list[DocItem] = []
        source_layers: list[SourceLayerInfo] = []
        overlays: dict[str, SourceLayerInfo] = {}
        groups_by_key: dict[str, Group] = {}
        colors = self._layer_colors(layout_plan, layer_order)

        logger.debug(f"ItemAssembler: document_bounds={document_bounds}")

        for item in layout_plan:
            # 1. Create the Segment
            # This links the WorkPiece to the specific subset of the source
            # file
            geo = item.geometry
            if geo is None:
                geo = self._lookup_geometry(item, geometries)

            # The `item.crop_window` is in absolute native coordinates.
            # For rendering trimmed vector files (like SVG), the renderer
            # needs an absolute viewBox to render the correct portion of the
            # source file. We pass this through directly.
            # NOTE: For raster sources, this field contains pixel coordinates.
            # For vector sources (SVG), it contains native user-units.
            # The respective WorkPiece/Renderer logic must handle this
            # distinction.
            logger.debug(
                f"ItemAssembler: item.crop_window={item.crop_window}, "
                f"layer_id={item.layer_id}"
            )

            segment = SourceAssetSegment(
                source_asset_uid=source_asset.uid,
                vectorization_spec=spec,
                layer_id=item.layer_id,
                pristine_geometry=geo,
                normalization_matrix=item.normalization_matrix,
                crop_window_px=item.crop_window,
            )

            # Note: We should probably store physical dimensions on the segment
            # for split/crop reference, calculated from the world matrix scale.
            w_mm, h_mm = item.world_matrix.get_abs_scale()
            segment.cropped_width_mm = w_mm
            segment.cropped_height_mm = h_mm

            # 2. Create the WorkPiece. The group carries the block's name,
            # so the piece is named after the source layer it came from.
            name = item.layer_name or (
                item.layer_id if item.layer_id else source_name
            )
            wp = WorkPiece(name=name, source_segment=segment)

            # 3. Apply Physical Transforms
            wp.matrix = item.world_matrix
            wp.natural_width_mm = w_mm
            wp.natural_height_mm = h_mm

            # 4. Track the source layer's metadata so the caller can
            # create a workflow per source layer. Sketches
            # (layer_id="__default__") are not source layers. Each layer
            # also records the parts on it, which is what says which
            # part belongs to which layer once the groups are assembled.
            split = bool(
                item.layer_id
                and item.layer_id != "__default__"
                and isinstance(spec, PassthroughSpec)
                and spec.layer_import_mode != LayerImportMode.FLATTEN
            )
            if split:
                assert item.layer_id is not None
                overlay = overlays.get(item.layer_id)
                if overlay is None:
                    overlay = SourceLayerInfo(
                        layer_id=item.layer_id,
                        name=item.layer_name or item.layer_id or source_name,
                        color=colors[item.layer_id],
                        settings=item.settings,
                    )
                    overlays[item.layer_id] = overlay
                    source_layers.append(overlay)
                overlay.workpieces.append(wp)

            # 5. Attach the WorkPiece inside the groups it belongs to.
            # The groups nest as they do in the file, and a group is
            # created when its first part arrives; one that only holds
            # other groups therefore exists in the document too. A block
            # insertion stays one group even when its content comes from
            # several source layers, because the caller assigns each
            # part to a workflow on its own.
            group = self._enclosing_group(item, groups_by_key, items)
            if group is not None:
                group.add_child(wp)
            else:
                items.append(wp)

        # Groups are positioned on the document's unit square like every
        # other DocItem, so their children become relative to that square.
        # The innermost groups go first: fitting a group rebases its
        # children onto it, so a nested group must already be fitted
        # when its parent measures it.
        for group in sorted(
            groups_by_key.values(),
            key=ItemAssembler._group_depth,
            reverse=True,
        ):
            self._fit_group_to_children(group)

        # 6. Wrap the imported content in one group when the spec asks
        # for it. Parts keep their source layer, so each still lands on
        # its own workflow, but the graphic moves and scales as a unit
        # until the user ungroups it.
        if (
            isinstance(spec, PassthroughSpec)
            and spec.group_imported_layers
            and len(items) > 1
        ):
            imported_group = Group(name=source_name)
            imported_group.set_children(items)
            self._fit_group_to_children(imported_group)
            items = [imported_group]

        return items, source_layers

    @staticmethod
    def _layer_colors(
        layout_plan: list[LayoutItem],
        layer_order: list[str] | None,
    ) -> dict[str, str]:
        """The color each source layer contributes to the document.

        A layer the source colors itself keeps that color. Every other
        layer takes the next unused palette color, assigned in
        ``layer_order`` — which lists all of the file's layers, not only
        the active ones. Assigning over the full order is what keeps a
        layer's color stable while the user toggles other layers: seeding
        the palette from the active selection instead would let a hidden
        layer free its color and shift every layer after it.
        """
        explicit: dict[str, str] = {}
        for item in layout_plan:
            if item.layer_id and item.color:
                explicit.setdefault(item.layer_id, item.color)

        order = list(layer_order or [])
        for item in layout_plan:
            if item.layer_id and item.layer_id not in order:
                order.append(item.layer_id)

        assigned: dict[str, str] = dict(explicit)
        used = set(explicit.values())
        for layer_id in order:
            if layer_id in assigned:
                continue
            color = pick_unused_color(used)
            assigned[layer_id] = color
            used.add(color)
        return assigned

    @staticmethod
    def _enclosing_group(
        item: LayoutItem,
        groups_by_key: dict[str, Group],
        items: list[DocItem],
    ) -> Group | None:
        """The group an item's part belongs in, creating it if needed.

        The item names its group and every group above it. A group is
        created when its first part arrives, nested in the group above
        it, and a top-level group joins the items. A group that only
        holds other groups is therefore in the document too, although
        no part is ever added to it directly.
        """
        chain = list(item.parent_groups)
        if item.group_id:
            chain.append((item.group_id, item.group_name or _("Group")))
        parent: Group | None = None
        for group_id, name in chain:
            group = groups_by_key.get(group_id)
            if group is None:
                group = Group(name=name)
                group.import_group_id = group_id
                groups_by_key[group_id] = group
                if parent is None:
                    items.append(group)
                else:
                    parent.add_child(group)
            parent = group
        return parent

    @staticmethod
    def _group_depth(group: Group) -> int:
        """How many groups the group sits in."""
        depth = 0
        parent = group.parent
        while isinstance(parent, Group):
            depth += 1
            parent = parent.parent
        return depth

    @staticmethod
    def apply_settings_to_workflow(
        workflow, name: str, settings: dict[str, Any]
    ) -> None:
        """Create a configured step on the workflow from importer
        settings.

        Source layers tagged ``_is_image_layer`` (e.g. LightBurn
        ``CutSetting_Img``) get an ``EngraveStep``; everything else gets
        a ``ContourStep``.

        The settings dict uses the step's own attribute names
        (canonicalised by the importer); the step applies the domain
        settings it owns via :meth:`Step.apply_import_settings`. Only
        the structural ``passes`` value (a transformer config) is
        handled here.
        """
        is_image = bool(settings.get("_is_image_layer"))
        if is_image:
            step_name, typelabel = "EngraveStep", "Engrave"
        else:
            step_name, typelabel = "ContourStep", "Contour"
        cls = step_registry.get(step_name)
        if cls is None:
            return

        try:
            step = cls(typelabel=typelabel, name=name)
            per_wp, per_step = cls.get_default_transformers_dicts()
            step.per_workpiece_transformers_dicts = per_wp
            step.per_step_transformers_dicts = per_step
        except Exception:
            logger.exception("Failed to set up step from settings")
            return

        step.apply_import_settings(settings)

        passes = settings.get("passes")
        if passes is not None:
            for t in step.per_step_transformers_dicts:
                if t.get("name") == "MultiPassTransformer":
                    t["passes"] = passes
                    break

        workflow.add_step(step)

    @staticmethod
    def _fit_group_to_children(group: Group) -> None:
        """Maps a group's unit square onto the bounds of its children.

        WorkPieces are created with world matrices so they can be placed
        in the document directly. A group wraps some of them, so its own
        matrix has to take over their common position and size, and the
        children's matrices become relative to the group.
        """
        rects: list[tuple[float, float, float, float]] = []
        for child in group.children:
            ItemAssembler._collect_rects(child, Matrix.identity(), rects)
        if not rects:
            return

        min_x = min(rect[0] for rect in rects)
        min_y = min(rect[1] for rect in rects)
        max_x = max(rect[0] + rect[2] for rect in rects)
        max_y = max(rect[1] + rect[3] for rect in rects)
        # A block may be a single line, so its bounds can be degenerate.
        # Keep the mapping invertible rather than leaving the group with
        # an identity matrix and world-space children.
        width = max(max_x - min_x, 1e-9)
        height = max(max_y - min_y, 1e-9)

        group_matrix = Matrix.translation(min_x, min_y) @ Matrix.scale(
            width, height
        )
        try:
            inverse = group_matrix.invert()
        except ValueError:
            return

        children = [(child, child.matrix.copy()) for child in group.children]
        group.matrix = group_matrix
        for child, old_matrix in children:
            child.matrix = inverse @ old_matrix

    @staticmethod
    def _collect_rects(
        item: DocItem,
        parent_transform: Matrix,
        rects: list[tuple[float, float, float, float]],
    ) -> None:
        """Collects the bounding rects of an item's WorkPieces."""
        transform = parent_transform @ item.matrix
        if isinstance(item, Group):
            for child in item.children:
                ItemAssembler._collect_rects(child, transform, rects)
            return
        if not isinstance(item, WorkPiece):
            return
        local = item.get_local_bbox()
        if not local:
            return
        corners = [
            (local[0], local[1]),
            (local[0] + local[2], local[1]),
            (local[0] + local[2], local[1] + local[3]),
            (local[0], local[1] + local[3]),
        ]
        world = [transform.transform_point(point) for point in corners]
        min_x = min(p[0] for p in world)
        min_y = min(p[1] for p in world)
        max_x = max(p[0] for p in world)
        max_y = max(p[1] for p in world)
        rects.append((min_x, min_y, max_x - min_x, max_y - min_y))

    @staticmethod
    def _lookup_geometry(
        item: LayoutItem,
        geometries: dict[str | None, Geometry],
    ) -> Geometry | None:
        """The geometry a layout item refers to when it carries none."""
        if item.layer_id is not None:
            # Split strategy: get geometry for the specific layer
            return geometries.get(item.layer_id)
        # Merge strategy: combine all available geometries
        if not geometries:
            return None
        merged_geo = Geometry()
        for geo in geometries.values():
            if geo and not geo.is_empty():
                merged_geo.extend(geo)
        return merged_geo if not merged_geo.is_empty() else None
