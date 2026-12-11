import logging
from collections.abc import Callable
from gettext import gettext as _
from typing import Any

from raygeo.geo import Geometry, Matrix
from raygeo.geo.types import Rect

from ..core.color import pick_unused_color
from ..core.group import Group
from ..core.import_spec import ImportSpec, RunOrder
from ..core.item import DocItem
from ..core.source_asset import SourceAsset
from ..core.source_asset_segment import SourceAssetSegment
from ..core.step_registry import step_registry
from ..core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
)
from ..core.workflow import Workflow, WorkflowByStep
from ..core.workflow_registry import workflow_registry
from ..core.workpiece import WorkPiece
from .structures import (
    LayerStep,
    LayoutItem,
    SourceLayer,
    SourceLayerInfo,
    WorkflowPlan,
)

logger = logging.getLogger(__name__)


class ItemAssembler:
    """
    Phase 5: Object Assembly.

    Factory that instantiates Rayforge domain objects (groups, parts and
    the workflow with its steps) based on the LayoutPlan calculated by
    the NormalizationEngine.

    This phase builds the whole of what an import contributes to a
    document. It never reads the machine, a recipe or the editor: a layer
    the file configures gives its step its settings, so everything here
    is a function of the file. What does need the application -- merging
    the work into an existing workflow, and filling recipe defaults into
    steps the file left unconfigured -- is ``rayforge.doceditor``'s.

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

    @classmethod
    def plan_workflow(
        cls,
        items: list[DocItem],
        source_layers: list[SourceLayerInfo],
        run_order: RunOrder,
        step_type_of: Callable[[str], str | None] | None = None,
    ) -> WorkflowPlan:
        """The workflow an import with this run order builds.

        ``step_type_of`` resolves a colour to the step class the user's
        colour rules give it. Those rules live in the application, not
        the file, so the caller supplies the lookup; without it a layer's
        step class follows the file's own settings.

        A layer is an operation, so the plan has one step per source
        layer. ``AUTO`` runs part by part when a group holds parts from
        more than one layer, and layer by layer otherwise.

        Args:
            items: The items just assembled, groups included.
            source_layers: The layers the import found, each listing the
                           targets it covers.
            run_order: The order the user chose, or ``AUTO``.
        """
        steps: list[LayerStep] = []
        for layer in source_layers:
            if not layer.target_uids:
                continue
            step_type = (
                step_type_of(layer.color)
                if step_type_of is not None and layer.color
                else None
            )
            steps.append(
                LayerStep(
                    layer_id=layer.layer_id or "",
                    name=layer.name,
                    target_uids=list(layer.target_uids),
                    engraving=cls._is_engraving(layer, step_type),
                    settings=layer.settings,
                    step_type=step_type,
                    name_is_color=layer.name_is_color,
                )
            )
        order = cls._resolve_run_order(run_order, items)
        return WorkflowPlan(steps=cls._ordered(steps, order), run_order=order)

    @staticmethod
    def _resolve_run_order(
        run_order: RunOrder,
        items: list[DocItem],
    ) -> RunOrder:
        """Turns ``AUTO`` into the order that suits the imported content."""
        if run_order is not RunOrder.AUTO:
            return run_order
        return (
            RunOrder.PART_BY_PART
            if ItemAssembler._a_group_spans_layers(items)
            else RunOrder.LAYER_BY_LAYER
        )

    @staticmethod
    def _a_group_spans_layers(items: list[DocItem]) -> bool:
        """Whether one group holds parts from more than one source layer."""
        for item in ItemAssembler._walk_items(items):
            if not isinstance(item, Group):
                continue
            layers = {
                part.source_segment.layer_id
                for part in item.all_workpieces
                if part.source_segment is not None
            }
            if len(layers) > 1:
                return True
        return False

    @staticmethod
    def _walk_items(items: list[DocItem]):
        """Every item, groups included, depth first."""
        for item in items:
            yield item
            if isinstance(item, Group):
                yield from ItemAssembler._walk_items(item.children)

    @staticmethod
    def _ordered(steps: list[LayerStep], order: RunOrder) -> list[LayerStep]:
        """Engraving first, then the cutting layers, in import order."""
        if order is RunOrder.PART_BY_PART:
            return steps
        engraving = [step for step in steps if step.engraving]
        cutting = [step for step in steps if not step.engraving]
        return engraving + cutting

    @staticmethod
    def _is_engraving(
        layer: SourceLayerInfo, resolved_step_type: str | None = None
    ) -> bool:
        """Whether a layer is engraving work rather than cutting.

        What the work is comes from the source, not from the geometry: a
        layer can name the step class its work needs, and a colour rule
        can name it for the layer's colour. An engraving step runs
        first. Anything else cuts. Guessing from the geometry would
        need the part's outline, which an import does not have before
        the document provides its context.
        """
        step_type = resolved_step_type or (layer.settings or {}).get(
            "step_type"
        )
        return step_type == "EngraveStep"

    @staticmethod
    def create_workflow(plan: WorkflowPlan) -> Workflow:
        """Builds the workflow a plan describes, steps and all.

        The class follows the plan's run order, and each step starts from
        the settings its layer's file provides.

        A layer the file says nothing about still gets its step, but one
        with default settings: which recipe a machine cuts with is not a
        fact about the file, so ``doceditor`` applies it afterwards. The
        step exists here all the same, so the workflow this import
        contributes is complete rather than half-built.
        """
        workflow_cls = next(
            (
                cls
                for cls in workflow_registry.all()
                if cls.RUN_ORDER is plan.run_order
            ),
            WorkflowByStep,
        )
        workflow = workflow_cls(_("Imported"))
        for layer_step in plan.steps:
            ItemAssembler._add_layer_step(workflow, layer_step)
        return workflow

    @staticmethod
    def _add_layer_step(workflow: Workflow, layer_step: LayerStep) -> None:
        """Adds one layer's work to the workflow as its own step."""
        before = set(workflow.steps)
        ItemAssembler.apply_settings_to_workflow(
            workflow,
            layer_step.name,
            layer_step.settings or {},
            layer_step.step_type,
            layer_step.name_is_color,
        )
        for step in workflow.steps:
            if step in before:
                continue
            step.set_target_uids(list(layer_step.target_uids))

    def create_items(
        self,
        source_asset: SourceAsset,
        layout_plan: list[LayoutItem],
        spec: ImportSpec,
        source_name: str,
        geometries: dict[str | None, Geometry],
        document_bounds: Rect | None = None,
        layers: list[SourceLayer] | None = None,
    ) -> tuple[list[DocItem], list[Workflow], list[SourceLayerInfo]]:
        """
        Creates the document's items from the layout plan.

        Instantiates groups and parts from the LayoutItem tree the
        NormalizationEngine calculated, and -- when the spec's run order
        is set -- the workflow those parts belong to, with one step per
        source layer.

        The spec's run order decides the workflow's class. None means
        this import contributes no workflow -- a traced bitmap has no
        layers to build steps from -- and the caller places its parts
        instead.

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
            spec: ImportSpec describing the import. Its vectorization half
                  decides how the layers are read, its run order whether a
                  workflow is built, and its colour-rule lookup which step
                  class a colour gets.
            source_name: Base name for the resulting DocItems.
            geometries: Dict of Geometry objects keyed by layer ID.
                        Geometry is in Native Coordinates.
            document_bounds: Optional document bounds in Native Coordinates.
                            Used for debugging and reference.
            layers: What each source layer is called and holds.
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
            return [], [], []

        items: list[DocItem] = []
        source_layers: list[SourceLayerInfo] = []
        layers = layers or []
        source_layers_by_id = {layer.layer_id: layer for layer in layers}
        colors = self._layer_colors(layout_plan, layers)

        logger.debug(f"ItemAssembler: document_bounds={document_bounds}")

        part_layers: dict[str, list[str | None]] = {}
        layer_order: list[str] = []

        def record_target(target: DocItem, covering: list[str | None]) -> None:
            """Remember which layers cover a built part.

            A part can be covered by several layers, so it is listed
            under each. The document's targets are decided once the whole
            tree is built, because a target is only worth naming when it
            cannot be replaced by a group around it.
            """
            if not isinstance(target, WorkPiece):
                return
            part_layers[target.uid] = list(covering)
            for layer_id in covering:
                if not layer_id or layer_id == "__default__":
                    continue
                if layer_id not in layer_order:
                    layer_order.append(layer_id)

        def build(item: LayoutItem) -> DocItem | None:
            """One DocItem for one layout item, children included."""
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
            # An importer that reports no layers leaves layer_ids empty;
            # then the item itself is the only statement of which layer it
            # belongs to, which is the single-layer case.
            covering = list(item.layer_ids)
            placement_layer = covering[0] if covering else None
            logger.debug(
                f"ItemAssembler: item.crop_window={item.crop_window}, "
                f"layer_ids={covering}"
            )

            segment = SourceAssetSegment(
                source_asset_uid=source_asset.uid,
                import_spec=spec,
                layer_id=placement_layer,
                pristine_geometry=geo,
                normalization_matrix=item.normalization_matrix,
                crop_window_px=item.crop_window,
            )

            # Note: We should probably store physical dimensions on the segment
            # for split/crop reference, calculated from the world matrix scale.
            w_mm, h_mm = item.world_matrix.get_abs_scale()
            segment.cropped_width_mm = w_mm
            segment.cropped_height_mm = h_mm

            # 2. Create the WorkPiece. A node carries its own name; an
            # item with none is named after the layer it was placed on,
            # which is what an ungrouped shape has to go on.
            name = (
                item.node_name
                or _layer_name(source_layers_by_id, placement_layer)
                or source_name
            )
            wp = WorkPiece(name=name, source_segment=segment)

            # 3. Apply Physical Transforms
            wp.matrix = item.world_matrix
            wp.natural_width_mm = w_mm
            wp.natural_height_mm = h_mm

            # 4. A node with children is a group: its children become the
            # document's children, so nesting is containment rather than
            # an identifier to be matched up later. A flattened group has
            # no children left, because its content merged into it, but
            # it is still a group.
            if item.children or item.as_group:
                group = Group(name=item.node_name or _("Group"))
                # The id names the group in its source file, which is what
                # lets a reload find it again once it has moved.
                group.import_group_id = item.node_id
                for child in item.children:
                    built = build(child)
                    if built is not None:
                        group.add_child(built)
                # A group with no children either merged its content,
                # which flattening does, or draws nothing at all. Only
                # the merged case has a part to hold.
                if (
                    not group.children
                    and item.as_group
                    and geo is not None
                    and not geo.is_empty()
                ):
                    group.add_child(wp)
                group.matrix = item.world_matrix
                record_target(group, covering)
                return group

            # A part: the piece itself.
            record_target(wp, covering)
            return wp

        for item in layout_plan:
            built = build(item)
            if built is not None:
                items.append(built)

        # Groups are positioned on the document's unit square like every
        # other DocItem, so their children become relative to that square.
        # The innermost groups are fitted first, so that a nested group
        # is already positioned when its parent measures it.
        for group in _groups_innermost_first(items):
            self._fit_group_to_children(group)

        source_layers = self._layer_targets(
            items,
            part_layers,
            layer_order,
            source_layers_by_id,
            colors,
        )
        # A colour split names its layers after the colour it found, so
        # the colour name is generated rather than picked by the user.
        vectorization = spec.vectorization
        layer_source = (
            vectorization.layer_source
            if isinstance(vectorization, PassthroughSpec)
            else None
        )
        name_is_color = layer_source is LayerSource.COLORS
        for info in source_layers:
            info.name_is_color = name_is_color
        flat = layer_source is LayerSource.FLAT
        workflows: list[Workflow] = []
        if spec.run_order is not None and not flat:
            plan = self.plan_workflow(
                items,
                source_layers,
                spec.run_order,
                spec.step_type_of_color,
            )
            # A file with no layers has no steps to build. Returning no
            # workflow lets the caller assign the imported parts, which
            # is what an import without a division of its own needs.
            if plan.steps:
                workflows.append(self.create_workflow(plan))
        return items, workflows, source_layers

    @classmethod
    def _layer_targets(
        cls,
        items: list[DocItem],
        part_layers: dict[str, list[str | None]],
        layer_order: list[str],
        source_layers_by_id: dict[str | None, SourceLayer],
        colors: dict[str, str],
    ) -> list[SourceLayerInfo]:
        """The targets of each layer, with no target naming a larger one.

        A layer names the content it covers. Naming every part would be
        correct but redundant, so a group stands for its parts whenever
        the layer covers all of them. A group the layer only partly
        covers cannot stand for it, and that layer names the parts it
        does cover instead, so each layer's steps run its own parts and
        nothing else.
        """
        infos: list[SourceLayerInfo] = []
        for layer_id in layer_order:
            info = SourceLayerInfo(
                layer_id=layer_id,
                name=_layer_name(source_layers_by_id, layer_id),
                color=colors.get(layer_id),
                settings=_layer_settings(source_layers_by_id, layer_id),
            )
            for item in items:
                cls._add_targets(item, layer_id, part_layers, info)
            infos.append(info)
        return infos

    @classmethod
    def _add_targets(
        cls,
        item: DocItem,
        layer_id: str,
        part_layers: dict[str, list[str | None]],
        info: SourceLayerInfo,
    ) -> None:
        """Name the biggest item of this subtree that *layer_id* covers.

        A group fully covered by the layer stands for all of it, so the
        walk stops there. A group only partly covered is entered, and the
        parts of it the layer covers are named instead.
        """
        covers = cls._covers_everything(item, layer_id, part_layers)
        if covers:
            info.target_uids.append(item.uid)
            return
        if isinstance(item, Group):
            for child in item.children:
                cls._add_targets(child, layer_id, part_layers, info)

    @staticmethod
    def _covers_everything(
        item: DocItem,
        layer_id: str,
        part_layers: dict[str, list[str | None]],
    ) -> bool:
        """Whether *layer_id* covers every part of an item.

        A part is covered by the layers it was placed for. A group is
        covered only when the layer covers all of its parts, which is
        what lets the group stand in for them.
        """
        if isinstance(item, WorkPiece):
            parts: list[WorkPiece] = [item]
        elif isinstance(item, Group):
            parts = item.all_workpieces
        else:
            return False
        if not parts:
            return False
        return all(layer_id in part_layers.get(part.uid, []) for part in parts)

    @staticmethod
    def _layer_colors(
        layout_plan: list[LayoutItem],
        layers: list[SourceLayer],
    ) -> dict[str, str]:
        """The color each source layer contributes to the document.

        A layer the source colors itself keeps that color. Every other
        layer takes the next unused palette color, assigned over
        ``layers`` — all of the file's layers, not only the active ones.
        Assigning over the full order is what keeps a layer's color stable
        while the user toggles other layers: seeding the palette from the
        active selection would let a hidden layer free its color and shift
        every layer after it.
        """
        explicit = ItemAssembler._declared_colors(layout_plan, layers)
        order = ItemAssembler._layer_color_order(layout_plan, layers)
        return ItemAssembler._assign_palette_colors(order, explicit)

    @staticmethod
    def _declared_colors(
        layout_plan: list[LayoutItem],
        layers: list[SourceLayer],
    ) -> dict[str, str]:
        """The colors the source defines, keyed by layer id.

        A source that names a color per layer is the authority on it: the
        layer keeps that color, which is what makes a color-keyed import
        come out in the file's own colors. An item's color only fills in
        for a layer the source has no color for, since an item that
        covers several layers cannot say which of them it stands for.
        """
        explicit: dict[str, str] = {
            layer.layer_id: layer.color
            for layer in layers
            if layer.layer_id and layer.color
        }
        for item in _walk_layout(layout_plan):
            if not item.color:
                continue
            for layer_id in item.layer_ids:
                if layer_id and layer_id not in explicit:
                    explicit[layer_id] = item.color
        return explicit

    @staticmethod
    def _layer_color_order(
        layout_plan: list[LayoutItem],
        layers: list[SourceLayer],
    ) -> list[str]:
        """Every layer in file order, then any the plan names beyond it."""
        order = [layer.layer_id for layer in layers if layer.layer_id]
        for item in _walk_layout(layout_plan):
            for layer_id in item.layer_ids:
                if layer_id and layer_id not in order:
                    order.append(layer_id)
        return order

    @staticmethod
    def _assign_palette_colors(
        order: list[str], explicit: dict[str, str]
    ) -> dict[str, str]:
        """Give every layer without a declared color the next free one."""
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
    def apply_settings_to_workflow(
        workflow,
        name: str,
        settings: dict[str, Any],
        step_type: str | None = None,
        name_is_color: bool = False,
    ) -> None:
        """Create a configured step on the workflow from importer
        settings.

        The step class comes from ``step_type`` when the caller supplies
        one -- a colour rule names the class a colour's work needs. With
        no ``step_type``, the layer's own settings can name one; without
        that an image layer gets an ``EngraveStep`` and everything else
        a ``ContourStep``.

        The step is named after its operation and the layer it comes
        from. ``name_is_color`` says the layer name is the generated
        "Color #rrggbb", whose generated prefix the operation replaces
        rather than preceding it.

        The settings dict uses the step's own attribute names
        (canonicalised by the importer); the step applies the domain
        settings it owns via :meth:`Step.apply_import_settings`. Only
        the structural ``passes`` value (a transformer config) is
        handled here.
        """
        step_name = step_type or settings.get("step_type") or "ContourStep"
        cls = step_registry.get(step_name)
        if cls is None:
            return

        typelabel = cls.TYPELABEL or step_name
        try:
            step = cls(
                typelabel=typelabel,
                name=_step_name(typelabel, name, name_is_color),
            )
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
        if item.layer_ids:
            # Split strategy: get geometry for the specific layer
            return geometries.get(item.layer_ids[0])
        # Merge strategy: combine all available geometries
        if not geometries:
            return None
        merged_geo = Geometry()
        for geo in geometries.values():
            if geo and not geo.is_empty():
                merged_geo.extend(geo)
        return merged_geo if not merged_geo.is_empty() else None


def _groups_innermost_first(items: list[DocItem]) -> list[Group]:
    """Every Group in the tree, deepest first.

    Fitting a group rebases its children onto it, so a nested group has
    to be fitted before its parent measures it.
    """
    found: list[tuple[int, Group]] = []

    def walk(item: DocItem, depth: int) -> None:
        if isinstance(item, Group):
            found.append((depth, item))
        for child in item.children:
            walk(child, depth + 1)

    for item in items:
        walk(item, 0)
    found.sort(key=lambda pair: pair[0], reverse=True)
    return [group for _depth, group in found]


def _walk_layout(items: list[LayoutItem]):
    """Every layout item, depth first."""
    for item in items:
        yield item
        yield from _walk_layout(item.children)


def _layer_name(
    layers_by_id: dict[str | None, SourceLayer], layer_id: str | None
) -> str:
    """A layer's name, falling back to its id."""
    layer = layers_by_id.get(layer_id)
    if layer is not None and layer.name:
        return layer.name
    return layer_id or ""


def _layer_settings(
    layers_by_id: dict[str | None, SourceLayer], layer_id: str | None
) -> dict[str, Any] | None:
    """The settings the source file gives a layer."""
    layer = layers_by_id.get(layer_id)
    return layer.settings if layer is not None else None


def _step_name(
    typelabel: str, layer_name: str, name_is_color: bool = False
) -> str:
    """A step name built from its operation and the layer it comes from.

    A step is an operation, so its name says what it does and the layer
    it does it to: ``Contour Inside`` for the Inside layer of a contour
    cut. A color source names its layers "Color #rrggbb"; that prefix is
    generated, so the operation takes its place rather than preceding
    it, giving ``Contour #rrggbb``. A layer that already names the
    operation keeps its name rather than repeating it.
    """
    if name_is_color:
        prefix, _space, rest = layer_name.partition(" ")
        if prefix.lower() == "color" and rest:
            layer_name = rest
    if not layer_name:
        return typelabel
    if layer_name.casefold().startswith(typelabel.casefold()):
        return layer_name
    return f"{typelabel} {layer_name}"
