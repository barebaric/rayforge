from __future__ import annotations

import enum
import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import replace
from gettext import gettext as _
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import pyvips
from raygeo.geo import Geometry
from raygeo.geo.types import Rect

from ..core.import_spec import ImportSpec
from ..core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
    TraceSpec,
)
from .assembler import ItemAssembler
from .engine import NormalizationEngine
from .structures import (
    ImportPayload,
    ImportResult,
    ParsingResult,
    Shape,
    ShapeGroup,
    SourceLayer,
    VectorizationResult,
)

logger = logging.getLogger(__name__)

#: Affine projection onto the Z=0 plane: identity in X and Y, a zero row
#: for Z.
_PROJECT_ONTO_Z0 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]

if TYPE_CHECKING:
    from ..core.source_asset import SourceAsset
    from ..core.vectorization_spec import VectorizationSpec
    from .structures import ImportManifest


class ImporterFeature(enum.Flag):
    """
    Defines the capabilities of an Importer class.
    """

    NONE = 0
    BITMAP_TRACING = enum.auto()
    DIRECT_VECTOR = enum.auto()
    LAYER_SELECTION = enum.auto()
    PROCEDURAL_GENERATION = enum.auto()
    Z_FLATTENING = enum.auto()
    GEOMETRY_REPAIR = enum.auto()


class Importer(ABC):
    """
    An abstract base class that defines the interface for all importers.

    An Importer acts as a factory, taking raw file data and producing a
    self-contained `ImportResult`. This result contains the `ImportPayload`
    (the `SourceAsset` and `DocItem`s) and the `ParsingResult` (geometric
    facts used for contextual rendering).

    Five-Phase Import Pipeline:
    ---------------------------
    1. **Scan (Phase 1)**: Extract metadata without full processing.
       Returns ImportManifest with layer info, natural size, warnings/errors.

    2. **Parse (Phase 2)**: Extract geometric facts from the file.
       Returns ParsingResult with bounds, coordinate system info, layers.

    3. **Vectorize (Phase 3)**: Convert parsed data to vector geometry.
       Returns VectorizationResult with Geometry objects per layer.

    4. **Layout (Phase 4)**: Calculate transformations for positioning.
       NormalizationEngine produces LayoutItem with transformation matrices.

    5. **Assemble (Phase 5)**: Create the document's items.
       ItemAssembler produces the groups and parts, and -- when the spec
       asks for one -- the workflow with one step per source layer.

    Every entry point takes one ``ImportSpec``, which holds the
    ``VectorizationSpec`` and the choices that describe the document:
    which layers to import, how the parts join a workflow, and the order
    a built workflow runs in. The vectorization phase receives only
    ``ImportSpec.vectorization``, so what produces the geometry never
    depends on a document choice; the layer selection narrows the result
    afterwards.

    Phase 5 needs nothing from the application: a layer the file
    configures gives its step its settings, and a colour rule arrives as
    a lookup on the spec. What does need the application -- merging the
    work into an existing workflow and filling recipe defaults into
    steps the file left unconfigured -- is ``rayforge.doceditor``'s.

    Coordinate System Contract:
    --------------------------
    Importers must handle coordinate systems correctly:

    **Native Coordinates (Input/Output of parse/vectorize):**
    - File-specific coordinate system (SVG user units, DXF units, pixels)
    - Y-axis orientation varies by format
    - All bounds are absolute within the document's coordinate space
    - Units are converted to mm via native_unit_to_mm factor

    **World Coordinates (Final output):**
    - Physical world coordinates in millimeters (mm)
    - Y-axis points UP (Y-Up convention)
    - Origin (0,0) is at the bottom-left of the workpiece
    - All positions are absolute in the world coordinate system

    **Y-Down vs Y-Up:**
    - Y-Down formats (SVG, images): origin at top-left, Y increases downward
    - Y-Up formats (DXF): origin at bottom-left, Y increases upward
    - Importers must set is_y_down flag correctly in ParsingResult
    - NormalizationEngine handles Y-inversion for Y-Down sources

    Frame of Reference:
    ------------------
    - document_bounds are absolute in the document's native coordinate space
    - For Y-Down: origin is at top-left
    - For Y-Up: origin is at bottom-left
    - untrimmed_document_bounds provides reference for Y-inversion
    - world_frame_of_reference provides stable world coordinate frame

    Architectural Contract:
    -----------------------
    To prevent "double transformation" bugs, all importers MUST follow a
    strict separation of concerns between an object's intrinsic shape and
    its physical transformation in the document.

    1. **Generate Normalized Vectors**: The vector geometry created by the
       importer should represent the object's SHAPE, normalized to a standard
       unit size (e.g., fitting within a 1x1 box) while preserving the
       original aspect ratio.

    2. **Assign to WorkPiece**: This normalized `Geometry` is assigned to
       `WorkPiece.boundaries`. At this point, the `WorkPiece`'s transformation
       matrix should be the identity matrix (scale=1).

    3. **Apply Physical Size via Matrix**: The importer then determines the
       object's intended physical size in millimeters and calls
       `WorkPiece.set_size()`. This method correctly applies the physical
       dimensions by modifying the `WorkPiece.matrix`, scaling the
       normalized vectors to their final size.

    This ensures that the scale is applied only once, through the matrix,
    and that `WorkPiece.boundaries` remains a pure representation of shape.

    Error Handling Rules:
    --------------------
    **scan() and parse() methods:**
    - These methods COLLECT errors via add_error() and add_warning()
    - They must NEVER raise exceptions for expected error conditions
    - Errors are stored in self._errors and self._warnings lists
    - ImportManifest and ParsingResult include errors/warnings fields
    - The presence of errors does not prevent returning results

    **Other public methods (vectorize, create_source_asset, get_doc_items):**
    - These methods MAY raise exceptions for unexpected conditions
    - They should assume valid input from earlier phases
    - Errors during these phases are also collected via add_error()
    - The get_doc_items() template method handles error collection

    **General rules:**
    - Use add_warning() for non-critical issues that don't prevent import
    - Use add_error() for problems that may affect the result quality
    - Always return a result object (even if partial) rather than None
    - The ImportResult wrapper contains all collected errors/warnings
    """

    label: str
    mime_types: tuple[str, ...]
    extensions: tuple[str, ...]
    # The MIME type to record in the project file. Left unset, this is
    # the importer's "own" MIME type (see `own_mime_type`), which is not
    # necessarily the first entry in `mime_types`.
    native_mime_type: ClassVar[str | None] = None

    # The base set of features is empty. Subclasses MUST override this.
    features: ClassVar[set[ImporterFeature]] = set()

    #: What the import divides the file into. An importer offers only the
    #: choices it can honour, most specific first; the first one is the
    #: default. `LAYERS` means the file's own layers, which the importer
    #: reports through `ImportManifest.layers`.
    layer_sources: ClassVar[tuple[LayerSource, ...]] = (LayerSource.FLAT,)

    def __init__(self, data: bytes, source_file: Path | None = None):
        """
        The constructor that all subclasses must implement.
        """
        self.raw_data = data
        self.source_file = source_file or Path("Untitled")
        self._warnings: list[str] = []
        self._errors: list[str] = []
        self._vectorization_spec: VectorizationSpec | None = None
        #: The geometry each source layer holds, filled in by ``parse()``.
        #: ``vectorize_layers`` reads it to split, filter and flatten.
        self._geometries_by_layer: dict[str | None, Geometry] = {}

    def add_warning(self, message: str) -> None:
        """Records a warning message to be displayed to the user."""
        self._warnings.append(message)

    def add_error(self, message: str) -> None:
        """Records an error message to be displayed to the user."""
        self._errors.append(message)

    def _repair_outlines(
        self,
        vec_result,
        spec,
        parse_result,
    ) -> None:
        """Joins fragmented outlines, when the user asked for it.

        Repair is a property of the geometry rather than of a format, so
        it happens here instead of in each importer. The tolerance is in
        millimetres, which is what the user thinks in and what the dialog
        shows; the geometry is still in native units at this point.
        """
        if not isinstance(spec, PassthroughSpec):
            return
        if not spec.repair_outlines:
            return
        native_to_mm = parse_result.native_unit_to_mm
        if not native_to_mm:
            return
        for layer_id, geometry in vec_result.geometries_by_layer.items():
            if geometry is None or geometry.is_empty():
                continue
            repaired = self._repair_geometry(
                geometry, spec.repair_tolerance_mm, native_to_mm
            )
            vec_result.geometries_by_layer[layer_id] = repaired

    def _repair_geometry(
        self,
        geometry,
        tolerance_mm: float | None,
        native_to_mm: float,
    ):
        """Joins and closes fragmented outlines in one geometry."""
        if tolerance_mm is None:
            tolerance_mm = self._adaptive_repair_tolerance_mm(
                geometry, native_to_mm
            )
        native = tolerance_mm / native_to_mm
        repaired, report = geometry.repair_outlines(native)
        if report.joins or report.closed or report.duplicates_removed:
            self.add_warning(
                _(
                    "Repaired {joins} gap(s), closed {closed} outline(s) "
                    "and removed {duplicates} duplicate(s)."
                ).format(
                    joins=report.joins,
                    closed=report.closed,
                    duplicates=report.duplicates_removed,
                )
            )
        if report.open_remaining:
            self.add_warning(
                _(
                    "{count} outline(s) are still open after repair; "
                    "raising the tolerance may close them."
                ).format(count=report.open_remaining)
            )
        return repaired

    @staticmethod
    def _adaptive_repair_tolerance_mm(geometry, native_to_mm: float) -> float:
        """A tolerance that suits the drawing's own size.

        A fixed default would be too small for a large panel and too
        large for a tiny engraving. Scaling with the diagonal keeps the
        repair proportional to the work.
        """
        min_x, min_y, max_x, max_y = geometry.rect()
        diagonal = math.hypot(max_x - min_x, max_y - min_y) * native_to_mm
        return max(0.05, diagonal / 5000.0)

    @abstractmethod
    def scan(self) -> ImportManifest:
        """
        Phase 1: Lightweight file scan.

        Extracts metadata and structural information without full processing.
        This method should be fast and avoid heavy computation like pixel
        processing or full geometry conversion.

        Coordinate System:
        ------------------
        natural_size_mm in returned ImportManifest should be in World
        Coordinates (mm, Y-Up) representing the document's physical size.

        Error Handling:
        ---------------
        This method COLLECTS errors via add_error() and add_warning().
        It must NEVER raise exceptions for expected error conditions.
        Errors are included in the returned ImportManifest.
        The presence of errors does not prevent returning a result.

        Returns:
            ImportManifest describing the file's contents, including layers,
            natural size, and any warnings/errors encountered.
        """
        raise NotImplementedError

    @abstractmethod
    def parse(self) -> ParsingResult | None:
        """
        Phase 2: Parse raw data into geometric facts.

        Extracts geometric information from the file including bounds,
        coordinate system details, and layer information.

        Coordinate System:
        ------------------
        Returned ParsingResult must have:
        - document_bounds: Native Coordinates (file-specific units)
        - is_y_down: True for Y-Down (SVG, images), False for Y-Up (DXF)
        - native_unit_to_mm: Conversion factor to millimeters
        - world_frame_of_reference: World Coordinates (mm, Y-Up)
        - layers: List of LayerGeometry with content_bounds in Native Coords

        Frame of Reference:
        ------------------
        - document_bounds are absolute in the document's native coordinate
            space
        - For Y-Down formats: origin at top-left
        - For Y-Up formats: origin at bottom-left
        - untrimmed_document_bounds provides reference for Y-inversion

        Error Handling:
        ---------------
        This method COLLECTS errors via add_error() and add_warning().
        It must NEVER raise exceptions for expected error conditions.
        Errors are stored in self._errors and self._warnings lists.
        The presence of errors does not prevent returning a result.

        Returns:
            ParsingResult containing geometric facts about the file,
            or None if parsing fails completely.
        """
        raise NotImplementedError

    @abstractmethod
    def vectorize(
        self, parse_result: ParsingResult, spec: VectorizationSpec
    ) -> VectorizationResult:
        """
        Phase 3: Convert parsed data to vector geometry.

        Converts the parsed data into vector Geometry objects according to the
        VectorizationSpec.

        Coordinate System:
        ------------------
        Returned VectorizationResult geometries_by_layer must be in Native
        Coordinates (file-specific units) as specified in parse_result.
        The NormalizationEngine will handle conversion to World Coordinates.

        Args:
            parse_result: The ParsingResult from the parse() method.
                         Contains coordinate system metadata (is_y_down,
                         native_unit_to_mm, etc.).
            spec: The VectorizationSpec describing how to vectorize.
                  Either PassthroughSpec (direct vector) or TraceSpec
                  (bitmap tracing).

        Returns:
            VectorizationResult containing the vectorized geometry per layer.
            The source_parse_result must reference the input parse_result.

        Error Handling:
        ---------------
        This method MAY raise exceptions for unexpected conditions.
        It should assume valid input from earlier phases.
        Errors can also be collected via add_error() for reporting.
        """
        raise NotImplementedError

    def vectorize_layers(
        self,
        parse_result: ParsingResult,
        spec: VectorizationSpec,
    ) -> VectorizationResult:
        """Vectorize by splitting and flattening the layers.

        Many vector formats arrive as one geometry per layer, and the
        user's spec says what to do with them: keep the layers apart or
        merge them, and project the rest onto Z=0. That is the same work
        whatever the format, so it lives here rather than in each
        importer.

        Which layers are imported is a choice about the document rather
        than about the vectors, so it is not read here: the pipeline
        narrows the result afterwards, in ``_apply_layer_selection``.
        """
        split_layers = False
        if isinstance(spec, PassthroughSpec):
            split_layers = spec.layer_source is not LayerSource.FLAT

        final_geometries: dict[str | None, Geometry]
        if split_layers:
            final_geometries = self._geometries_by_layer
        else:
            merged_geo = Geometry()
            for geo in self._geometries_by_layer.values():
                merged_geo.extend(geo)
            final_geometries = {None: merged_geo}

        if isinstance(spec, PassthroughSpec) and spec.flatten_z:
            final_geometries = {
                layer_id: self._flatten_z(geo)
                for layer_id, geo in final_geometries.items()
            }

        return VectorizationResult(
            geometries_by_layer=final_geometries,
            source_parse_result=parse_result,
        )

    def _apply_layer_selection(
        self,
        vec_result: VectorizationResult,
        active_layer_ids: list[str] | None,
    ) -> VectorizationResult:
        """Narrows a vectorized result to the layers that are imported.

        Hiding a layer narrows the content, so the frame the preview and
        the layout engine share has to narrow with it. Otherwise the
        background keeps the full frame and the vectors drift. Geometry
        that belongs to no layer cannot be switched off, so it stays.
        """
        if not active_layer_ids:
            return vec_result
        active = set(active_layer_ids)
        geometries = {
            layer_id: geometry
            for layer_id, geometry in vec_result.geometries_by_layer.items()
            if layer_id is None or layer_id in active
        }
        vec_result.geometries_by_layer = geometries
        vec_result.nodes = _prune_to_layers(
            vec_result.nodes, vec_result.layer_node_ids, active
        )
        union_bounds = self._calculate_geometry_union(geometries.values())
        if union_bounds:
            vec_result.source_parse_result = self._update_parse_result_bounds(
                vec_result.source_parse_result, union_bounds
            )
        return vec_result

    @staticmethod
    def _calculate_geometry_union(
        geometries: Iterable[Geometry],
    ) -> Rect | None:
        """Calculates the bounding box of a collection of geometries."""
        min_x = min_y = float("inf")
        max_x = max_y = float("-inf")
        has_content = False

        for geo in geometries:
            if not geo or geo.is_empty():
                continue
            gx1, gy1, gx2, gy2 = geo.rect()
            min_x = min(min_x, gx1)
            min_y = min(min_y, gy1)
            max_x = max(max_x, gx2)
            max_y = max(max_y, gy2)
            has_content = True

        if not has_content:
            return None

        return (min_x, min_y, max_x - min_x, max_y - min_y)

    @staticmethod
    def _update_parse_result_bounds(
        original: ParsingResult,
        new_bounds: Rect,
    ) -> ParsingResult:
        """A copy of *original* whose frame is *new_bounds*.

        The document bounds, the world frame and the background
        transform all have to agree, or the preview draws the vectors in
        one frame and the background in another.
        """
        x, y, w, h = new_bounds
        scale = original.native_unit_to_mm
        new_world_frame = (x * scale, y * scale, w * scale, h * scale)

        temp_result = replace(
            original,
            document_bounds=new_bounds,
            world_frame_of_reference=new_world_frame,
        )
        bg_item = NormalizationEngine.calculate_layout_item(
            new_bounds, temp_result
        )
        return replace(
            temp_result,
            background_world_transform=bg_item.world_matrix,
        )

    @staticmethod
    def _flatten_z(geo: Geometry) -> Geometry:
        """Returns a copy of *geo* with every point projected onto Z=0.

        Applied with raygeo's Rust-side transform, which preserves
        command types and curve control points exactly.
        """
        if geo is None or geo.is_empty():
            return geo
        flat = geo.copy()
        flat.transform(_PROJECT_ONTO_Z0)
        return flat

    @abstractmethod
    def create_source_asset(self, parse_result: ParsingResult) -> SourceAsset:
        """
        Creates a SourceAsset representing the imported file.

        The SourceAsset provides access to the original file data for
        rendering and reference purposes.

        Args:
            parse_result: The ParsingResult from the parse() method.
                         Contains document bounds and coordinate system info.

        Returns:
            A SourceAsset for the imported file. The asset should store
            raw file data and any metadata needed for rendering.

        Error Handling:
        ---------------
        This method MAY raise exceptions for unexpected conditions.
        It should assume valid input from earlier phases.
        """
        raise NotImplementedError

    @classmethod
    def own_mime_type(cls) -> str | None:
        """
        The MIME type this importer wants recorded in the project file.

        System MIME databases may map an extension to a foreign type,
        so recording whatever the system guessed for the file would
        make the asset unresolvable after a project reload. The
        importer's own MIME type is therefore recorded instead.
        """
        if cls.native_mime_type:
            return cls.native_mime_type
        if cls.mime_types:
            return cls.mime_types[0]
        return None

    def _stamp_importer_identity(self, source_asset: SourceAsset) -> None:
        source_asset.metadata["_importer_class"] = type(self).__name__
        native_mime = self.own_mime_type()
        if native_mime:
            source_asset.metadata["_importer_mime"] = native_mime

    @staticmethod
    def _render_thumbnail_from_vips(image, size: int = 256) -> bytes | None:
        if image is None:
            return None
        try:
            thumb = image.thumbnail_image(size, height=size, size="both")
            return thumb.pngsave_buffer()
        except pyvips.Error:
            return None

    @staticmethod
    def _render_thumbnail_from_renderer(
        renderer, data: bytes | None, size: int = 256
    ) -> bytes | None:
        if not data:
            return None
        try:
            image = renderer.render_base_image(data, size, size)
            if image:
                return image.pngsave_buffer()
        except Exception:
            logger.debug("Failed to render thumbnail", exc_info=True)
        return None

    def _resolve_default_spec(self) -> VectorizationSpec:
        if ImporterFeature.DIRECT_VECTOR in self.features:
            return PassthroughSpec()
        elif ImporterFeature.BITMAP_TRACING in self.features:
            return TraceSpec(threshold=1.0, auto_threshold=False)
        else:
            return PassthroughSpec()

    def _run_pipeline(
        self,
        spec: ImportSpec,
        source_asset: SourceAsset,
        parse_result: ParsingResult | None = None,
    ) -> ImportResult:
        """
        Shared phases 2–5 of the import pipeline.

        Args:
            spec: Resolved import spec (never None). The vectorization
                phase sees only its ``vectorization`` attribute; the
                selection and the document choices stay here.
            source_asset: The asset to reference in assembled items.
            parse_result: Optional pre-computed parse result.  When
                omitted (or None) parse() is called automatically.
        """
        vectorization_spec = spec.vectorization
        self._vectorization_spec = vectorization_spec

        # Phase 2: Parse (unless caller already did)
        if parse_result is None:
            parse_result = self.parse()
        if not parse_result:
            return ImportResult(
                payload=None,
                parse_result=None,
                warnings=self._warnings,
                errors=self._errors,
            )

        # Phase 3: Vectorize
        if not parse_result.layers and isinstance(
            vectorization_spec, TraceSpec
        ):
            return ImportResult(
                payload=ImportPayload(source=source_asset, items=[]),
                parse_result=parse_result,
                vectorization_result=VectorizationResult(
                    geometries_by_layer={},
                    source_parse_result=parse_result,
                ),
                warnings=self._warnings,
                errors=self._errors,
            )

        vec_result = self.vectorize(parse_result, vectorization_spec)
        vec_result = self._apply_layer_selection(
            vec_result, spec.active_layer_ids
        )
        self._repair_outlines(vec_result, vectorization_spec, parse_result)

        # Phase 4: Layout
        engine = NormalizationEngine()
        plan = engine.calculate_layout(vec_result, spec)

        if not plan:
            return ImportResult(
                payload=ImportPayload(source=source_asset, items=[]),
                parse_result=parse_result,
                vectorization_result=vec_result,
                warnings=self._warnings,
                errors=self._errors,
            )

        # Phase 5: Assemble
        assembler = ItemAssembler()
        items, workflows, source_layers = assembler.create_items(
            source_asset=source_asset,
            layout_plan=plan,
            spec=spec,
            source_name=self.source_file.stem,
            geometries=vec_result.geometries_by_layer,
            document_bounds=vec_result.source_parse_result.document_bounds,
            layers=[
                SourceLayer(
                    layer_id=layer.layer_id,
                    name=layer.name,
                    color=layer.color,
                    settings=vec_result.layer_settings.get(layer.layer_id),
                    order=index,
                )
                for index, layer in enumerate(
                    vec_result.source_parse_result.layers
                )
            ],
        )

        payload = ImportPayload(
            source_asset,
            items,
            workflows=workflows,
            source_layers=source_layers,
        )
        final_payload = self._post_process_payload(payload)

        return ImportResult(
            payload=final_payload,
            parse_result=vec_result.source_parse_result,
            vectorization_result=vec_result,
            warnings=self._warnings,
            errors=self._errors,
        )

    def get_doc_items(
        self,
        spec: ImportSpec | None = None,
    ) -> ImportResult | None:
        """
        Template method that orchestrates the full five-phase import pipeline.

        This method coordinates the complete import process:
        1. Parse (Phase 2)
        2. Create Source Asset
        3. Vectorize (Phase 3)
        4. Layout (Phase 4)
        5. Assemble (Phase 5)

        Coordinate System:
        ------------------
        The returned ImportResult contains:
        - payload: DocItems in World Coordinates (mm, Y-Up)
        - parse_result: Native and World Coordinates
        - vectorization_result: Native Coordinates

        Args:
            spec: Optional ImportSpec. If None, the import is performed
                  with the importer's default vectorization (PassthroughSpec
                  for direct vector, TraceSpec for bitmap tracing) and no
                  document-level choices.

        Returns:
            ImportResult containing the final payload and all intermediate
            results. May contain partial results and errors if some phases
            failed. Returns None only in exceptional cases.

        Error Handling:
        ---------------
        This method collects errors from all phases and returns them in the
        ImportResult. It handles failures gracefully, returning partial
        results where possible.
        """
        import_spec = spec or ImportSpec(self._resolve_default_spec())
        self._vectorization_spec = import_spec.vectorization

        # Phase 2: Parse (once, reused below)
        parse_result = self.parse()
        if not parse_result:
            return ImportResult(
                payload=None,
                parse_result=None,
                warnings=self._warnings,
                errors=self._errors,
            )

        # Phase 2b: Create Source Asset
        source_asset = self.create_source_asset(parse_result)
        self._stamp_importer_identity(source_asset)

        return self._run_pipeline(import_spec, source_asset, parse_result)

    def _post_process_payload(self, payload: ImportPayload) -> ImportPayload:
        """
        An optional hook for subclasses to modify the final payload after
        assembly. This is useful for importers that need to add extra data
        or links, like the SketchImporter.
        """
        return payload

    def get_doc_items_for_reimport(
        self,
        existing_source_asset: SourceAsset,
        spec: ImportSpec,
    ) -> ImportResult | None:
        """
        Re-run the import pipeline using an existing SourceAsset.

        Skips source-asset creation (Phase 2b) and reuses the existing
        SourceAsset so the UID stays stable.  The new segments will
        reference the same asset UID.

        A reimport replaces parts in place and never contributes a
        workflow, so the spec's run order is not part of it.
        """
        return self._run_pipeline(
            replace(spec, run_order=None),
            existing_source_asset,
        )


def _prune_to_layers(
    nodes: list[ShapeGroup | Shape],
    layer_node_ids: dict[str | None, list[str]],
    active: set[str],
) -> list[ShapeGroup | Shape]:
    """The nodes the given layers still cover.

    A node a deselected layer was the only cover of is dropped, and a
    group when nothing inside it is left. The tree is otherwise
    untouched, so deselecting a layer removes geometry without
    regrouping anything. A node no layer names is kept: it belongs to
    the import rather than to a layer that can be switched off.
    """
    layers_of: dict[str, set[str | None]] = {}
    for layer_id, node_ids in layer_node_ids.items():
        for node_id in node_ids:
            layers_of.setdefault(node_id, set()).add(layer_id)
    pruned: list[ShapeGroup | Shape] = []
    for node in nodes:
        visible = _prune_node(node, active, layers_of)
        if visible is not None:
            pruned.append(visible)
    return pruned


def _prune_node(
    node: ShapeGroup | Shape,
    active: set[str],
    layers_of: dict[str, set[str | None]],
) -> ShapeGroup | Shape | None:
    """One node, kept only where an active layer covers it."""
    node_id = node.shape_id if isinstance(node, Shape) else node.group_id
    covering = layers_of.get(node_id)
    if covering and all(
        layer_id is not None and layer_id not in active
        for layer_id in covering
    ):
        return None
    if isinstance(node, Shape):
        return node
    if not node.children:
        # A group that draws nothing is still a group the file states,
        # so it is kept rather than pruned as if its content were hidden.
        return node
    children = [
        kept
        for child in node.children
        if (kept := _prune_node(child, active, layers_of)) is not None
    ]
    if not children:
        return None
    if len(children) == len(node.children):
        return node
    return ShapeGroup(
        group_id=node.group_id, name=node.name, children=children
    )
