from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from raygeo.geo import Geometry, Matrix
from raygeo.geo.types import Rect
from raygeo.sketch.document import FillStyle

from ..core.color import ColorRGBA

if TYPE_CHECKING:
    from ..core.asset import IAsset
    from ..core.item import DocItem
    from ..core.source_asset import SourceAsset
    from ..core.workpiece import WorkPiece

#: The layer a format uses when the file itself names none. It holds the
#: whole file, so a reader that finds no layers still has one to report.
DEFAULT_LAYER_ID = "__default__"


@dataclass
class FillRenderData:
    """Data needed to render a fill region."""

    geometry: Geometry
    style: FillStyle
    color: ColorRGBA
    gradient_stops: list[tuple[float, ColorRGBA]] | None = None
    gradient_angle: float = 0.0


@dataclass
class LayerInfo:
    """
    A lightweight descriptor for a single layer discovered in a file scan.

    This class is part of Phase 1 (Scan) of the import pipeline. It provides
    metadata about layers without requiring full parsing of the file content.

    Attributes:
        id: Unique identifier for the layer within the file.
        name: Human-readable name for the layer.
        color: Optional RGB color tuple (0-1 range) for display purposes.
        default_active: Whether this layer should be active by default.
        feature_count: Optional count of geometric features in this layer.
    """

    id: str
    name: str
    color: tuple[float, float, float] | None = None
    default_active: bool = True
    feature_count: int | None = None


@dataclass
class ImportManifest:
    """
    The result of Phase 1 (Scan) of the import pipeline.

    Describes the file's contents and structure without performing a full
    import. This is used for UI previews and layer selection dialogs.

    Coordinate System:
    ------------------
    natural_size_mm: Physical dimensions in millimeters (mm, Y-Up).
                    This represents the natural size of the document as
                    defined by the source format.

    Attributes:
        layers: List of LayerInfo objects describing each layer.
        natural_size_mm: Optional (width, height) in mm for the document.
        title: Optional title or name of the document.
        warnings: List of non-critical warnings discovered during scan.
        errors: List of errors discovered during scan.
        has_z_variation: True when the file's geometry does not lie in a
            single Z plane. Offered by importers that can flatten those
            Z values into the Z=0 plane during import.

    Error Handling:
    ---------------
    Scan errors are collected here but do not prevent the scan from
    returning. The presence of errors indicates the file may have issues
    but some information was still extracted.
    """

    layers: list[LayerInfo] = field(default_factory=list)
    color_layers: list[LayerInfo] = field(default_factory=list)
    natural_size_mm: tuple[float, float] | None = None
    title: str | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    is_unitless: bool = False
    has_z_variation: bool = False


@dataclass
class LayerGeometry:
    """
    Describes the geometric properties of a specific layer within a parsed
    file.

    Coordinate System:
    ------------------
    All coordinates are in the file's Native Coordinate System:
    - For SVG: user units as defined by the viewBox
    - For DXF: drawing units
    - For images: pixels
    Y-axis orientation depends on source format (see ParsingResult.is_y_down)

    Frame of Reference:
    ------------------
    content_bounds are absolute coordinates within the document's native
    coordinate space. They represent the tight bounding box of all content
    on this layer.

    Attributes:
        layer_id: Unique identifier for this layer.
        name: Human-readable name for this layer.
        content_bounds: Tight bounding box (x, y, width, height) in Native
                        Coordinates. For raster images, this is the non-
                        transparent pixel area. For vector files, this is
                        the geometric bounding box.
        color: Optional hex color string (e.g. "#ff0000") associated with
               this layer. Used by color-based layer sources.
    """

    layer_id: str
    name: str
    content_bounds: Rect
    color: str | None = None


@dataclass
class ParsingResult:
    """
    The result of Phase 2 (Parse) of the import pipeline.

    Contains pure geometric facts about the file without any layout decisions.

    Coordinate System:
    ------------------
    document_bounds: Native Coordinates (file-specific units)
    - For SVG: user units as defined by the viewBox
    - For DXF: drawing units
    - For images: pixels
    Y-axis orientation is specified by is_y_down flag.

    world_frame_of_reference: World Coordinates (mm, Y-Up)
    - Physical world coordinates in millimeters
    - Y-axis points UP (Y-Up convention)
    - Origin (0,0) is at the bottom-left
    - Used as stable reference for UI previews

    Frame of Reference:
    ------------------
    - document_bounds are absolute within the document's native space
    - untrimmed_document_bounds provides reference for Y-inversion
    - world_frame_of_reference provides the stable world coordinate frame

    Attributes:
        document_bounds: Total canvas/page size (x, y, width, height) in
                         Native Coordinates. For trimmed files, this is the
                         trimmed viewbox. All coordinates are absolute.
        native_unit_to_mm: Multiplier to convert Native units to mm.
                           e.g., for 96 DPI SVG, this is 25.4 / 96.
        is_y_down: True if native Y points down (SVG, images), False if Y
                   points up (DXF).
        layers: List of LayerGeometry describing each layer's geometry.
        world_frame_of_reference: Authoritative frame (x, y, w, h) in World
                                  Coordinates (mm, Y-Up) encompassing the
                                  entire import operation.
        background_world_transform: Matrix for positioning background image
                                    within world_frame_of_reference.
        untrimmed_document_bounds: Optional bounds of original untrimmed
                                    page. Used as reference for positioning
                                    trimmed content.
        geometry_is_relative_to_bounds: True if geometry is relative to
                                         content_bounds origin (trimmed
                                         SVGs). False if in global native
                                         coords (DXF).
        is_cropped_to_content: True if document_bounds represent a cropped-to-
                               content view and workpiece should be sized to
                               these bounds, not untrimmed bounds.

    Error Handling:
    ---------------
    This structure represents parsing results. Errors during parsing are
    collected by the Importer and returned in ImportResult, not here.
    """

    document_bounds: Rect
    native_unit_to_mm: float
    is_y_down: bool
    layers: list[LayerGeometry]
    world_frame_of_reference: Rect
    background_world_transform: Matrix
    untrimmed_document_bounds: Rect | None = None
    geometry_is_relative_to_bounds: bool = False
    is_cropped_to_content: bool = False


@dataclass
class Shape:
    """One shape of the source file: a leaf of the import tree.

    A shape becomes a WorkPiece. It carries no layer of its own: which
    layers cover it is said by those layers, through
    ``VectorizationResult.layer_node_ids``, which lists the nodes each
    layer covers. Pointing the reference this way is what lets one node
    be covered by several layers.

    Attributes:
        shape_id: Identifier of this shape in the file.
        geometry: The shape's geometry in Native Coordinates.
        name: Human-readable name for the resulting WorkPiece, when the
              file gives the shape one.
    """

    shape_id: str
    geometry: Geometry
    name: str | None = None


@dataclass
class ShapeGroup:
    """One group of the source file, with the nodes inside it.

    This is the file's own nesting, kept as it is: a group holds the
    shapes it draws and the groups inside it, in file order. It becomes
    one Group in the document, and its children become that Group's
    children, so nothing here is split or regrouped on the way.

    A group has no layer of its own. A layer says what it covers by
    referring to the nodes it covers, so several layers can cover one
    group, and a layer can cover a group together with some of its
    children.

    Attributes:
        group_id: Identifier of this group in the file.
        name: Human-readable name for the resulting Group.
        children: The shapes and groups inside this one, in file order.
    """

    group_id: str
    name: str
    children: list["ShapeGroup | Shape"] = field(default_factory=list)


@dataclass
class VectorizationResult:
    """
    The result of Phase 3 (Vectorize) of the import pipeline.

    Contains the final vector geometry that will be used for layout and
    assembly.

    Coordinate System:
    ------------------
    geometries_by_layer: Vector geometry in Native Coordinates
    - The geometry is still in the file's native coordinate system
    - It will be normalized by the NormalizationEngine during layout
    - Y-axis orientation matches the source format

    Frame of Reference:
    ------------------
    - Geometry coordinates are absolute within the document's native space
    - source_parse_result provides the context for coordinate transformations

    Attributes:
        geometries_by_layer: Final vector geometry for each layer. Keys are
                             layer IDs (None for single-layer content).
                             This is every layer's geometry, groups
                             included, and it is what renders the
                             preview.
        source_parse_result: Reference to original ParsingResult for context
                             (e.g., page bounds, coordinate system info).
        fills_by_layer: Optional fill geometry per layer, primarily used by
                        the Sketch importer.
        layer_settings: Per-layer settings (e.g. power, speed) produced by
                        the importer during vectorization. Layer IDs match
                        keys in geometries_by_layer.
        nodes: The file's structure as a tree, in file order. A group
               holds its shapes and its nested groups. Empty when the
               importer reports no structure, in which case assembly
               uses geometries_by_layer as before.
        layer_node_ids: The nodes each layer covers, by node id. This is
                        the layer-to-node reference: the layer says what
                        it covers, so a group can be covered by several
                        layers. A node id that is not listed here belongs
                        to no layer and is only laid out when the layers
                        are flattened.
        standalone_by_layer: The geometry a layer holds outside every
                             node. None when the importer reports no
                             structure, in which case assembly uses
                             geometries_by_layer as before.

    Error Handling:
    ---------------
    This structure represents vectorization results. Errors during
    vectorization are collected by the Importer and returned in ImportResult.
    """

    geometries_by_layer: dict[str | None, Geometry]
    source_parse_result: ParsingResult
    fills_by_layer: dict[str | None, list[FillRenderData]] = field(
        default_factory=dict
    )
    layer_settings: dict[str | None, dict[str, Any]] = field(
        default_factory=dict
    )
    nodes: list["ShapeGroup | Shape"] = field(default_factory=list)
    layer_node_ids: dict[str | None, list[str]] = field(default_factory=dict)
    standalone_by_layer: dict[str | None, Geometry] | None = None


@dataclass
class LayoutItem:
    """
    A single instruction for Phase 5 (Assemble).

    Represents one resulting WorkPiece configuration as calculated by the
    NormalizationEngine.

    Coordinate System:
    ------------------
    world_matrix: Transforms from Normalized (0-1, Y-Up) to World (mm, Y-Up)
    - Input: Unit square coordinates (0,0) to (1,1), Y-Up
    - Output: Physical world coordinates in millimeters, Y-Up
    - Origin (0,0) is at the bottom-left of the workpiece

    normalization_matrix: Transforms from Native to Normalized (0-1, Y-Up)
    - Input: Native Coordinates (file-specific)
    - Output: Unit square coordinates (0,1), Y-Up
    - Handles Y-axis inversion for Y-Down sources

    crop_window: Native Coordinates (file-specific units)
    - Absolute coordinates within the original document
    - Used to specify which portion of the source to use

    Frame of Reference:
    ------------------
    - crop_window is absolute in the document's native coordinate space
    - world_matrix positions the workpiece in the world coordinate system
    - normalization_matrix handles the coordinate system conversion

    Attributes:
        color: Optional hex color string (e.g. "#ff0000") for the resulting
               document layer.
        world_matrix: Matrix transforming normalized (0-1) geometry to final
                      World position/scale (mm, Y-Up).
        normalization_matrix: Matrix transforming Native Coordinates to Unit
                             Square (0-1, Y-Up).
        crop_window: Subset of original file (x, y, w, h) in Native Coords.
                     Used for cropping images or limiting vector scope.
        node_id: Identifier of the group or shape this item stands for,
                 or None for an item the importer produced outside the
                 tree (a flattened layer, for instance).
        node_name: Human-readable name of the node, when this item
                   stands for a named node such as a group.
        geometry: Explicit geometry for this item, or None to resolve it
                  from the item's place in the file.
        children: The items inside this one. A group holds its parts and
                  the groups inside it; a shape has none. Nesting is
                  carried as containment, so nothing downstream has to
                  rebuild it from ids.
        as_group: True when this item stands for a group even though its
                  children have been merged into it, which is what
                  flattening does. The item becomes a Group holding one
                  part rather than a bare part.
        layer_ids: Every source layer that covers this node. This is a
                   placement fact, not a property of the node: the layers
                   point at the node through
                   ``VectorizationResult.layer_node_ids``, and this is
                   that relation resolved for this item so the document
                   stage can build one step per layer over it. A part can
                   be covered by several layers; a group is covered by
                   whatever its content is covered by.
    """

    world_matrix: Matrix
    normalization_matrix: Matrix
    crop_window: Rect
    settings: dict[str, Any] | None = None
    color: str | None = None
    node_id: str | None = None
    node_name: str | None = None
    geometry: Geometry | None = None
    children: list["LayoutItem"] = field(default_factory=list)
    as_group: bool = False
    layer_ids: list[str | None] = field(default_factory=list)


@dataclass
class SourceLayer:
    """What an import knows about one source-file layer.

    This is the input the assembler needs to build a layer's
    ``SourceLayerInfo``: its place in the file's layer order, its name,
    and the settings the file gives it. Keeping them together means the
    assembler takes one argument per layer rather than three parallel
    lists that have to stay in step.

    Attributes:
        layer_id: The source file's layer identifier.
        name: Human-readable layer name.
        color: The layer color, if the source defines one.
        settings: Importer settings dict for the layer, if any.
        order: The layer's position in the file, for assigning colors.
    """

    layer_id: str | None
    name: str | None = None
    color: str | None = None
    settings: dict[str, Any] | None = None
    order: int = 0


@dataclass
class SourceLayerInfo:
    """One source-file layer, and the parts it covers.

    This is the layer-to-node reference carried into the document stage:
    the layer says which parts it covers, so a part can be covered by
    several layers and a layer can cover parts from several groups. The
    document stage builds a step per layer over the parts listed here,
    which is why a part does not need a single owning layer of its own.

    Attributes:
        layer_id: The source file's layer identifier.
        name: Human-readable layer name.
        color: The layer color, if the source defines one.
        settings: Importer settings dict for the layer, if any.
        target_uids: The imported targets this layer covers. A target is a
                     WorkPiece or a Group, so a layer can cover a whole
                     group and the document stage targets that group
                     rather than every part inside it.
        workpieces: The parts on this layer, in import order. An import
                    that derives a workflow needs the parts themselves,
                    not only their uids.
    """

    layer_id: str | None
    name: str
    color: str | None = None
    settings: dict[str, Any] | None = None
    target_uids: list[str] = field(default_factory=list)
    workpieces: list["WorkPiece"] = field(default_factory=list)


@dataclass
class ImportPayload:
    """
    A container for the complete result of Phase 5 (Assemble).

    This is the final output of the import pipeline, containing a
    self-contained package ready for integration into a document.

    Coordinate System:
    ------------------
    All DocItems in this payload are already positioned in World
    Coordinates (mm, Y-Up) with their transformation matrices applied.

    Attributes:
        source: The SourceAsset representing the imported file.
        items: List of DocItems (WorkPieces) ready for insertion.
        assets: Optional list of IAsset objects (e.g., Sketches) for special
                importers that need to create reusable asset definitions.
        source_layers: Metadata of the source layers the items belong
                to, in import order. Empty for merged imports.

    Error Handling:
    ---------------
    This structure represents successful import results. Errors during
    import are handled in ImportResult, not here.
    """

    source: "SourceAsset"
    items: list["DocItem"]
    assets: list["IAsset"] = field(default_factory=list)
    source_layers: list["SourceLayerInfo"] = field(default_factory=list)


@dataclass
class ImportResult:
    """
    The complete result of the five-phase import pipeline.

    Contains both the final payload and intermediate results for contextual
    use (like previews).

    Coordinate System:
    ------------------
    - payload: Contains DocItems in World Coordinates (mm, Y-Up)
    - parse_result: Contains Native Coordinates and World Coordinates
    - vectorization_result: Contains Native Coordinates

    Frame of Reference:
    ------------------
    - Each result maintains its own coordinate system as documented in
      the respective class docstrings
    - The world_frame_of_reference in parse_result provides the stable
      world coordinate frame for UI purposes

    Attributes:
        payload: Optional ImportPayload containing the final DocItems.
                 May be None if import failed completely.
        parse_result: Optional ParsingResult with geometric facts.
                      May be None if parsing failed.
        vectorization_result: Optional VectorizationResult with vector
                              geometry. May be None if vectorization was
                              not performed or failed.
        warnings: List of non-critical warnings collected during import.
                  These do not prevent the import from returning results.
        errors: List of errors collected during import. The presence of
                errors indicates the import may have partial or no results.

    Error Handling:
    ---------------
    This is the primary container for error reporting. Warnings indicate
    non-critical issues that were handled. Errors indicate problems that
    may have prevented complete import. The presence of errors does not
    necessarily mean the import failed completely - partial results may
    still be available in payload or intermediate results.
    """

    payload: ImportPayload | None
    parse_result: ParsingResult | None
    vectorization_result: VectorizationResult | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
