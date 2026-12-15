from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Generator, Iterable
from copy import deepcopy
from dataclasses import asdict, dataclass
from enum import Enum, auto
from gettext import gettext as _
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    cast,
)

import cairo
import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    import pyvips

from raygeo.geo import Geometry, Matrix, Move
from raygeo.geo.types import Point, Rect
from raygeo.ops.part import Part

from ..context import get_context
from ..shared.util.cache import LruCache
from .asset_registry import asset_type_registry
from .geometry_provider import IGeometryProvider
from .image_cache import new_image_cache
from .image_edit import ImageEditStep, apply_image_edits
from .item import (
    DocItem,
    IContentItem,
    KeepOnTopMixin,
    LockableMixin,
    VisibleMixin,
)
from .source_asset_segment import SourceAssetSegment
from .tab import Tab
from .vectorization_spec import LayerSource, PassthroughSpec, TraceSpec

if TYPE_CHECKING:
    from ..image.base_renderer import Renderer, RenderSpecification
    from ..image.structures import FillRenderData
    from .asset import IAsset
    from .source_asset import SourceAsset


logger = logging.getLogger(__name__)

CAIRO_MAX_DIMENSION = 16384


def _with_resolution(
    image: pyvips.Image, size_mm: tuple[float, float]
) -> pyvips.Image:
    """
    Tags the image with its resolution in pixels per mm, so edits with
    physical sizes (like a sharpen radius) do not depend on the render
    size.
    """
    width_mm, height_mm = size_mm
    if width_mm <= 0 or height_mm <= 0:
        return image
    return image.copy(
        xres=image.width / width_mm, yres=image.height / height_mm
    )


class RenderContext(NamedTuple):
    """Encapsulates the resources required for rendering."""

    data: bytes | Any
    original_data: bytes | None
    renderer: Renderer
    source_pixel_dims: tuple[float, float] | None
    metadata: dict[str, Any]
    boundaries: Geometry | None
    fills: list[FillRenderData] | None
    size_mm: tuple[float, float] | None = None


class AnchorMode(Enum):
    """Defines which local point a workpiece is positioned around."""

    CORNER = auto()
    """The lower-left corner of the geometry's bounding box."""
    CENTER = auto()
    """The center of the geometry's bounding box."""
    REFERENCE = auto()
    """The geometry provider's reference point, e.g. the sketch origin.

    Falls back to the center when the provider declares no reference
    point.
    """

    def label(self) -> str:
        """Return a translatable label for this anchor mode."""
        labels = {
            self.CORNER: _("Corner"),
            self.CENTER: _("Center"),
            self.REFERENCE: _("Reference point"),
        }
        return labels[self]


class WorkpieceFeatureKind(Enum):
    """The kinds of features detected in a workpiece's geometry."""

    OUTER_PATHS = "outer"
    INNER_PATHS = "inner"
    OPEN_PATHS = "open"
    FILLS = "fills"


@dataclass(frozen=True)
class WorkpieceFeature:
    """One detected feature group of a workpiece."""

    kind: WorkpieceFeatureKind
    count: int


class WorkPiece(
    DocItem, VisibleMixin, LockableMixin, KeepOnTopMixin, IContentItem
):
    """
    Represents a real-world workpiece. It is a lightweight data container,
    holding its transformation matrix and a link to its source and shape
    definition.
    """

    def __init__(
        self,
        name: str,
        source_segment: SourceAssetSegment | None = None,
    ):
        super().__init__(name=name)
        self._source_segment = source_segment
        self._boundaries_cache: Geometry | None = None
        self._fills_cache: list[FillRenderData] | None = None

        # Natural (untransformed) dimensions of the workpiece content.
        self.natural_width_mm: float = 0.0
        self.natural_height_mm: float = 0.0

        # Which local point the workpiece is positioned and resized
        # around.
        self._anchor_mode: AnchorMode = AnchorMode.CORNER
        # Position of the provider's reference point in the normalized
        # 0-1 space, updated whenever the geometry is normalized.
        self._reference_anchor: tuple[float, float] | None = None

        # An optional override for the workpiece geometry. If set, this takes
        # precedence over the source_segment's geometry. It allows for
        # non-destructive editing (like splitting) without modifying the
        # shared source segment.
        self._edited_boundaries: Geometry | None = None

        # The cache for rendered vips images. Key is (width, height).
        self._render_cache: LruCache[tuple[int, int], pyvips.Image] = (
            new_image_cache()
        )

        # The non-destructive image edit stack and the cache of rendered
        # images with that stack applied. Key is (width, height, size).
        self._image_edits: tuple[ImageEditStep, ...] = ()
        self._processed_cache: LruCache[
            tuple[int, int, tuple[float, float]], pyvips.Image
        ] = new_image_cache()

        # Transient attributes for deserialized instances in subprocesses
        self._data: bytes | None = None
        self._original_data: bytes | None = None
        self._renderer: Renderer | None = None
        self._transient_source_px_dims: tuple[float, float] | None = None

        self.geometry_provider_uid: str | None = None
        self._geometry_provider_params: dict[str, Any] = {}
        self._transient_geometry_provider: IGeometryProvider | None = None
        self._geometry_provider_connection: Any | None = None

        self._resolved_text_cache: dict = {}

        # Shifts the document's job counter for this copy, so array
        # copies show consecutive counter values.
        self._variable_offset: int = 0

        # The text values a copy captured when it was detached from the
        # document (subprocess rendering).
        self._text_values_override: dict[str, Any] | None = None

        self.source_asset_uid: str | None = None

        self._tabs: list[Tab] = []
        self._tabs_enabled: bool = True

        # Transient cache for UI view artifacts (Cairo surfaces, etc.)
        # This persists across view element destruction/creation
        # (e.g. Grouping) but is not serialized to disk.
        self._view_cache: dict[str, Any] = {}

        # Forward compatibility: store unknown attributes
        self.extra: dict[str, Any] = {}

    def depends_on_asset(self, asset: IAsset) -> bool:
        """
        Checks if this workpiece depends on the given asset, either through
        its geometry provider or its source file.
        """
        if (
            self.geometry_provider_uid
            and self.geometry_provider_uid == asset.uid
        ):
            return True
        return bool(
            self.source_segment
            and self.source_segment.source_asset_uid == asset.uid
        )

    @classmethod
    def from_geometry_provider(cls, provider: IGeometryProvider) -> WorkPiece:
        """
        Factory method to create a WorkPiece from an IGeometryProvider.

        This method generates geometry from the provider to determine
        its natural dimensions and initialize the WorkPiece's transformation
        matrix correctly before it is added to the document.
        """
        geometry = None
        fill_data = []
        min_x, min_y = 0.0, 0.0

        instance_cache: dict = {}

        try:
            geometry, fill_data = provider.get_geometry(
                resolved_text_cache=instance_cache
            )

            geometry.upgrade_to_scalable()
            for fd in fill_data:
                fd.geometry.upgrade_to_scalable()

            if not geometry.is_empty():
                min_x, min_y, max_x, max_y = geometry.rect()
                width = max(max_x - min_x, 1e-9)
                height = max(max_y - min_y, 1e-9)
            else:
                width, height = 0.0, 0.0
        except Exception as e:  # noqa: BLE001 - plugin provider boundary
            logger.warning(
                f"Failed to calculate initial geometry for provider "
                f"{provider.provider_type_name}: {e}"
            )
            width, height = 0.0, 0.0

            geometry = Geometry()
            fill_data = []

        # 2. Create the instance
        instance = cls(
            name=provider.name or provider.provider_type_name.capitalize()
        )
        instance.geometry_provider_uid = provider.uid
        instance.natural_width_mm = width
        instance.natural_height_mm = height

        # 3. Set the transformation matrix scale to match natural size.
        if width > 1e-6 and height > 1e-6:
            instance.set_size(width, height)

        # 4. Pre-populate caches to avoid immediate re-solve on first render.
        # We perform the same normalization here that the boundaries property
        # does.
        if geometry and not geometry.is_empty():
            norm_matrix = Matrix.scale(
                1.0 / width, 1.0 / height
            ) @ Matrix.translation(-min_x, -min_y)
            geometry.transform(norm_matrix)
            for fd in fill_data:
                fd.geometry.transform(norm_matrix)
            instance._reference_anchor = instance._compute_reference_anchor(
                provider, min_x, min_y, width, height
            )

        # Cache the results (even if empty) to ensure fast rendering
        instance._boundaries_cache = geometry
        instance._fills_cache = fill_data
        instance._resolved_text_cache = instance_cache

        return instance

    @staticmethod
    def _compute_reference_anchor(
        provider: IGeometryProvider,
        min_x: float,
        min_y: float,
        width: float,
        height: float,
    ) -> tuple[float, float] | None:
        """
        Maps the provider's reference point into the normalized 0-1
        space, or returns None when the provider declares none.
        """
        ref = provider.get_reference_point()
        if ref is None:
            return None
        return ((ref[0] - min_x) / width, (ref[1] - min_y) / height)

    @property
    def source_segment(self) -> SourceAssetSegment | None:
        """The source data definition for this workpiece."""
        return self._source_segment

    @source_segment.setter
    def source_segment(self, new_segment: SourceAssetSegment | None):
        """
        Sets a new source segment, clearing caches and signaling an update.
        This is the correct way to modify a workpiece's source data.
        """
        if self._source_segment != new_segment:
            self._source_segment = new_segment
            # Invalidate all cached data that depends on the source.
            self.clear_render_cache()
            # Signal that the workpiece's content has changed. This is crucial
            # for triggering the pipeline to re-process the geometry.
            self.updated.send(self)

    @property
    def image_edits(self) -> tuple[ImageEditStep, ...]:
        """The image edits applied, in order, on top of the render."""
        return self._image_edits

    @image_edits.setter
    def image_edits(self, edits: Iterable[ImageEditStep]):
        new_edits = tuple(edits)
        if new_edits == self._image_edits:
            return
        self._image_edits = new_edits
        self._processed_cache.clear()
        self.updated.send(self)

    @property
    def has_edited_boundaries(self) -> bool:
        """
        True if the shape no longer comes straight from the source, e.g.
        because the workpiece was split.
        """
        return self._edited_boundaries is not None

    @property
    def natural_size(self) -> tuple[float, float]:
        """
        Returns the natural (untransformed) size of the content in mm.
        This is the authoritative source for the workpiece's intrinsic size.
        """
        return (self.natural_width_mm, self.natural_height_mm)

    @property
    def anchor_mode(self) -> AnchorMode:
        """
        Which local point the workpiece is positioned and resized around.
        """
        return self._anchor_mode

    @anchor_mode.setter
    def anchor_mode(self, mode: AnchorMode):
        if self._anchor_mode != mode:
            self._anchor_mode = mode

    @property
    def anchor_point(self) -> tuple[float, float]:
        """
        The anchor point in the normalized 0-1 local space, derived from
        the anchor mode. Reference mode falls back to the center when the
        geometry provider declares no reference point.
        """
        if self._anchor_mode is AnchorMode.CENTER:
            return (0.5, 0.5)
        if self._anchor_mode is AnchorMode.REFERENCE:
            if self._reference_anchor is not None:
                return self._reference_anchor
            return (0.5, 0.5)
        return (0.0, 0.0)

    def get_anchor_world(self) -> Point:
        """The anchor point's current position in world space (mm)."""
        return self.get_world_transform().transform_point(self.anchor_point)

    def has_reference_point(self) -> bool:
        """True if the geometry provider declares a reference point."""
        provider = self.get_geometry_provider()
        return bool(provider and provider.get_reference_point() is not None)

    def get_local_bbox(self) -> Rect | None:
        """
        WorkPieces are geometrically defined as a unit square (0,0,1,1) that is
        scaled by their matrix.
        """
        return (0.0, 0.0, 1.0, 1.0)

    def clear_render_cache(self):
        """
        Invalidates and clears all cached renders for this workpiece.
        Should be called if the underlying data or geometry changes.
        """
        logger.debug(
            f"WP {self.uid[:8]}: Clearing all caches (render and boundaries)."
        )
        self._render_cache.clear()
        self._processed_cache.clear()
        self._boundaries_cache = None
        self._fills_cache = None

    @property
    def source(self) -> SourceAsset | None:
        """
        Convenience property to retrieve the full SourceAsset object from the
        document's central registry.
        """
        if self.doc and self.source_segment:
            return self.doc.get_source_asset_by_uid(
                self.source_segment.source_asset_uid
            )
        return None

    @property
    def original_data(self) -> bytes | None:
        """
        Retrieves the original, unmodified data from the source asset.
        """
        # Prioritize transient data for isolated/subprocess instances
        if self._original_data is not None:
            return self._original_data
        source = self.source
        return source.original_data if source else None

    @property
    def data(self) -> bytes | None:
        """
        Retrieves the appropriate source data for rendering.

        This property intelligently selects the correct data:
        1. Prioritizes transient data for isolated/subprocess instances.
        2. Prioritizes the `base_render_data` (e.g., a trimmed SVG or
           cropped PDF) if it exists, as this is what the workpiece's size
           is based on.
        3. Falls back to the `original_data` if no specific render data
           is available.
        """
        # Prioritize transient data for isolated/subprocess instances
        if self._data is not None:
            return self._data
        source = self.source
        if not source:
            return None

        # Prioritize the processed render data if it exists.
        if source.base_render_data is not None:
            return source.base_render_data

        # Fall back to the original data.
        return source.original_data

    @property
    def source_file(self) -> Path | None:
        """
        Retrieves the source file path from the linked SourceAsset.

        For workpieces with a source_segment, this retrieves the source file
        from the segment's SourceAsset. For sketches and other workpieces
        without a source_segment, this retrieves the source file from the
        directly linked SourceAsset via source_asset_uid.
        """
        source = self.source
        if source:
            return source.source_file
        if self.source_asset_uid and self.doc:
            asset = self.doc.get_source_asset_by_uid(self.source_asset_uid)
            return asset.source_file if asset else None
        return None

    @property
    def _active_renderer(self) -> Renderer | None:
        """Retrieves the renderer (internal use)."""
        if self._renderer is not None:
            return self._renderer

        # If we have a geometry provider, use its renderer.
        provider = self.get_geometry_provider()
        if provider:
            return provider.renderer

        source = self.source
        return source.renderer if source else None

    @property
    def variable_offset(self) -> int:
        """
        The copy offset applied to the document's job counter.

        A copy with offset ``n`` shows the counter value ``n`` copies
        after the current one, i.e. ``current + n * step``.
        """
        return self._variable_offset

    @variable_offset.setter
    def variable_offset(self, value: int) -> None:
        value = int(value)
        if value == self._variable_offset:
            return
        self._variable_offset = value
        self.refresh_template_values()

    def _text_values(self) -> dict[str, Any]:
        """
        Extra values available to this copy's text templates.

        The document's job counter is the only source today. A detached
        copy carries the values it was created with so subprocess
        rendering sees the same numbers.
        """
        if self._text_values_override is not None:
            return dict(self._text_values_override)
        doc = self.doc
        if doc is None:
            return {}
        return doc.job_counter.template_values(self._variable_offset)

    def refresh_template_values(self) -> None:
        """
        Regenerates the geometry after the job counter changed.

        The current scale relative to the natural size is kept, so a
        longer text grows instead of being squeezed into the old box,
        and the anchor point (see `anchor_mode`) stays where it was.
        """
        if not self.geometry_provider_uid:
            return
        provider = self.get_geometry_provider()
        if provider is None:
            return
        old_w, old_h = self.natural_width_mm, self.natural_height_mm
        size_w, size_h = self.size
        anchor_world = self.get_anchor_world()
        self.clear_render_cache()
        if self.boundaries is None:
            self.updated.send(self)
            return
        if old_w > 1e-9 and old_h > 1e-9:
            self.set_size(
                self.natural_width_mm * size_w / old_w,
                self.natural_height_mm * size_h / old_h,
                anchor=self.anchor_point,
            )
        else:
            self.set_size(
                self.natural_width_mm,
                self.natural_height_mm,
                anchor=self.anchor_point,
            )
        self._move_anchor_to(anchor_world)
        self.updated.send(self)

    def _move_anchor_to(self, anchor_world: Point) -> None:
        """
        Moves the workpiece so its anchor point lies at *anchor_world*.

        Needed after new geometry, because the anchor's normalized
        position shifts when the bounding box moves relative to it.
        """
        anchor_world_after = self.get_anchor_world()
        dx = anchor_world[0] - anchor_world_after[0]
        dy = anchor_world[1] - anchor_world_after[1]
        if abs(dx) > 1e-9 or abs(dy) > 1e-9:
            pos = self.pos
            self.pos = (pos[0] + dx, pos[1] + dy)

    @property
    def boundaries(self) -> Geometry | None:
        """
        The normalized vector geometry defining the workpiece shape.

        This `Geometry` object represents the workpiece's intrinsic shape,
        normalized to fit within a 1x1 unit reference box. This separation of
        intrinsic shape from its world transformation is crucial for
        preventing rendering and processing errors.

        If `_edited_boundaries` is set (e.g. from a split operation), it is
        returned. Otherwise, the geometry from the `source_segment` is used.

        The local coordinate space of this normalized geometry has the
        following properties:

        - **Coordinate System**: Y-up, where (0, 0) is the bottom-left corner.
        - **Reference Size**: The geometry is scaled to fit within a box
          that is 1 unit wide by 1 unit tall.
        - **Origin (0,0)**: The anchor point is the bottom-left corner of the
          geometry's bounding box.
        - **Transformation**: The vector data itself is static. All physical
          sizing, positioning, and rotation are handled by applying the
          `WorkPiece.matrix` to this normalized shape.
        """
        logger.debug("boundaries called")
        if self._edited_boundaries is not None:
            return self._edited_boundaries

        if self._boundaries_cache is not None:
            logger.debug("Cache hit: boundaries present")
            return self._boundaries_cache
        logger.debug("Cache miss: boundaries not present")

        # --- GeometryProvider-based Geometry Generation ---
        if self.geometry_provider_uid:
            provider = self.get_geometry_provider()
            if not provider:
                return None

            logger.debug(
                f"WP {self.uid[:8]}: Getting geometry with "
                f"params: {self._geometry_provider_params}"
            )
            unnormalized_geo, unnormalized_fills = provider.get_geometry(
                self._geometry_provider_params,
                text_values=self._text_values(),
                resolved_text_cache=self._resolved_text_cache,
            )

            # Upgrade all generated geometry to be fully scalable
            unnormalized_geo.upgrade_to_scalable()
            for fill_data in unnormalized_fills:
                fill_data.geometry.upgrade_to_scalable()

            # Cache the geometry even if it is empty, to prevent
            # re-solving on every render frame.
            if unnormalized_geo.is_empty():
                self._boundaries_cache = unnormalized_geo
                self._fills_cache = unnormalized_fills
                return self._boundaries_cache

            # Normalize the geometry to a 0-1 box (Y-Up) based on
            # the boundaries (strokes).
            min_x, min_y, max_x, max_y = unnormalized_geo.rect()
            width = max(max_x - min_x, 1e-9)
            height = max(max_y - min_y, 1e-9)

            # Detect natural size change and update metadata
            old_w = self.natural_width_mm
            old_h = self.natural_height_mm

            if abs(width - old_w) > 1e-5 or abs(height - old_h) > 1e-5:
                # Update natural dimensions to match the actual geometry.
                self.natural_width_mm = width
                self.natural_height_mm = height
                logger.debug(
                    f"WP {self.uid[:8]}: Natural size changed to "
                    f"{width:.2f}x{height:.2f}"
                )

            norm_matrix = Matrix.scale(
                1.0 / width, 1.0 / height
            ) @ Matrix.translation(-min_x, -min_y)

            # Apply same normalization to both strokes and fills
            unnormalized_geo.transform(norm_matrix)
            for fill_data in unnormalized_fills:
                fill_data.geometry.transform(norm_matrix)

            self._reference_anchor = self._compute_reference_anchor(
                provider, min_x, min_y, width, height
            )

            self._boundaries_cache = unnormalized_geo
            self._fills_cache = unnormalized_fills
            return self._boundaries_cache

        # --- SourceAssetSegment-based Geometry ---
        if not self.source_segment:
            logger.warning(
                f"WP {self.uid[:8]}: Cannot get boundaries, no source_segment."
            )
            return None

        # The authoritative path for vector imports
        if (
            self.source_segment.pristine_geometry
            and self.source_segment.normalization_matrix is not None
        ):
            # Path for UI rendering: normalize the pristine data
            norm_geo = self.source_segment.pristine_geometry.copy()
            norm_matrix = self.source_segment.normalization_matrix
            norm_geo.transform(norm_matrix)
            self._boundaries_cache = norm_geo
            return self._boundaries_cache

        # If there's no pristine geometry, there's nothing to show.
        logger.debug(
            f"WP {self.uid[:8]}: No pristine geometry available in segment."
        )
        return None

    @property
    def has_fills(self) -> bool:
        """Whether this part draws any fill geometry."""
        return bool(self.fills)

    @property
    def source_color(self) -> str | None:
        """The color that identified this part's layer in the source file.

        Only a color-keyed import sets one: its layers are SVG colors, so
        the segment's ``layer_id`` is the color. A part imported any
        other way reports ``None``.
        """
        segment = self.source_segment
        if segment is None:
            return None
        spec = segment.import_spec.vectorization
        if not (
            isinstance(spec, PassthroughSpec)
            and spec.layer_source == LayerSource.COLORS
        ):
            return None
        return segment.layer_id or None

    @property
    def fills(self) -> list[FillRenderData] | None:
        """
        The fill geometry data for this workpiece, if any.

        Returns a list of FillRenderData objects for geometry-provider-based
        workpieces (e.g., sketches), or None for workpieces where fills are
        not tracked (images, imported SVGs).

        Accessing this property triggers boundary computation, which also
        populates the fills cache.
        """
        _ = self.boundaries  # trigger boundary computation
        return self._fills_cache

    def detect_features(self) -> list[WorkpieceFeature]:
        """
        Returns the feature groups present in this workpiece.

        The result is intentionally a typed list so more feature kinds
        (for example CNC machining features) can be added later without
        changing consumers.
        """
        features: list[WorkpieceFeature] = []
        boundaries = self.boundaries
        if boundaries is not None and not boundaries.is_empty():
            inner, outer = boundaries.split_inner_and_outer_contours()
            closed = len(inner) + len(outer)
            contour_count = sum(
                1 for command in boundaries.data if isinstance(command, Move)
            )
            open_paths = max(0, contour_count - closed)
            if outer:
                features.append(
                    WorkpieceFeature(
                        WorkpieceFeatureKind.OUTER_PATHS, len(outer)
                    )
                )
            if inner:
                features.append(
                    WorkpieceFeature(
                        WorkpieceFeatureKind.INNER_PATHS, len(inner)
                    )
                )
            if open_paths:
                features.append(
                    WorkpieceFeature(
                        WorkpieceFeatureKind.OPEN_PATHS, open_paths
                    )
                )
        fills = self.fills
        if fills:
            features.append(
                WorkpieceFeature(WorkpieceFeatureKind.FILLS, len(fills))
            )
        return features

    @property
    def world_space_boundaries(self) -> Geometry | None:
        """
        The geometry scaled to world-space dimensions (millimeters).

        This transforms the normalized `boundaries` geometry back to
        actual physical dimensions using natural_width_mm and
        natural_height_mm.

        Returns None if boundaries is None or empty.
        """
        geo = self.boundaries
        if geo is None or geo.is_empty():
            return None
        scaled = geo.copy()
        w = self.natural_width_mm or 1.0
        h = self.natural_height_mm or 1.0
        scale_matrix = Matrix.scale(w, h)
        scaled.transform(scale_matrix)
        return scaled

    def to_part(self) -> Part | None:
        """
        Create a :class:`raygeo.Part` from this workpiece's geometry and size.

        The resulting ``Part`` carries the workpiece's vector geometry scaled
        to physical millimetre dimensions, ready for use with any raygeo
        assembler (``profile_inner_part``, ``Workplan.from_part``, …).

        Disjoint pockets in the geometry are exposed as separate faces via
        ``Part.from_geometry_multi_face``; a single-contour workpiece yields
        the single default face ``""``.

        Returns ``None`` if the workpiece has no boundaries.
        """
        boundaries = self.boundaries
        if boundaries is None or boundaries.is_empty():
            return None
        w, h = self.size
        geo = boundaries.copy()
        if w > 0 and h > 0:
            geo.transform(Matrix.scale(w, h))
        return Part.from_geometry_multi_face(geometry=geo, size_mm=(w, h))

    @property
    def _boundaries_y_down(self) -> Geometry | None:
        """
        Internal helper to get the Y-DOWN normalized geometry for use in
        image masking, which operates in a Y-down pixel space.
        """
        # This property *always* derives the Y-down geometry from the
        # canonical Y-up `boundaries` property.
        y_up_geo = self.boundaries
        if not y_up_geo:
            return None

        y_down_geo = y_up_geo.copy()
        # Flip Y-up (0,0 at bottom) to Y-down (0,0 at top) in a 0-1 box
        flip_matrix = Matrix.translation(0, 1) @ Matrix.scale(1, -1)
        y_down_geo.transform(flip_matrix)
        return y_down_geo

    @property
    def tabs(self) -> list[Tab]:
        """The list of Tab objects for this workpiece."""
        return self._tabs

    @tabs.setter
    def tabs(self, new_tabs: list[Tab]):
        if self._tabs != new_tabs:
            self._tabs = new_tabs
            self.updated.send(self)

    @property
    def tabs_enabled(self) -> bool:
        return self._tabs_enabled

    @tabs_enabled.setter
    def tabs_enabled(self, new_value: bool):
        if self._tabs_enabled != new_value:
            self._tabs_enabled = new_value
            self.updated.send(self)

    def in_world(self) -> WorkPiece:
        """
        Returns a new, unparented WorkPiece instance whose local
        transformation matrix is the world transformation matrix of this one.
        This effectively "bakes" the parent transformations into the object,
        making it suitable for serialization or use in contexts without a
        document hierarchy. It also hydrates the instance with the necessary
        data for rendering in isolated environments like subprocesses.
        """
        # Create a new instance to avoid side effects with signals,
        # parents, etc.
        world_wp = WorkPiece(self.name, deepcopy(self.source_segment))
        world_wp.uid = self.uid
        world_wp.matrix = self.get_world_transform()
        world_wp.tabs = deepcopy(self.tabs)
        world_wp.tabs_enabled = self.tabs_enabled
        world_wp.geometry_provider_uid = self.geometry_provider_uid
        world_wp.geometry_provider_params = deepcopy(
            self._geometry_provider_params
        )
        world_wp.source_asset_uid = self.source_asset_uid
        world_wp._anchor_mode = self._anchor_mode
        world_wp._reference_anchor = self._reference_anchor
        world_wp._resolved_text_cache = dict(self._resolved_text_cache)
        world_wp._variable_offset = self._variable_offset
        world_wp._text_values_override = self._text_values()

        world_wp._image_edits = self._image_edits

        # Ensure any edited boundaries are carried over.
        if self._edited_boundaries is not None:
            world_wp._edited_boundaries = self._edited_boundaries.copy()

        # Hydrate with data and renderer for use in isolated contexts
        # like subprocesses where the document link is lost.
        source = self.source
        if source:
            world_wp._data = self.data
            world_wp._original_data = self.original_data
            world_wp._renderer = source.renderer
            if source.width_px is not None and source.height_px is not None:
                world_wp._transient_source_px_dims = (
                    source.width_px,
                    source.height_px,
                )

        # Hydrate the transient geometry provider if it exists
        if self.geometry_provider_uid and self.doc:
            provider = self.doc.get_asset_by_uid(self.geometry_provider_uid)
            if provider:
                provider_dict = provider.to_dict()
                provider_type = provider_dict.get("type")
                if provider_type:
                    provider_cls = asset_type_registry.get(provider_type)
                    if provider_cls:
                        hydrated = provider_cls.from_dict(provider_dict)
                        if isinstance(hydrated, IGeometryProvider):
                            world_wp._transient_geometry_provider = hydrated

        return world_wp

    def get_geometry_provider(self) -> IGeometryProvider | None:
        """
        Retrieves the geometry provider for this workpiece, if applicable.
        Prioritizes the transient provider (subprocesses), then checks
        the document registry.
        Returns None if the provider is missing or is an UnknownAsset.
        """
        if self._transient_geometry_provider:
            return self._transient_geometry_provider
        if self.geometry_provider_uid and self.doc:
            provider = self.doc.get_asset_by_uid(self.geometry_provider_uid)
            if not isinstance(provider, IGeometryProvider):
                return None
            if provider and self._geometry_provider_connection is None:
                self._subscribe_to_geometry_provider(provider)
            return provider
        return None

    def _subscribe_to_geometry_provider(
        self, provider: IGeometryProvider
    ) -> None:
        """
        Subscribe to geometry provider updates.
        When the provider changes, we clear caches and emit updated.
        """
        self._geometry_provider_connection = provider.updated.connect(
            self._on_geometry_provider_updated
        )

    def _on_geometry_provider_updated(self, sender, **kwargs) -> None:
        """Handler for when the geometry provider changes."""
        self.clear_render_cache()
        self._boundaries_cache = None
        self._fills_cache = None
        self._resolved_text_cache = {}
        self.updated.send(self)

    def _resolve_render_context(self) -> RenderContext | None:
        """
        Resolves the data, renderer, and metadata needed for rendering.
        Unifies logic for transient (subprocess) vs. managed (document) states.
        """
        # Calling self.boundaries here ensures that the geometry is computed
        # and cached, which populates both _boundaries_cache and _fills_cache.
        boundaries = self.boundaries
        fills = self._fills_cache

        # For geometry providers, the "data" is not needed, as the geometry
        # is generated by the `boundaries` property. We pass empty bytes.
        if self.geometry_provider_uid:
            provider = self.get_geometry_provider()
            renderer = provider.renderer if provider else None
            if not renderer:
                return None

            return RenderContext(
                data=b"",
                original_data=None,
                renderer=renderer,
                source_pixel_dims=None,
                metadata={"is_vector": True},
                boundaries=boundaries,
                fills=fills,
                size_mm=self.size,
            )

        # --- Fallback to standard SourceAsset logic ---

        # 1. Renderer
        renderer = self._active_renderer
        if not renderer:
            return None

        # 2. Data
        data_to_render = self.data
        if data_to_render is None:
            return None

        # 3. Source Pixel Dimensions
        source_px_dims = self._transient_source_px_dims
        if (
            not source_px_dims
            and self.source
            and (
                self.source.width_px is not None
                and self.source.height_px is not None
            )
        ):
            source_px_dims = (
                self.source.width_px,
                self.source.height_px,
            )

        # 4. Original Data (for cropping)
        original_data = self.original_data

        # 5. Metadata
        metadata = self.source.metadata if self.source else {}

        return RenderContext(
            data=data_to_render,
            original_data=original_data,
            renderer=renderer,
            source_pixel_dims=source_px_dims,
            metadata=metadata,
            boundaries=boundaries,
            fills=fills,
            size_mm=self.size,
        )

    def _process_rendered_image_from_spec(
        self,
        image: pyvips.Image,
        spec: RenderSpecification,
        target_size: tuple[int, int],
        source_px_dims: tuple[float, float] | None,
    ) -> pyvips.Image | None:
        """
        Applies post-processing based on a RenderSpecification.
        """
        from ..image import util

        processed_image = image
        target_w, target_h = target_size

        # 1. Apply Crop
        if (
            spec.crop_rect
            and self.source_segment
            and self.source_segment.crop_window_px
        ):
            # Re-calculate the crop rect based on the actual rendered image
            # dimensions to handle any rounding from the renderer.
            crop_x, crop_y, crop_w, crop_h = map(
                float, self.source_segment.crop_window_px
            )
            actual_w = processed_image.width
            actual_h = processed_image.height

            scale_x = 1.0
            scale_y = 1.0
            if source_px_dims and source_px_dims[0] > 0:
                scale_x = actual_w / source_px_dims[0]
            if source_px_dims and source_px_dims[1] > 0:
                scale_y = actual_h / source_px_dims[1]

            scaled_x = int(crop_x * scale_x)
            scaled_y = int(crop_y * scale_y)
            scaled_w = int(crop_w * scale_x)
            scaled_h = int(crop_h * scale_y)

            processed_image = util.safe_crop(
                processed_image, scaled_x, scaled_y, scaled_w, scaled_h
            )
            if not processed_image:
                return None

        # 2. Apply Mask
        if spec.apply_mask:
            mask_geo = self._boundaries_y_down
            if mask_geo and not mask_geo.is_empty():
                processed_image = util.apply_mask_to_vips_image(
                    processed_image, mask_geo
                )
                if not processed_image:
                    return None

        # 3. Apply Inversion for traced imports
        if self.source_segment and self.source_segment.import_spec:
            vspec = self.source_segment.import_spec.vectorization
            if isinstance(vspec, TraceSpec) and vspec.invert:
                bands = processed_image.bands
                if bands == 2:
                    background = [255]
                else:
                    background = [255, 255, 255]
                processed_image = processed_image.flatten(
                    background=background
                ).invert()

        # 4. Final Resize Check
        if (
            (
                processed_image.width != target_w
                or processed_image.height != target_h
            )
            and processed_image.width > 0
            and processed_image.height > 0
        ):
            h_scale = target_w / processed_image.width
            v_scale = target_h / processed_image.height
            processed_image = util.resize_linear(
                processed_image, h_scale, vscale=v_scale
            )

        return processed_image

    def get_processed_image(
        self, width: int, height: int
    ) -> pyvips.Image | None:
        """
        The image as the user sees it: the render with the image edit
        stack applied. Everything that consumes the workpiece's pixels
        (canvas, pipeline, previews) goes through here.
        """
        image = self._get_vips_image(width, height)
        if image is None or not self._image_edits:
            return image
        size = self.size
        key = (width, height, size)
        processed = self._processed_cache.get(key)
        if processed is None:
            processed = apply_image_edits(
                _with_resolution(image, size), self._image_edits
            )
            self._processed_cache.put(key, processed)
        return processed

    def _get_vips_image(self, width: int, height: int) -> pyvips.Image | None:
        """
        Renders the unedited vips image for this workpiece.
        Orchestrates data retrieval, rendering, cropping, and masking.
        """
        key = (width, height)
        cached = self._render_cache.get(key)
        if cached is not None:
            return cached

        # 1. Resolve Context
        ctx = self._resolve_render_context()
        if not ctx:
            logger.warning(
                f"WP {self.uid[:8]}: Could not resolve render context."
            )
            return None

        # 2. Compute Render Specification from Renderer
        spec = ctx.renderer.compute_render_spec(
            self.source_segment, (width, height), ctx
        )

        # 3. Render (with SourceAsset-level cache for shared base images)
        source = self.source
        raw_image = None

        if source is not None and not spec.kwargs:
            raw_image = source.get_cached_base_image(
                id(spec.data), spec.width, spec.height
            )

        if raw_image is None:
            raw_image = ctx.renderer.render_base_image(
                spec.data, spec.width, spec.height, **spec.kwargs
            )
            if not raw_image:
                logger.warning(f"WP {self.uid[:8]}: Renderer returned None.")
                return None
            if source is not None and not spec.kwargs:
                source.cache_base_image(
                    id(spec.data), spec.width, spec.height, raw_image
                )

        # 4. Process (Crop/Mask/Resize) based on the spec
        final_image = self._process_rendered_image_from_spec(
            raw_image, spec, (width, height), ctx.source_pixel_dims
        )

        if final_image:
            self._render_cache.put(key, final_image)

        return final_image

    def get_local_size(self) -> tuple[float, float]:
        """
        The local-space size (width, height) in mm, as absolute values,
        decomposed from the local transformation matrix. This is used for
        determining rasterization resolution.
        """
        return self.matrix.get_abs_scale()

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the WorkPiece state to a dictionary. Includes transient
        data if it has been hydrated.
        """
        state = {
            "uid": self.uid,
            "type": "workpiece",
            "name": self.name,
            "matrix": self._matrix.to_list(),
            "width_mm": self.natural_width_mm,
            "height_mm": self.natural_height_mm,
            "visible": self.visible,
            "locked": self.locked,
            "keep_on_top": self.keep_on_top,
            "anchor_mode": self._anchor_mode.name,
            "tabs": [asdict(t) for t in self._tabs],
            "tabs_enabled": self._tabs_enabled,
            "source_segment": (
                self.source_segment.to_dict() if self.source_segment else None
            ),
            "edited_boundaries": (
                self._edited_boundaries.to_dict()
                if self._edited_boundaries is not None
                else None
            ),
            "image_edits": [edit.to_dict() for edit in self._image_edits],
            "geometry_provider_uid": self.geometry_provider_uid,
            "geometry_provider_params": self._geometry_provider_params,
            "source_asset_uid": self.source_asset_uid,
        }
        if self._variable_offset:
            state["variable_offset"] = self._variable_offset
        if self._resolved_text_cache:
            cache = {
                str(k): v
                for k, v in self._resolved_text_cache.items()
                if v is not None
            }
            if cache:
                state["resolved_text_cache"] = cache
        if self._data is not None:
            state["data"] = self._data
        if self._original_data is not None:
            state["original_data"] = self._original_data
        if self._renderer is not None:
            state["renderer_name"] = self._renderer.__class__.__name__
        if self._transient_source_px_dims is not None:
            state["source_px_dims"] = self._transient_source_px_dims
        if self._transient_geometry_provider is not None:
            state["transient_geometry_provider"] = (
                self._transient_geometry_provider.to_dict()
            )
        # Include unknown attributes for forward compatibility
        state.update(self.extra)
        return state

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkPiece:
        """
        Restores a WorkPiece instance from a dictionary.
        """
        known_keys = {
            "uid",
            "type",
            "name",
            "matrix",
            "width_mm",
            "height_mm",
            "visible",
            "locked",
            "keep_on_top",
            "anchor_mode",
            "tabs",
            "tabs_enabled",
            "source_segment",
            "edited_boundaries",
            "image_edits",
            "geometry_provider_uid",
            "geometry_provider_params",
            "source_asset_uid",
            "resolved_text_cache",
            "variable_offset",
            "data",
            "original_data",
            "source_px_dims",
            "renderer_name",
            "transient_geometry_provider",
            "_geometry_provider_params",
            # Legacy keys for backward compatibility
            "sketch_uid",
            "sketch_params",
            "transient_sketch_definition",
            "_sketch_params",
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}

        config_data = data.get("source_segment")
        source_segment = (
            SourceAssetSegment.from_dict(config_data) if config_data else None
        )

        wp = cls(
            name=data["name"],
            source_segment=source_segment,
        )
        wp.uid = data["uid"]
        wp.matrix = Matrix.from_list(data["matrix"])
        wp.natural_width_mm = data.get("width_mm", 0.0)
        wp.natural_height_mm = data.get("height_mm", 0.0)
        wp.visible = data.get("visible", True)
        wp.locked = data.get("locked", False)
        wp.keep_on_top = data.get("keep_on_top", False)
        try:
            wp._anchor_mode = AnchorMode[data.get("anchor_mode", "CORNER")]
        except KeyError:
            wp._anchor_mode = AnchorMode.CORNER

        loaded_tabs = [Tab(**t_data) for t_data in data.get("tabs", [])]
        wp.tabs = loaded_tabs
        wp.tabs_enabled = data.get("tabs_enabled", True)

        if data.get("edited_boundaries"):
            wp._edited_boundaries = Geometry.from_dict(
                data["edited_boundaries"]
            )
        wp._image_edits = tuple(
            ImageEditStep.from_dict(d) for d in data.get("image_edits", [])
        )

        wp.geometry_provider_uid = data.get(
            "geometry_provider_uid"
        ) or data.get("sketch_uid")
        wp._geometry_provider_params = data.get(
            "geometry_provider_params", {}
        ) or data.get("sketch_params", {})
        wp.source_asset_uid = data.get("source_asset_uid")
        wp._variable_offset = int(data.get("variable_offset", 0))
        raw_cache = data.get("resolved_text_cache")
        if raw_cache:
            wp._resolved_text_cache = {
                int(k): tuple(v) if isinstance(v, list) else v
                for k, v in raw_cache.items()
            }

        # Hydrate with transient data if provided for subprocesses
        if "data" in data:
            wp._data = data["data"]
        if "original_data" in data:
            wp._original_data = data["original_data"]
        if "source_px_dims" in data:
            wp._transient_source_px_dims = tuple(data["source_px_dims"])
        if "renderer_name" in data:
            renderer_name = data["renderer_name"]
            from ..image import renderer_registry

            renderer = renderer_registry.get(renderer_name)
            if renderer:
                wp._renderer = renderer

        transient_data = data.get("transient_geometry_provider") or data.get(
            "transient_sketch_definition"
        )
        if transient_data:
            provider_type = transient_data.get("type")
            if provider_type:
                provider_cls = asset_type_registry.get(provider_type)
                if provider_cls:
                    hydrated = provider_cls.from_dict(transient_data)
                    if isinstance(hydrated, IGeometryProvider):
                        wp._transient_geometry_provider = hydrated

        wp.extra = extra

        return wp

    @property
    def geometry_provider_params(self) -> dict[str, Any]:
        """Get the geometry provider parameters for this workpiece."""
        return self._geometry_provider_params

    @geometry_provider_params.setter
    def geometry_provider_params(self, new_params: dict[str, Any]):
        """
        Set the geometry provider parameters and trigger regeneration if
        needed.
        """
        if self._geometry_provider_params != new_params:
            self._geometry_provider_params = new_params
            if self.geometry_provider_uid:
                # Regenerate the internal geometry and natural size
                self.regenerate_from_geometry_provider()

    def get_natural_aspect_ratio(self) -> float | None:
        size = self.natural_size
        if size:
            w, h = size
            if w and h and h > 0:
                return w / h
        return None

    def set_pos(self, x_mm: float, y_mm: float):
        """Legacy method, use property `pos` instead."""
        self.pos = (x_mm, y_mm)

    def set_angle(self, angle: float):
        """Legacy method, use property `angle` instead."""
        self.angle = angle

    def get_default_size(
        self, bounds_width: float, bounds_height: float
    ) -> tuple[float, float]:
        """Calculates a sensible default size based on the content's aspect
        ratio and the provided container bounds."""
        size = self.natural_size
        if size and size[0] > 0 and size[1] > 0:
            return cast(tuple[float, float], size)

        aspect = self.get_natural_aspect_ratio()
        if aspect is None:
            return bounds_width, bounds_height

        width_mm = bounds_width
        height_mm = width_mm / aspect
        if height_mm > bounds_height:
            height_mm = bounds_height
            width_mm = height_mm * aspect

        return width_mm, height_mm

    def render_to_pixels(
        self, width: int, height: int
    ) -> cairo.ImageSurface | None:
        from ..image import util

        # This now uses the central hub for rendering.
        final_image = self.get_processed_image(width, height)
        if not final_image:
            return None
        normalized_image = util.normalize_to_rgba(final_image)
        if not normalized_image:
            return None
        return util.vips_rgba_to_cairo_surface(normalized_image)

    def render_for_ops(
        self,
        pixels_per_mm_x: float,
        pixels_per_mm_y: float,
    ) -> cairo.ImageSurface | None:
        """Renders to a pixel surface at the workpiece's current size.
        Returns None if size is not valid."""
        # Use the final world-space size for rendering resolution.
        current_size = self.size
        if not current_size or current_size[0] <= 0 or current_size[1] <= 0:
            return None

        width_mm, height_mm = current_size
        target_width_px = int(width_mm * pixels_per_mm_x)
        target_height_px = int(height_mm * pixels_per_mm_y)

        return self.render_to_pixels(target_width_px, target_height_px)

    def _calculate_chunk_layout(
        self,
        real_width: int,
        real_height: int,
        max_chunk_width: int | None,
        max_chunk_height: int | None,
        max_memory_size: int | None,
    ) -> tuple[int, int, int, int]:
        bytes_per_pixel = 4
        effective_max_width = min(
            max_chunk_width
            if max_chunk_width is not None
            else CAIRO_MAX_DIMENSION,
            CAIRO_MAX_DIMENSION,
        )
        chunk_width = min(real_width, effective_max_width)
        possible_heights = []
        effective_max_height = min(
            max_chunk_height
            if max_chunk_height is not None
            else CAIRO_MAX_DIMENSION,
            CAIRO_MAX_DIMENSION,
        )
        possible_heights.append(effective_max_height)
        if max_memory_size is not None and chunk_width > 0:
            height_from_mem = math.floor(
                max_memory_size / (chunk_width * bytes_per_pixel)
            )
            possible_heights.append(height_from_mem)
        chunk_height = min(real_height, *possible_heights)
        chunk_width = max(1, chunk_width)
        chunk_height = max(1, chunk_height)
        cols = math.ceil(real_width / chunk_width)
        rows = math.ceil(real_height / chunk_height)
        return chunk_width, cols, chunk_height, rows

    def render_chunk(
        self,
        pixels_per_mm_x: float,
        pixels_per_mm_y: float,
        max_chunk_width: int | None = None,
        max_chunk_height: int | None = None,
        max_memory_size: int | None = None,
    ) -> Generator[tuple[cairo.ImageSurface, tuple[float, float]], None, None]:
        """Renders in chunks at the workpiece's current size.
        Yields nothing if size is not valid."""
        from ..image import util

        # Use the final world-space size for rendering resolution.
        current_size = self.size
        if not current_size or current_size[0] <= 0 or current_size[1] <= 0:
            return

        width_px = current_size[0] * pixels_per_mm_x
        height_px = current_size[1] * pixels_per_mm_y

        if all(
            arg is None
            for arg in [max_chunk_width, max_chunk_height, max_memory_size]
        ):
            raise ValueError(
                "At least one of max_chunk_width, max_chunk_height, "
                "or max_memory_size must be provided."
            )

        vips_image = self.get_processed_image(
            round(width_px), round(height_px)
        )
        if not vips_image or not isinstance(vips_image, pyvips.Image):
            logger.warning("Failed to load image for chunking.")
            return

        real_width = cast(int, vips_image.width)
        real_height = cast(int, vips_image.height)
        if not real_width or not real_height:
            return

        chunk_width, cols, chunk_height, rows = self._calculate_chunk_layout(
            real_width,
            real_height,
            max_chunk_width,
            max_chunk_height,
            max_memory_size,
        )

        overlap_x, overlap_y = 1, 0  # Default overlap values

        for row in range(rows):
            for col in range(cols):
                left = col * chunk_width
                top = row * chunk_height
                width = min(chunk_width + overlap_x, real_width - left)
                height = min(chunk_height + overlap_y, real_height - top)

                if width <= 0 or height <= 0:
                    continue

                chunk: pyvips.Image = vips_image.crop(left, top, width, height)

                normalized_chunk = util.normalize_to_rgba(chunk)
                if not normalized_chunk:
                    logger.warning(
                        f"Could not normalize chunk at ({left},{top})"
                    )
                    continue

                surface = util.vips_rgba_to_cairo_surface(normalized_chunk)
                yield surface, (left, top)

    def get_geometry_world_bbox(
        self,
    ) -> Rect | None:
        """
        Calculates the bounding box of the workpiece's geometry in world
        coordinates.

        This is achieved by creating a temporary copy of the geometry,
        transforming it by the workpiece's world matrix, and then calculating
        the bounding box of the transformed shape.

        Returns:
            A tuple (min_x, min_y, max_x, max_y) representing the bounding
            box, or None if the workpiece has no vector geometry.
        """
        boundaries = self.boundaries
        if boundaries is None or boundaries.is_empty():
            return None

        # Create a copy to avoid modifying the original normalized vectors
        world_geometry = boundaries.copy()

        # Apply the full world transformation
        world_matrix = self.get_world_transform()
        world_geometry.transform(world_matrix)

        # Return the bounding box of the transformed geometry
        return world_geometry.rect()

    def get_world_geometry(self) -> Geometry | None:
        """
        Returns the final, world-space geometry of the workpiece in
        millimeters.
        This is the definitive geometry for pipeline processing, composing all
        transformations (normalization, local, and parent) before applying
        them to the pristine source geometry.
        """
        # --- Path for direct vector imports (SVG, DXF, etc.) ---
        if (
            self.source_segment
            and self.source_segment.pristine_geometry
            and self.source_segment.normalization_matrix is not None
        ):
            pristine_geo = self.source_segment.pristine_geometry.copy()
            norm_matrix = self.source_segment.normalization_matrix
            world_transform = self.get_world_transform()

            # The key insight: compose all matrices BEFORE transforming
            # geometry
            final_transform = world_transform @ norm_matrix
            pristine_geo.transform(final_transform)
            return pristine_geo

        # --- Path for generated geometry (e.g., sketches) ---
        # This path uses the `boundaries` property which returns a
        # normalized 1x1 geometry.
        boundaries = self.boundaries
        if boundaries and not boundaries.is_empty():
            world_geo = boundaries.copy()
            world_transform = self.get_world_transform()
            world_geo.transform(world_transform)
            return world_geo

        return None

    def get_tab_direction(self, tab: Tab) -> tuple[float, float] | None:
        """
        Calculates the "outside" direction vector for a given tab in world
        coordinates.

        The direction is a normalized 2D vector representing the outward
        normal of the geometry at the tab's location, transformed by the
        workpiece's rotation and scaling.

        Args:
            tab: The Tab object for which to find the direction.

        Returns:
            A tuple (dx, dy) representing the direction vector, or None if
            the workpiece has no vector data or the path is open.
        """
        boundaries = self.boundaries
        if boundaries is None:
            return None

        # 1. Get the normal vector in the geometry's local space.
        local_normal = boundaries.get_outward_normal_at(
            tab.segment_index, tab.pos
        )
        if local_normal is None:
            return None

        # For non-uniform scaling, the normal must be transformed by the
        # inverse transpose of the world matrix to remain perpendicular.
        world_matrix_3x3 = self.get_world_transform().to_numpy()
        try:
            # Get the top-left 2x2 part for the normal transformation
            m_2x2 = world_matrix_3x3[:2, :2]
            m_inv_T = np.linalg.inv(m_2x2).T
            transformed_vector = m_inv_T @ np.array(local_normal)
        except np.linalg.LinAlgError:
            # Fallback for non-invertible matrices (e.g., zero scale)
            return self.get_world_transform().transform_vector(local_normal)

        tx, ty = transformed_vector
        norm = math.sqrt(tx**2 + ty**2)
        if norm < 1e-9:
            return (1.0, 0.0)  # Fallback

        return (tx / norm, ty / norm)

    def dump(self, indent=0):
        source_file = self.source_file
        renderer = self._active_renderer
        renderer_name = renderer.__class__.__name__ if renderer else "None"
        print("  " * indent, source_file, renderer_name)

    @property
    def pos_machine(self) -> Point | None:
        """
        Gets the workpiece's anchor position in the machine's native
        coordinate system.
        """
        if not self.pos or not self.size:
            return None

        context = get_context()
        if not context.config or not context.machine:
            return None

        machine = context.machine
        model_x, model_y = self.pos
        width, height = self.size
        mach_w, mach_h = machine.axis_extents

        # Calculate Machine X
        machine_x = (
            (mach_w - model_x - width) if machine.x_axis_right else model_x
        )

        # Calculate Machine Y
        machine_y = (
            (mach_h - model_y - height) if machine.y_axis_down else model_y
        )

        return machine_x, machine_y

    @pos_machine.setter
    def pos_machine(self, pos: Point):
        """
        Sets the workpiece's position from the machine's native
        coordinate system.
        """
        if not pos or not self.size:
            return

        context = get_context()
        if not context.config or not context.machine:
            return

        machine = context.machine
        machine_x, machine_y = pos
        width, height = self.size
        mach_w, mach_h = machine.axis_extents

        # Handle X Axis
        if machine.x_axis_right:
            model_x = mach_w - machine_x - width
        else:
            model_x = machine_x

        # Handle Y Axis
        if machine.y_axis_down:
            model_y = mach_h - machine_y - height
        else:
            model_y = machine_y

        self.pos = (model_x, model_y)

    def apply_split(self, fragments: list[Geometry]) -> list[WorkPiece]:
        """
        Creates new WorkPiece instances from a list of normalized geometry
        fragments. Each fragment represents a subset of this workpiece's
        current geometry.

        The new workpieces inherit the source segment but override their
        geometry with the specific fragment.

        Args:
            fragments: A list of Geometry objects. Each must be a subset of
                       self.boundaries, defined in the same 0-1 Y-up
                       normalized coordinate space.

        Returns:
            A list of new WorkPiece instances.
        """
        if not fragments or len(fragments) <= 1:
            return []

        new_workpieces = []
        original_matrix = self.matrix
        source = self.source

        # Get current physical dimensions to filter noise.
        phys_w, phys_h = self.size

        for frag_geo in fragments:
            # 1. Calculate bounding box of the fragment in the local 0-1 space.
            min_x, min_y, max_x, max_y = frag_geo.rect()
            w = max(max_x - min_x, 1e-9)
            h = max(max_y - min_y, 1e-9)

            # 2. Filter out noise / dust.
            if (w * phys_w < 0.1) and (h * phys_h < 0.1):
                continue

            # 3. Normalize the fragment geometry to its own 1x1 box.
            # This becomes the new canonical shape for this piece.
            normalized_frag = frag_geo.copy()
            norm_matrix = Matrix.scale(1.0 / w, 1.0 / h) @ Matrix.translation(
                -min_x, -min_y
            )
            normalized_frag.transform(norm_matrix)

            # 4. Create a lightweight copy of the segment
            #    containing only metadata.
            # This avoids the expensive deepcopy of the large
            # pristine_geometry.
            new_segment = None
            if self.source_segment:
                # Manually construct a new segment instead of deepcopying.
                # We explicitly set pristine_geometry to None because the new
                # workpiece will use _edited_boundaries for its shape.
                mtx = self.source_segment.normalization_matrix
                new_segment = SourceAssetSegment(
                    source_asset_uid=self.source_segment.source_asset_uid,
                    import_spec=self.source_segment.import_spec,
                    layer_id=self.source_segment.layer_id,
                    pristine_geometry=None,  # Prevents massive array copy
                    normalization_matrix=mtx,
                    crop_window_px=self.source_segment.crop_window_px,
                )

            new_wp = WorkPiece(self.name, new_segment)
            new_wp.tabs_enabled = self.tabs_enabled

            # 5. Set the edited_boundaries override. This gives the workpiece
            # its final, correct, Y-Up geometry directly.
            new_wp._edited_boundaries = normalized_frag

            # 6. Update the new segment's crop window to match the fragment.
            # This ensures the renderer draws the correct background portion.
            if new_segment and source and self.source_segment:
                parent_crop = self.source_segment.crop_window_px
                pc_x, pc_y, pc_w, pc_h = 0, 0, 0, 0

                if parent_crop:
                    pc_x, pc_y, pc_w, pc_h = parent_crop
                elif source.width_px and source.height_px:
                    pc_x, pc_y, pc_w, pc_h = (
                        0,
                        0,
                        source.width_px,
                        source.height_px,
                    )

                # Calculate new crop window relative to the parent's.
                # The geometry is Y-Up (0 at bottom), but the pixel crop window
                # is Y-Down (0 at top), so we must invert the Y calculation.
                new_crop_x_px = pc_x + (min_x * pc_w)
                new_crop_y_px = pc_y + ((1 - max_y) * pc_h)
                new_crop_w_px = w * pc_w
                new_crop_h_px = h * pc_h

                new_segment.crop_window_px = (
                    new_crop_x_px,
                    new_crop_y_px,
                    new_crop_w_px,
                    new_crop_h_px,
                )
                new_segment.cropped_width_mm = w * phys_w
                new_segment.cropped_height_mm = h * phys_h

            # 7. Set natural size and calculate the matrix for the new piece.
            new_wp.natural_width_mm = w * phys_w
            new_wp.natural_height_mm = h * phys_h

            # The new matrix must position and scale the new 1x1 workpiece
            # to match where the fragment was in the original object.
            offset_matrix = original_matrix @ Matrix.translation(min_x, min_y)
            final_matrix = offset_matrix @ Matrix.scale(w, h)

            new_wp.matrix = final_matrix
            new_workpieces.append(new_wp)

        return new_workpieces

    def apply_provider_geometry(
        self, provider: IGeometryProvider, geometry: Geometry
    ) -> None:
        """
        Adopts geometry freshly generated by *provider* as the
        workpiece's new natural size, keeping the anchor point (see
        `anchor_mode`) at its world position.

        The workpiece is resized around the anchor point's new normalized
        position and then re-positioned, because that position shifts
        whenever the bounding box moves relative to the anchor.
        """
        anchor_world_before = self.get_anchor_world()

        # Calculate bounding box in mm
        min_x, min_y, max_x, max_y = geometry.rect()
        width = max(max_x - min_x, 1e-9)  # Prevent zero size
        height = max(max_y - min_y, 1e-9)  # Prevent zero size

        self._reference_anchor = self._compute_reference_anchor(
            provider, min_x, min_y, width, height
        )

        self.natural_width_mm = width
        self.natural_height_mm = height

        logger.debug(
            f"WP {self.uid[:8]}: New natural size: {width:.2f}x{height:.2f}mm"
        )
        self.set_size(width, height, anchor=self.anchor_point)

        anchor_world_after = self.get_anchor_world()
        dx = anchor_world_before[0] - anchor_world_after[0]
        dy = anchor_world_before[1] - anchor_world_after[1]
        if abs(dx) > 1e-9 or abs(dy) > 1e-9:
            pos = self.pos
            self.pos = (pos[0] + dx, pos[1] + dy)

    def regenerate_from_geometry_provider(self) -> None:
        """
        Regenerates the workpiece from its geometry provider.

        This method:
        1. Fetches the geometry provider.
        2. Gets geometry with instance-specific parameter overrides.
        3. Adopts the geometry, keeping the anchor point (see
           `anchor_mode`) at its world position.
        4. Invalidates caches and signals the UI to redraw.
        """
        if not self.geometry_provider_uid:
            logger.warning(
                f"WP {self.uid[:8]}: No geometry_provider_uid to "
                f"regenerate from"
            )
            return

        provider = self.get_geometry_provider()
        if not provider:
            logger.warning(
                f"WP {self.uid[:8]}: Could not find geometry provider "
                f"{self.geometry_provider_uid[:8]}"
            )
            return

        logger.debug(
            f"WP {self.uid[:8]}: Regenerating from geometry provider "
            f"{self.geometry_provider_uid[:8]}"
        )

        # Get geometry with current parameter overrides.
        variable_overrides = self._geometry_provider_params or {}
        logger.debug(
            f"WP {self.uid[:8]}: Getting geometry with params: "
            f"{variable_overrides}"
        )
        self._resolved_text_cache = {}
        geometry, _ = provider.get_geometry(
            params=variable_overrides,
            text_values=self._text_values(),
            resolved_text_cache=self._resolved_text_cache,
        )

        if geometry.is_empty():
            logger.warning(
                f"WP {self.uid[:8]}: Geometry is empty. "
                "Natural size not updated."
            )
        else:
            self.apply_provider_geometry(provider, geometry)

        # Invalidate the geometry cache to force regeneration on next render
        self.clear_render_cache()

        # Send updated signal to trigger UI updates
        self.updated.send(self)


def workpieces_in(item: DocItem) -> list[WorkPiece]:
    """The item itself if it is a workpiece, else its workpieces."""
    if isinstance(item, WorkPiece):
        return [item]
    return item.get_descendants(of_type=WorkPiece)
