import logging
import math
from typing import TYPE_CHECKING, Optional, cast

import cairo
import numpy as np
from gi.repository import Gdk, GLib
from raygeo.geo import Arc, Bezier, Geometry, Line, Matrix, Move
from raygeo.image.composite import composite_views_into

from ....core.step import Step
from ....core.workpiece import WorkPiece
from ....pipeline.artifact import (
    BaseArtifactHandle,
    WorkPieceArtifact,
)
from ...canvas import CanvasElement
from ..node_editing import (
    NODE_HIT_PX,
    Handle,
    NodeDrag,
    draw_handles,
    draw_nodes,
    handle_positions,
    nearest,
    node_positions,
    visible_handles,
    visible_nodes,
)
from ..ops_cache_registry import registry
from .tab_handle import TabHandleElement

if TYPE_CHECKING:
    from ....pipeline.view import ViewManager
    from ..surface import WorkSurface

logger = logging.getLogger(__name__)

# Cairo has a hard limit on surface dimensions.
CAIRO_MAX_DIMENSION = 8192
OPS_MARGIN_PX = 5
REC_MARGIN_MM = 0.1  # A small "safe area" margin in mm for recordings
CONTOUR_HIT_THRESHOLD_PX = 8.0

# Base images are rasterized at the view resolution. Re-render them when
# the view is scaled down by more than this fraction, because a cached
# bitmap with device-space line widths loses those hairlines when it is
# merely downscaled at draw time.
ZOOM_OUT_RERENDER_RATIO = 0.75

# Vector strokes in the base image are kept at least this many device
# pixels wide so hairline artwork stays visible when zoomed out.
MIN_BASE_IMAGE_STROKE_PX = 1.0


def _draw_segment(ctx: cairo.Context, data: list, idx: int):
    """Draws a single segment (LINE/ARC/BEZIER) to a cairo context."""
    cmd = data[idx]
    if isinstance(cmd, Move):
        return
    ex, ey = cmd.end[0], cmd.end[1]
    if idx > 0:
        prev = data[idx - 1]
        sx = prev.end[0] if hasattr(prev, "end") else 0.0
        sy = prev.end[1] if hasattr(prev, "end") else 0.0
    else:
        sx, sy = 0.0, 0.0
    if isinstance(cmd, Line):
        ctx.move_to(sx, sy)
        ctx.line_to(ex, ey)
    elif isinstance(cmd, Bezier):
        ctx.move_to(sx, sy)
        ctx.curve_to(
            cmd.control1[0],
            cmd.control1[1],
            cmd.control2[0],
            cmd.control2[1],
            ex,
            ey,
        )
    elif isinstance(cmd, Arc):
        ci, cj = cmd.center_offset[0], cmd.center_offset[1]
        r = math.hypot(ci, cj)
        cx, cy = sx + ci, sy + cj
        start_angle = math.atan2(-cj, -ci)
        end_angle = math.atan2(ey - cy, ex - cx)
        cw = cmd.clockwise
        ctx.move_to(sx, sy)
        if cw:
            ctx.arc_negative(cx, cy, r, start_angle, end_angle)
        else:
            ctx.arc(cx, cy, r, start_angle, end_angle)


class VectorEditState:
    """Tracks the state of an in-progress vector segment edit session."""

    def __init__(self, geometry: Geometry):
        self.geometry = geometry
        self.selected_segments: set[int] = set()
        self.hovered_segment: int | None = None
        self.hovered_t: float = 0.5
        self.selected_node: int | None = None
        self.drag: NodeDrag | None = None
        self.frame_start: tuple[float, float] | None = None
        self.frame_end: tuple[float, float] | None = None
        self.frame_drag_start_world: tuple[float, float] | None = None


class WorkPieceElement(CanvasElement):
    """A unified CanvasElement that visualizes a single WorkPiece model.

    This class customizes its rendering by overriding the `draw`
    method to correctly handle the coordinate system transform (from the
    canvas's Y-Up world to Cairo's Y-Down surfaces) for both the base
    image and all ops overlays.

    By setting `clip=False`, this element signals to the base `render`
    method that its drawing should not be clipped to its geometric bounds.
    This allows the ops margin to be drawn correctly.
    """

    def __init__(
        self,
        workpiece: WorkPiece,
        view_manager: "ViewManager",
        **kwargs,
    ):
        """Initializes the WorkPieceElement.

        Args:
            workpiece: The WorkPiece data model to visualize.
            view_manager: The ViewManager for view rendering.
            **kwargs: Additional arguments for the CanvasElement.
        """
        logger.debug(f"Initializing WorkPieceElement for '{workpiece.name}'")
        self.data: WorkPiece = workpiece
        self.view_manager = view_manager
        self._base_image_visible = True
        self._surface: cairo.ImageSurface | None = None

        self._ops_visibility: dict[str, bool] = {}
        self._artifact_cache: dict[str, WorkPieceArtifact | None] = {}
        self._ops_surface_cache: dict[str, cairo.ImageSurface] = {}
        self._ops_surface_data_cache: dict[str, np.ndarray] = {}
        self._ops_metadata_cache: dict[str, tuple] = {}

        # Composited ops surface: a single surface that blends all
        # visible step surfaces, rebuilt incrementally.
        self._composited_surface: cairo.ImageSurface | None = None
        self._composited_data: np.ndarray | None = None
        self._composited_dirty: bool = True
        self._composited_bbox_mm: tuple | None = None
        self._composited_wp_size_mm: tuple | None = None
        self._composited_bytes: int = 0

        self._tab_handles: list[TabHandleElement] = []
        # Default to False; the correct state will be pulled from the surface.
        self._tabs_visible_override: bool = False

        self._rendered_ppm: float = 0.0

        # The element's geometry is a 1x1 unit square.
        # The transform matrix handles all scaling and positioning.
        super().__init__(
            0.0,
            0.0,
            1.0,
            1.0,
            data=workpiece,
            # clip must be False so the parent `render` method
            # does not clip the drawing, allowing margins to show.
            clip=False,
            buffered=True,
            pixel_perfect_hit=True,
            hit_distance=5,
            is_editable=True,
            **kwargs,
        )

        # After super().__init__, self.canvas is set. Pull the initial
        # tab visibility state from the WorkSurface, which is the state owner.
        if self.canvas:
            work_surface = cast("WorkSurface", self.canvas)
            self._tabs_visible_override = (
                work_surface.get_global_tab_visibility()
            )

        self.content_transform = Matrix.translation(0, 1) @ Matrix.scale(1, -1)

        self._edit_state: VectorEditState | None = None

        self.data.updated.connect(self._on_model_content_changed)
        self.data.transform_changed.connect(self._on_transform_changed)
        registry.register(self)

        self.view_manager.source_artifact_ready.connect(
            self._on_source_artifact_ready
        )
        self.view_manager.view_artifact_updated.connect(
            self._on_view_artifact_updated
        )
        self.view_manager.view_artifact_created.connect(
            self._on_view_artifact_created
        )
        self.view_manager.generation_finished.connect(
            self._on_view_generation_finished
        )

        # Track the last known model size to detect size changes even when
        # the transform matrix is pre-synced (e.g. during interactive drags).
        self._last_synced_size = self.data.size

        # Attempt to hydrate visual state from the model's transient cache
        hydrated = self._hydrate_from_cache()

        self._on_transform_changed(self.data)
        self._create_or_update_tab_handles()

        # Only invalidate if we didn't recover state from the cache.
        if not hydrated:
            self.invalidate_and_rerender()
        else:
            # We recovered state, but verify if a repaint is needed
            super().trigger_update()

        self._update_editable_state()

    def _hydrate_from_cache(self) -> bool:
        """
        Restores visual state from the persistent model cache if available.
        Returns True if significant state was restored.
        """
        cache = self.data._view_cache
        if not cache:
            return False

        self._surface = cache.get("surface")
        if self._surface is not None:
            self.surface = self._surface
        self._artifact_cache = cache.get("artifact_cache", {}).copy()

        return self._surface is not None or len(self._artifact_cache) > 0

    def _update_model_view_cache(self):
        """
        Updates the persistent cache on the model with current view state.
        """
        cache = self.data._view_cache
        cache["surface"] = self._surface
        cache["artifact_cache"] = self._artifact_cache

    def invalidate_and_rerender(self):
        """
        Invalidates all cached rendering artifacts (base image and all ops)
        and schedules a full re-render. This should be called whenever the
        element's content or size changes.
        """
        logger.debug(f"Full invalidation for workpiece '{self.data.name}'")
        self._rendered_ppm = 0.0
        self._artifact_cache.clear()
        self.clear_all_ops_caches()

        # Clear the model cache as well, since the data is invalid
        self.data._view_cache.clear()

        doc = self.data.doc
        if doc is not None:
            for step in doc.steps:
                self.clear_ops_surface(step.uid)
        super().trigger_update()

    def trigger_view_update(self, ppm: float = 0.0) -> bool:
        """
        Invalidates resolution-dependent caches (raster surfaces) and
        triggers a re-render. This is called on view changes like zooming.
        It preserves expensive-to-generate data like vector recordings.

        Re-renders when zooming in, and when zooming out far enough that
        the cached bitmap would have to be downscaled substantially.
        Vector renderers draw with device-space line widths, so shrinking
        a high-resolution bitmap instead of re-rendering makes their
        strokes fade below one pixel. Small zoom-out steps are skipped
        because scaling the existing image down looks the same at that
        scale.

        Returns True if a re-render was triggered, False if skipped.
        """
        if ppm <= 0.0:
            return False

        if self._rendered_ppm > 0.0:
            zoomed_in = ppm > self._rendered_ppm
            zoomed_out = ppm < self._rendered_ppm * ZOOM_OUT_RERENDER_RATIO
            if not (zoomed_in or zoomed_out):
                return False

        logger.debug(f"View update for workpiece '{self.data.name}'")
        self._rendered_ppm = ppm

        # Note: We do NOT clear self._surface here to prevent flicker.
        # The old surface will be replaced once the new one is ready
        # in _apply_surface().

        # Note: We do NOT clear the model cache here, as view updates
        # (like zooming) shouldn't erase the persistent data needed by
        # other views or future rebuilds.

        super().trigger_update()  # Re-renders the base image.
        return True

    def _apply_surface(self, new_surface: cairo.ImageSurface | None) -> bool:
        """
        Applies the newly rendered surface from the background task.

        This override prevents flicker by only replacing the surface
        if the new one is valid. If the new surface is None, the old
        surface is kept as a fallback.

        Args:
            new_surface: The new surface to apply, or None.
        """
        if new_surface is not None:
            self.surface = new_surface
            self._surface = new_surface
            self._update_model_view_cache()
            self.mark_dirty(ancestors=True)
        if self.canvas:
            self.canvas.queue_draw()
        self._update_future = None
        return False

    def _update_ops_cache(self, step_uid: str):
        """
        Loads the view bitmap from the ViewManager and caches it.

        Reads the current bitmap from the ViewManager's in-memory cache,
        creates a Cairo surface wrapper around it, and stores the result
        in the per-step ops cache.

        Skips if no view is available or the buffer is entirely blank.
        """
        result = self.view_manager.get_view_bitmap(self.data.uid, step_uid)
        if result is None:
            return

        bitmap, bbox_mm, workpiece_size_mm = result
        if bitmap is None:
            return

        try:
            if not np.any(bitmap):
                self._remove_ops_surface(step_uid)
                self._invalidate_composited()
                return
            height, width, _ = bitmap.shape
            stride = cairo.ImageSurface.format_stride_for_width(
                cairo.FORMAT_ARGB32, width
            )
            new_surface = cairo.ImageSurface.create_for_data(
                bitmap,
                cairo.FORMAT_ARGB32,
                width,
                height,
                stride,
            )
            self._store_ops_surface(
                step_uid,
                new_surface,
                bitmap,
                (bbox_mm, workpiece_size_mm),
            )
        except (cairo.Error, ValueError) as e:
            logger.warning(
                f"Failed to update ops cache for step {step_uid}: {e}"
            )

    def _store_ops_surface(
        self,
        step_uid: str,
        surface: cairo.ImageSurface,
        data: np.ndarray,
        metadata: tuple,
    ):
        """
        Stores a step's Cairo surface, backing data, and metadata.

        *data* is a view into shared memory managed by the artifact
        store, so its byte size is not tracked in the OpsCacheRegistry.
        """
        self._ops_surface_cache[step_uid] = surface
        self._ops_surface_data_cache[step_uid] = data
        self._ops_metadata_cache[step_uid] = metadata

    def _remove_ops_surface(self, step_uid: str):
        """Removes a step's cached surface, data, and metadata."""
        self._ops_surface_cache.pop(step_uid, None)
        self._ops_surface_data_cache.pop(step_uid, None)
        self._ops_metadata_cache.pop(step_uid, None)

    def clear_all_ops_caches(self):
        """
        Removes every step cache entry and disposes the composite.

        Called by the registry's LRU eviction and during full invalidation.
        """
        for step_uid in list(self._ops_surface_cache.keys()):
            self._remove_ops_surface(step_uid)
        self._invalidate_composited()

    def _invalidate_composited(self):
        """Marks the composited surface as needing a full rebuild."""
        self._composited_dirty = True
        self._dispose_composited()

    def _dispose_composited(self):
        if self._composited_bytes:
            registry.remove(
                self.data.uid, "__composite__", self._composited_bytes
            )
        self._composited_surface = None
        self._composited_data = None
        self._composited_bbox_mm = None
        self._composited_wp_size_mm = None
        self._composited_bytes = 0

    def _rebuild_composited_surface(self):
        """
        Builds a single composited surface from all visible step caches.

        For each workflow step that is visible and has data, loads it
        from the view handle on demand (if not already cached), computes
        the union bounding box at the highest step PPM, allocates a
        single ARGB32 buffer, and blits each step into position.

        The composite buffer is reused across rebuilds when dimensions
        match, avoiding repeated large allocations.  Only the composite
        itself (a heap allocation) is tracked in the OpsCacheRegistry.

        Called from ``draw()`` when ``_composited_dirty`` is True.
        """
        doc = self.data.doc
        steps = doc.steps if doc is not None else []
        if not steps:
            self._dispose_composited()
            self._composited_dirty = False
            return

        edited = self.data._edited_boundaries
        if edited is not None and edited.is_empty():
            self._dispose_composited()
            self._composited_dirty = False
            return

        world_w, world_h = self.data.size
        if world_w < 1e-9 or world_h < 1e-9:
            self._dispose_composited()
            self._composited_dirty = False
            return

        visible_steps = []
        for step in steps:
            if not self._ops_visibility.get(step.uid, True):
                continue
            if step.uid not in self._ops_surface_cache:
                self._update_ops_cache(step.uid)
            meta = self._ops_metadata_cache.get(step.uid)
            if meta is None:
                continue
            surf = self._ops_surface_cache.get(step.uid)
            if surf is None:
                continue
            visible_steps.append((step.uid, surf, meta))

        if not visible_steps:
            self._dispose_composited()
            self._composited_dirty = False
            return

        # Compute union of all scaled bboxes in workpiece-local mm space.
        # Track per-axis PPM so that the CAIRO_MAX_DIMENSION cap, which may
        # affect one axis more than the other for non-square workpieces, does
        # not corrupt the opposite axis' positioning.
        union_x = float("inf")
        union_y = float("inf")
        union_r = float("-inf")
        union_t = float("-inf")
        ppm_x = 0.0
        ppm_y = 0.0

        for step_uid, surf, meta in visible_steps:
            bbox_mm, wp_size_mm = meta
            vx, vy, vw, vh = bbox_mm
            ref_w, ref_h = wp_size_mm
            sx = world_w / ref_w if ref_w > 1e-9 else 1.0
            sy = world_h / ref_h if ref_h > 1e-9 else 1.0
            vx *= sx
            vy *= sy
            vw *= sx
            vh *= sy
            if vw < 1e-9 or vh < 1e-9:
                continue
            w_px = surf.get_width()
            h_px = surf.get_height()
            step_ppm_x = (w_px - 2 * OPS_MARGIN_PX) / vw if vw > 1e-9 else 0
            step_ppm_y = (h_px - 2 * OPS_MARGIN_PX) / vh if vh > 1e-9 else 0
            ppm_x = max(ppm_x, step_ppm_x)
            ppm_y = max(ppm_y, step_ppm_y)
            margin_w = OPS_MARGIN_PX / step_ppm_x if step_ppm_x > 0 else 0
            margin_h = OPS_MARGIN_PX / step_ppm_y if step_ppm_y > 0 else 0
            union_x = min(union_x, vx - margin_w)
            union_y = min(union_y, vy - margin_h)
            union_r = max(union_r, vx + vw + margin_w)
            union_t = max(union_t, vy + vh + margin_h)

        if ppm_x <= 0 or ppm_y <= 0:
            self._dispose_composited()
            self._composited_dirty = False
            return

        composite_w_mm = union_r - union_x
        composite_h_mm = union_t - union_y
        comp_w_px = min(round(composite_w_mm * ppm_x), CAIRO_MAX_DIMENSION)
        comp_h_px = min(round(composite_h_mm * ppm_y), CAIRO_MAX_DIMENSION)

        if comp_w_px <= 0 or comp_h_px <= 0:
            self._dispose_composited()
            self._composited_dirty = False
            return

        # Effective PPM per axis after capping surface dimensions. When the
        # 8192px cap binds on one axis but not the other, these differ and
        # must be applied independently to keep each axis aligned.
        eff_ppm_x = (
            comp_w_px / composite_w_mm if composite_w_mm > 1e-9 else ppm_x
        )
        eff_ppm_y = (
            comp_h_px / composite_h_mm if composite_h_mm > 1e-9 else ppm_y
        )

        if (
            self._composited_data is not None
            and self._composited_data.shape == (comp_h_px, comp_w_px, 4)
        ):
            comp_data = self._composited_data
            comp_data[:] = 0
        else:
            comp_data = np.zeros((comp_h_px, comp_w_px, 4), dtype=np.uint8)
        stride = cairo.ImageSurface.format_stride_for_width(
            cairo.FORMAT_ARGB32, comp_w_px
        )
        comp_surf = cairo.ImageSurface.create_for_data(
            comp_data, cairo.FORMAT_ARGB32, comp_w_px, comp_h_px, stride
        )

        # Composite each step bitmap into the target buffer.
        views: list = []
        for step_uid, surf, meta in visible_steps:
            bbox_mm, wp_size_mm = meta
            vx, vy, vw, vh = bbox_mm
            ref_w, ref_h = wp_size_mm
            sx = world_w / ref_w if ref_w > 1e-9 else 1.0
            sy = world_h / ref_h if ref_h > 1e-9 else 1.0
            vx *= sx
            vy *= sy
            vw *= sx
            vh *= sy
            if vw < 1e-9 or vh < 1e-9:
                continue
            step_ppm_x = (
                (surf.get_width() - 2 * OPS_MARGIN_PX) / vw if vw > 1e-9 else 0
            )
            step_ppm_y = (
                (surf.get_height() - 2 * OPS_MARGIN_PX) / vh
                if vh > 1e-9
                else 0
            )
            if step_ppm_x <= 0 or step_ppm_y <= 0:
                continue
            dest_x = (vx - OPS_MARGIN_PX / step_ppm_x - union_x) * eff_ppm_x
            scale_x = eff_ppm_x / step_ppm_x
            scale_y = eff_ppm_y / step_ppm_y
            surf_h = surf.get_height()
            dest_y = (
                comp_h_px
                - (vy - union_y) * eff_ppm_y
                - (surf_h - OPS_MARGIN_PX) * scale_y
            )
            src_data = self._ops_surface_data_cache[step_uid]
            views.append((src_data, dest_x, dest_y, scale_x, scale_y))

        composite_views_into(comp_data, views)

        self._dispose_composited()
        self._composited_surface = comp_surf
        self._composited_data = comp_data
        self._composited_bbox_mm = (
            union_x,
            union_y,
            composite_w_mm,
            composite_h_mm,
        )
        self._composited_wp_size_mm = (world_w, world_h)
        self._composited_bytes = comp_data.nbytes
        registry.add(self.data.uid, "__composite__", self._composited_bytes)
        self._composited_dirty = False

    def _on_view_artifact_created(
        self,
        sender,
        *,
        step_uid: str,
        workpiece_uid: str,
        handle: BaseArtifactHandle,
        **kwargs,
    ):
        """
        Handles the creation of a new view artifact.

        Invalidates the ops surface cache for this step so that
        ``_rebuild_composited_surface`` will reload from the new
        handle on the next draw.
        """
        if workpiece_uid != self.data.uid or not self.canvas:
            return
        self._remove_ops_surface(step_uid)
        self._composited_dirty = True
        self.canvas.queue_draw()

    def _on_view_artifact_updated(
        self,
        sender,
        *,
        step_uid: str,
        workpiece_uid: str,
        handle: BaseArtifactHandle,
        **kwargs,
    ):
        """
        Handles progressive chunk updates from the background worker.

        Marks the composite dirty and schedules a redraw.  The actual
        data loading happens lazily in ``_rebuild_composited_surface``
        during the next ``draw()`` call, so this method is O(1).

        For invisible steps, the cache is evicted immediately so the
        composite is rebuilt without them.
        """
        if workpiece_uid != self.data.uid or not self.canvas:
            return
        if not self._ops_visibility.get(step_uid, True):
            self._remove_ops_surface(step_uid)
            self._composited_dirty = True
            self.canvas.queue_draw()
            return
        self._composited_dirty = True
        self.canvas.queue_draw()

    def _on_view_generation_finished(
        self,
        sender,
        *,
        key,
        workpiece_uid: str,
        step_uid: str,
        **kwargs,
    ):
        """
        Handler for when view generation is complete.
        This is the safe time to update the ops surface cache.
        """
        if workpiece_uid != self.data.uid:
            return
        edited = self.data._edited_boundaries
        if edited is not None and edited.is_empty():
            self._remove_ops_surface(step_uid)
            self._invalidate_composited()
            return
        self._update_ops_cache(step_uid)
        self._composited_dirty = True
        if self.canvas:
            self.canvas.queue_draw()

    def get_closest_point_on_path(
        self, world_x: float, world_y: float, threshold_px: float = 5.0
    ) -> dict | None:
        """
        Checks if a point in world coordinates is close to the workpiece's
        vector path.

        Args:
            world_x: The x-coordinate in world space (mm).
            world_y: The y-coordinate in world space (mm).
            threshold_px: The maximum distance in screen pixels to be
                          considered "close".

        Returns:
            A dictionary with location info
              `{'segment_index': int, 't': float}`
            if the point is within the threshold, otherwise None.
        """
        if not self.data.boundaries or not self.canvas:
            return None

        work_surface = cast("WorkSurface", self.canvas)

        # 1. Convert pixel threshold to a world-space (mm) threshold
        ppm_x, _ = work_surface.get_view_scale()
        if ppm_x < 1e-9:
            return None
        threshold_mm = threshold_px / ppm_x

        # 2. Transform click coordinates to local, natural millimeter space
        try:
            inv_world_transform = self.get_world_transform().invert()
            local_x_norm, local_y_norm = inv_world_transform.transform_point(
                (world_x, world_y)
            )
        except np.linalg.LinAlgError:
            return None  # Transform not invertible

        natural_size = self.data.natural_size
        if natural_size and None not in natural_size:
            natural_w, natural_h = cast(tuple[float, float], natural_size)
        else:
            natural_w, natural_h = self.data.get_local_size()

        if natural_w <= 1e-9 or natural_h <= 1e-9:
            return None

        local_x_mm = local_x_norm * natural_w
        local_y_mm = local_y_norm * natural_h

        # 3. Find closest point on path in local mm space
        closest = self.data.boundaries.find_closest_point(
            local_x_mm, local_y_mm
        )
        if not closest:
            return None

        segment_index, t, closest_point_local_mm = closest

        # 4. Transform local closest point back to world space
        closest_point_norm_x = closest_point_local_mm[0] / natural_w
        closest_point_norm_y = closest_point_local_mm[1] / natural_h
        (
            closest_point_world_x,
            closest_point_world_y,
        ) = self.get_world_transform().transform_point(
            (closest_point_norm_x, closest_point_norm_y)
        )

        # 5. Perform distance check in world space
        dist_sq_world = (world_x - closest_point_world_x) ** 2 + (
            world_y - closest_point_world_y
        ) ** 2

        if dist_sq_world > threshold_mm**2:
            return None

        # 6. Return location info if within threshold
        return {"segment_index": segment_index, "t": t}

    def _update_editable_state(self):
        if self.data.geometry_provider_uid:
            self.is_editable = False
            return
        boundaries = self.data.boundaries
        self.is_editable = boundaries is not None and not boundaries.is_empty()

    def on_edit_mode_enter(self):
        boundaries = self.data.boundaries
        if boundaries is None or boundaries.is_empty():
            return
        self._edit_state = VectorEditState(boundaries)
        self.invalidate_and_rerender()

    def on_edit_mode_leave(self):
        self._edit_state = None
        if self.canvas:
            self.canvas.queue_draw()

    def draw_edit_overlay(self, ctx: cairo.Context):
        if not self._edit_state or not self.canvas:
            return
        data = self._edit_state.geometry.data
        if data is None:
            return

        screen_transform = (
            self.canvas.view_transform @ self.get_world_transform()
        )
        sx, sy = screen_transform.get_scale()
        screen_scale = max(abs(sx), abs(sy))
        if screen_scale < 1e-9:
            return

        ctx.save()
        cairo_matrix = cairo.Matrix(*screen_transform.for_cairo())
        ctx.transform(cairo_matrix)

        default_color = (0.5, 0.5, 0.5, 0.6)
        default_width = 1.5 / screen_scale
        selected_color = (1.0, 0.3, 0.3, 0.9)
        selected_width = 2.5 / screen_scale
        hovered_color = (0.4, 0.6, 1.0, 0.8)
        hovered_width = 2.0 / screen_scale

        prev_color = None
        prev_width = None

        for idx in range(len(data)):
            cmd = data[idx]
            if isinstance(cmd, Move):
                continue

            is_sel = idx in self._edit_state.selected_segments
            is_hov = idx == self._edit_state.hovered_segment

            if is_sel:
                color, width = selected_color, selected_width
            elif is_hov:
                color, width = hovered_color, hovered_width
            else:
                color, width = default_color, default_width

            if color != prev_color or width != prev_width:
                ctx.set_source_rgba(*color)
                ctx.set_line_width(width)
                prev_color = color
                prev_width = width

            _draw_segment(ctx, data, idx)
            ctx.stroke()

        ctx.restore()

        self._draw_nodes_and_handles(ctx, screen_transform)

        if self._edit_state.frame_start and self._edit_state.frame_end:
            self._draw_selection_frame(ctx, screen_transform)

    def _shown_nodes(self) -> list[int]:
        state = self._edit_state
        if not state:
            return []
        return visible_nodes(
            state.geometry, state.selected_segments, state.selected_node
        )

    def _shown_handles(self) -> list[Handle]:
        state = self._edit_state
        if not state:
            return []
        return visible_handles(
            state.geometry, state.selected_segments, state.selected_node
        )

    def _draw_nodes_and_handles(self, ctx: cairo.Context, screen_transform):
        state = self._edit_state
        if not state:
            return
        data = state.geometry.data

        def to_screen(point):
            return screen_transform.transform_point(point)

        draw_handles(ctx, to_screen, self._shown_handles())
        draw_nodes(
            ctx, to_screen, data, self._shown_nodes(), state.selected_node
        )

    def _draw_selection_frame(self, ctx, screen_transform):
        if not self._edit_state:
            return
        fs = self._edit_state.frame_start
        fe = self._edit_state.frame_end
        if fs is None or fe is None:
            return
        s1 = screen_transform.transform_point(fs)
        s2 = screen_transform.transform_point(fe)
        ctx.save()
        ctx.set_source_rgba(0.2, 0.5, 0.8, 0.3)
        fx, fy = min(s1[0], s2[0]), min(s1[1], s2[1])
        fw, fh = abs(s2[0] - s1[0]), abs(s2[1] - s1[1])
        ctx.rectangle(fx, fy, fw, fh)
        ctx.fill_preserve()
        ctx.set_source_rgb(0.2, 0.5, 0.8)
        ctx.set_line_width(1.0)
        ctx.set_dash((4, 4))
        ctx.stroke()
        ctx.restore()

    def _local_tolerance(self, pixels: float) -> tuple[float, float]:
        """A screen distance in pixels, in boundary units per axis."""
        work_surface = cast("WorkSurface", self.canvas)
        ppm_x, ppm_y = work_surface.get_view_scale()
        world_w, world_h = self.data.size
        if min(ppm_x, ppm_y, world_w, world_h) < 1e-9:
            return (0.0, 0.0)
        return (pixels / (ppm_x * world_w), pixels / (ppm_y * world_h))

    def _hit_test_node_or_handle(
        self, world_x: float, world_y: float
    ) -> int | Handle | None:
        local = self._world_to_local(world_x, world_y)
        if not self._edit_state or not self.canvas or local is None:
            return None
        tolerance = self._local_tolerance(NODE_HIT_PX)
        handle = nearest(
            handle_positions(self._shown_handles()), local, tolerance
        )
        if isinstance(handle, Handle):
            return handle
        data = self._edit_state.geometry.data
        node = nearest(
            node_positions(data, self._shown_nodes()), local, tolerance
        )
        return node if isinstance(node, int) else None

    def _hit_test_segment(self, world_x: float, world_y: float) -> int | None:
        if not self._edit_state or not self.canvas:
            return None

        work_surface = cast("WorkSurface", self.canvas)
        ppm_x, _ = work_surface.get_view_scale()
        if ppm_x < 1e-9:
            return None

        try:
            inv_world = self.get_world_transform().invert()
            local_x, local_y = inv_world.transform_point((world_x, world_y))
        except np.linalg.LinAlgError:
            return None

        world_w, world_h = self.data.size
        if world_w < 1e-9 or world_h < 1e-9:
            return None

        threshold_01 = CONTOUR_HIT_THRESHOLD_PX / (ppm_x * world_w)
        threshold_sq = threshold_01 * threshold_01

        result = self._edit_state.geometry.find_closest_point(local_x, local_y)
        if result is None:
            return None

        seg_idx, t, closest_pt = result
        dx = local_x - closest_pt[0]
        dy = local_y - closest_pt[1]
        if dx * dx + dy * dy <= threshold_sq:
            self._edit_state.hovered_t = t
            return seg_idx
        return None

    def _segments_in_frame(
        self, x1: float, y1: float, x2: float, y2: float
    ) -> set[int]:
        if not self._edit_state:
            return set()
        return set(self._edit_state.geometry.segments_in_frame(x1, y1, x2, y2))

    def _world_to_local(
        self, wx: float, wy: float
    ) -> tuple[float, float] | None:
        try:
            inv = self.get_world_transform().invert()
            return inv.transform_point((wx, wy))
        except np.linalg.LinAlgError:
            return None

    def handle_edit_press(
        self, world_x: float, world_y: float, n_press: int = 1
    ) -> bool:
        if not self._edit_state:
            return False

        if n_press >= 2:
            return False

        target = self._hit_test_node_or_handle(world_x, world_y)
        if target is not None:
            self._start_node_drag(target)
            return True

        self._edit_state.selected_node = None
        hit = self._hit_test_segment(world_x, world_y)

        if hit is None:
            local = self._world_to_local(world_x, world_y)
            if local is not None:
                self._edit_state.frame_start = local
                self._edit_state.frame_end = local
                self._edit_state.frame_drag_start_world = (
                    world_x,
                    world_y,
                )
            return True

        shift_pressed = self.canvas._shift_pressed if self.canvas else False

        if shift_pressed:
            if hit in self._edit_state.selected_segments:
                self._edit_state.selected_segments.discard(hit)
            else:
                self._edit_state.selected_segments.add(hit)
        else:
            self._edit_state.selected_segments = {hit}

        if self.canvas:
            self.canvas.queue_draw()
        return True

    def _start_node_drag(self, target: int | Handle) -> None:
        state = self._edit_state
        if not state:
            return
        if isinstance(target, Handle):
            state.drag = NodeDrag(
                target.index, state.geometry, handle=target.which
            )
        else:
            state.selected_node = target
            state.drag = NodeDrag(target, state.geometry)
        state.frame_drag_start_world = None
        if self.canvas:
            self.canvas.queue_draw()

    def _drag_point(self, world_dx: float, world_dy: float):
        """The dragged point's new position in boundary space."""
        state = self._edit_state
        if not state or not state.drag or not self.canvas:
            return None
        drag = state.drag
        data = drag.original.data
        cmd = data[drag.index]
        if drag.handle == 1:
            start = (cmd.control1[0], cmd.control1[1])
        elif drag.handle == 2:
            start = (cmd.control2[0], cmd.control2[1])
        else:
            start = (cmd.end[0], cmd.end[1])
        transform = self.get_world_transform()
        wx, wy = transform.transform_point(start)
        return self._world_to_local(wx + world_dx, wy + world_dy)

    def _preview_drag(self, world_dx: float, world_dy: float) -> None:
        state = self._edit_state
        point = self._drag_point(world_dx, world_dy)
        if not state or not state.drag or point is None:
            return
        drag = state.drag
        x, y = point
        if drag.handle is None:
            state.geometry, _ = drag.original.move_node(drag.index, x, y)
        else:
            state.geometry = drag.original.move_handle(
                drag.index, drag.handle, x, y
            )
        drag.moved = True
        if self.canvas:
            self.canvas.queue_draw()

    def _commit_drag(self) -> None:
        state = self._edit_state
        if not state or not state.drag:
            return
        drag = state.drag
        state.drag = None
        if not drag.moved:
            return
        cmd = state.geometry.data[drag.index]
        node_edit = self._node_edit()
        if drag.handle is None:
            x, y = cmd.end[0], cmd.end[1]
            index = node_edit.move_node(self.data, drag.index, x, y)
            self._resnapshot(selected_node=index)
            return
        control = cmd.control1 if drag.handle == 1 else cmd.control2
        node_edit.move_handle(
            self.data, drag.index, drag.handle, control[0], control[1]
        )
        self._resnapshot(selected_node=state.selected_node)

    def _resnapshot(
        self, selected_node: int | None = None, keep_segments: bool = True
    ) -> None:
        """Takes the edited boundaries as the new edit state."""
        boundaries = self.data.boundaries
        if boundaries is None or boundaries.is_empty():
            self.clear_all_ops_caches()
            if self.canvas:
                self.canvas.leave_edit_mode()
            return
        selected: set[int] = set()
        if keep_segments and self._edit_state:
            selected = self._edit_state.selected_segments
        self._edit_state = VectorEditState(boundaries)
        data = boundaries.data
        self._edit_state.selected_segments = {
            i for i in selected if i < len(data)
        }
        if selected_node is not None and selected_node < len(data):
            self._edit_state.selected_node = selected_node
        if self.canvas:
            self.canvas.queue_draw()

    def handle_edit_drag(self, world_dx: float, world_dy: float):
        if not self._edit_state or not self.canvas:
            return
        if self._edit_state.drag is not None:
            self._preview_drag(world_dx, world_dy)
            return
        if self._edit_state.frame_drag_start_world is None:
            return

        swx, swy = self._edit_state.frame_drag_start_world
        cur_wx = swx + world_dx
        cur_wy = swy + world_dy

        cur_local = self._world_to_local(cur_wx, cur_wy)
        if cur_local is None:
            return

        start_local = self._world_to_local(swx, swy)
        if start_local is None:
            return

        self._edit_state.frame_start = start_local
        self._edit_state.frame_end = cur_local
        self.canvas.queue_draw()

    def handle_edit_release(self, world_x: float, world_y: float):
        if not self._edit_state:
            return
        if self._edit_state.drag is not None:
            self._commit_drag()
            return
        if self._edit_state.frame_start and self._edit_state.frame_end:
            x1, y1 = self._edit_state.frame_start
            x2, y2 = self._edit_state.frame_end
            if abs(x2 - x1) > 1e-9 or abs(y2 - y1) > 1e-9:
                in_frame = self._segments_in_frame(x1, y1, x2, y2)
                shift = self.canvas._shift_pressed if self.canvas else False
                if shift:
                    self._edit_state.selected_segments ^= in_frame
                else:
                    self._edit_state.selected_segments = in_frame
            else:
                if not (self.canvas._shift_pressed if self.canvas else False):
                    self._edit_state.selected_segments.clear()
        self._edit_state.frame_start = None
        self._edit_state.frame_end = None
        self._edit_state.frame_drag_start_world = None
        if self.canvas:
            self.canvas.queue_draw()

    def handle_edit_motion(self, world_x: float, world_y: float) -> bool:
        if not self._edit_state:
            return False

        hit = self._hit_test_segment(world_x, world_y)

        if hit != self._edit_state.hovered_segment:
            self._edit_state.hovered_segment = hit
            if self.canvas:
                self.canvas.queue_draw()
        return True

    def handle_edit_key(self, keyval: int) -> bool:
        if not self._edit_state:
            return False
        if keyval in (Gdk.KEY_i, Gdk.KEY_I):
            self._insert_node_at_hover()
            return True
        if keyval in (Gdk.KEY_c, Gdk.KEY_C):
            self._toggle_selected_curves()
            return True
        if keyval in (Gdk.KEY_Delete, Gdk.KEY_BackSpace):
            self._delete_selection()
            return True
        return False

    def _node_edit(self):
        return cast("WorkSurface", self.canvas).editor.node_edit

    def _insert_node_at_hover(self) -> None:
        state = self._edit_state
        if not state or state.hovered_segment is None:
            return
        index = self._node_edit().insert_node(
            self.data, state.hovered_segment, state.hovered_t
        )
        self._resnapshot(selected_node=index, keep_segments=False)

    def _delete_selection(self) -> None:
        state = self._edit_state
        if not state:
            return
        if state.selected_node is not None:
            index = self._node_edit().delete_node(
                self.data, state.selected_node
            )
            self._resnapshot(selected_node=index, keep_segments=False)
            return
        if not state.selected_segments:
            return
        work_surface = cast("WorkSurface", self.canvas)
        work_surface.editor.edit.delete_segments(
            self.data, state.selected_segments
        )
        self._resnapshot(keep_segments=False)

    def _toggle_selected_curves(self) -> None:
        state = self._edit_state
        if not state or not state.selected_segments:
            return
        data = state.geometry.data
        curve = any(
            not isinstance(data[i], Bezier) for i in state.selected_segments
        )
        self._node_edit().set_segments_curve(
            self.data, state.selected_segments, curve
        )
        self._resnapshot()

    def handle_edit_select_all(self) -> bool:
        if not self._edit_state:
            return False
        data = self._edit_state.geometry.data
        if data is not None:
            self._edit_state.selected_segments = {
                i for i in range(len(data)) if not isinstance(data[i], Move)
            }
        else:
            self._edit_state.selected_segments = set()
        if self.canvas:
            self.canvas.queue_draw()
        return True

    def remove(self):
        """Disconnects signals and removes the element from the canvas."""
        logger.debug(f"Removing WorkPieceElement for '{self.data.name}'")
        self.data.updated.disconnect(self._on_model_content_changed)
        self.data.transform_changed.disconnect(self._on_transform_changed)
        self.view_manager.source_artifact_ready.disconnect(
            self._on_source_artifact_ready
        )
        self.view_manager.view_artifact_updated.disconnect(
            self._on_view_artifact_updated
        )
        self.view_manager.view_artifact_created.disconnect(
            self._on_view_artifact_created
        )
        self.view_manager.generation_finished.disconnect(
            self._on_view_generation_finished
        )
        self.clear_all_ops_caches()
        registry.unregister(self.data.uid)
        super().remove()

    def set_base_image_visible(self, visible: bool):
        """
        Controls the visibility of the base rendered image, while leaving
        ops overlays unaffected.
        """
        if self._base_image_visible != visible:
            self._base_image_visible = visible
            if self.canvas:
                self.canvas.queue_draw()

    def set_ops_visibility(self, step_uid: str, visible: bool):
        """Sets the visibility for a specific step's ops overlay.

        Args:
            step_uid: The unique identifier of the step.
            visible: True to make the ops visible, False to hide them.
        """
        if self._ops_visibility.get(step_uid, True) != visible:
            logger.debug(
                f"Setting ops visibility for step '{step_uid}' to {visible}"
            )
            self._ops_visibility[step_uid] = visible
            self._composited_dirty = True
            self.mark_dirty(ancestors=True)
            super().trigger_update()
            if self.canvas:
                self.canvas.queue_draw()

    def clear_ops_surface(self, step_uid: str):
        """
        Removes the cached ops surface for a step and schedules a
        composite rebuild.

        Called by ``DocumentElement.sync_with_model`` when a step is
        deleted from the workflow.  Must mark the composite dirty so
        the next draw() rebuilds it without the removed step.
        """
        logger.debug(f"Clearing ops surface for step '{step_uid}'")
        self._remove_ops_surface(step_uid)
        self._composited_dirty = True
        self.mark_dirty(ancestors=True)
        super().trigger_update()
        if self.canvas:
            self.canvas.queue_draw()

    def _on_model_content_changed(self, workpiece: WorkPiece):
        """Handler for when the workpiece model's content changes."""
        logger.debug(
            f"Model content changed for '{workpiece.name}', triggering update."
        )
        self._create_or_update_tab_handles()
        self._update_editable_state()
        self.invalidate_and_rerender()

    def _on_transform_changed(
        self, workpiece: WorkPiece, *, old_matrix: Optional["Matrix"] = None
    ):
        """
        Handler for when the workpiece model's transform changes.

        This is the key fix for the blurriness issue. When the transform
        changes, we check if the object's *size* has also changed. If so,
        the buffered raster image is now invalid (it would be stretched and
        blurry), so we must trigger a full update to re-render it cleanly at
        the new resolution.
        """
        if not self.canvas:
            return

        # Check if the size has changed significantly since the last sync.
        # We cannot rely on comparing self.transform vs workpiece.matrix here,
        # because interactive tools update self.transform before the model
        # commits, leading to them being equal when this signal finally fires.
        # However, the cached artifacts/buffers correspond to the *old* size.
        new_w, new_h = workpiece.size
        old_w, old_h = self._last_synced_size

        if abs(new_w - old_w) > 1e-6 or abs(new_h - old_h) > 1e-6:
            self._last_synced_size = (new_w, new_h)
            # Sync the transform immediately
            self.set_transform(workpiece.matrix)
            # Note: We do NOT request view renders here. The pipeline will
            # automatically trigger view rendering when the workpiece
            # artifact is regenerated after the size change.
            super().trigger_update()
        else:
            # Size hasn't changed, just sync the transform
            self.set_transform(workpiece.matrix)

    def _on_source_artifact_ready(
        self,
        sender,
        *,
        step: Step,
        workpiece: WorkPiece,
        handle,
        **kwargs,
    ):
        """
        Signal handler for when source artifact is ready from ViewManager.
        This runs on a background thread, so it schedules the actual work
        on the main thread to prevent UI deadlocks.
        """
        if workpiece is not self.data:
            return

        artifact = cast(WorkPieceArtifact, self.view_manager.store.get(handle))
        GLib.idle_add(
            self._on_source_artifact_ready_main_thread,
            step,
            workpiece,
            artifact,
        )

    def _on_source_artifact_ready_main_thread(
        self,
        step: Step,
        workpiece: WorkPiece,
        artifact: WorkPieceArtifact,
    ):
        """The thread-safe part of the source artifact ready handler."""
        logger.debug(
            f"_on_source_artifact_ready_main_thread called for step "
            f"'{step.uid}'"
        )
        if workpiece is not self.data:
            return

        self._artifact_cache[step.uid] = artifact
        self._update_model_view_cache()

        if self.canvas:
            self.canvas.queue_draw()

    def render_to_surface(
        self, width: int, height: int
    ) -> cairo.ImageSurface | None:
        """Renders the base workpiece content to a new surface."""
        return self.data.render_to_pixels(
            width=width,
            height=height,
            min_stroke_px=MIN_BASE_IMAGE_STROKE_PX,
        )

    def draw(self, ctx: cairo.Context):
        """Draws the element's content and ops overlays.

        The context is already transformed into the element's local 1x1
        Y-UP space.

        Args:
            ctx: The cairo context to draw on.
        """
        # Check if the workpiece depends on a hidden geometry provider
        provider_hidden = False
        if self.data.geometry_provider_uid and self.data.doc:
            provider = self.data.doc.get_asset_by_uid(
                self.data.geometry_provider_uid
            )
            if provider and provider.hidden:
                provider_hidden = True

        if self._base_image_visible and not provider_hidden:
            # This handles the Y-flip for the base image and restores the
            # context, leaving it Y-UP for the next drawing operation.
            super().draw(ctx)

        # Draw Ops (hide during interaction)
        worksurface = cast("WorkSurface", self.canvas) if self.canvas else None
        if not worksurface:
            return

        if worksurface.ops_suppressed:
            return

        # Draw view artifacts (complete, pre-rendered bitmaps)
        world_w, world_h = self.data.size

        if world_w < 1e-9 or world_h < 1e-9:
            return

        if self.data.doc is not None:
            registry.touch(self.data.uid)

            if self._composited_dirty:
                self._rebuild_composited_surface()

            comp_surf = self._composited_surface
            comp_bbox = self._composited_bbox_mm
            if comp_surf is None or comp_bbox is None:
                return

            try:
                view_x, view_y, view_w, view_h = comp_bbox

                if view_w < 1e-9 or view_h < 1e-9:
                    return

                surface_w_px = comp_surf.get_width()
                surface_h_px = comp_surf.get_height()

                ppm_x = surface_w_px / view_w if view_w > 1e-9 else 0
                ppm_y = surface_h_px / view_h if view_h > 1e-9 else 0

                if ppm_x <= 0 or ppm_y <= 0:
                    return

                ctx.save()

                ctx.translate(view_x / world_w, view_y / world_h)
                ctx.scale(
                    surface_w_px / (world_w * ppm_x),
                    surface_h_px / (world_h * ppm_y),
                )
                ctx.translate(0, 1)
                ctx.scale(1, -1)
                ctx.scale(1.0 / surface_w_px, 1.0 / surface_h_px)

                ctx.set_source_surface(comp_surf, 0, 0)
                ctx.get_source().set_filter(cairo.FILTER_NEAREST)
                ctx.paint()

                ctx.restore()
            except cairo.Error as e:
                logger.warning(
                    f"Failed to draw composited ops for "
                    f"'{self.data.name}': {e}"
                )

    def on_travel_visibility_changed(self):
        """Handles changes in travel move visibility."""
        logger.debug("Travel visibility changed. Invalidating composite.")
        self._composited_dirty = True
        self._update_model_view_cache()

        if self.canvas:
            self.canvas.queue_draw()

    def set_tabs_visible_override(self, visible: bool):
        """Sets the global visibility override for tab handles."""
        if self._tabs_visible_override != visible:
            self._tabs_visible_override = visible
            self._update_tab_handle_visibility()

    def _update_tab_handle_visibility(self):
        """Applies the current visibility logic to all tab handles."""
        # A handle is visible if the global toggle is on AND tabs are enabled
        # on the workpiece model.
        is_visible = self._tabs_visible_override and self.data.tabs_enabled
        for handle in self._tab_handles:
            handle.set_visible(is_visible)

    def _create_or_update_tab_handles(self):
        """Creates or replaces TabHandleElements based on the model."""
        # Remove old handles
        for handle in self._tab_handles:
            if handle in self.children:
                self.remove_child(handle)
        self._tab_handles.clear()

        # Determine visibility based on the global override and the model flag
        is_visible = self._tabs_visible_override and self.data.tabs_enabled

        if not self.data.tabs:
            return

        for tab in self.data.tabs:
            handle = TabHandleElement(tab_data=tab, parent=self)
            # The handle is now responsible for its own geometry.
            handle.update_base_geometry()
            handle.update_transform()
            handle.set_visible(is_visible)
            self._tab_handles.append(handle)
            self.add(handle)

    def update_handle_transforms(self):
        """
        Recalculates transforms for all tab handles. This is called on zoom.
        """
        # This method is now only called by the WorkSurface on zoom.
        # The live resize update is handled implicitly by the render pass.
        for handle in self._tab_handles:
            handle.update_transform()
