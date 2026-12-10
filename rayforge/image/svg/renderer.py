import logging
import warnings
from typing import TYPE_CHECKING, Optional
from xml.etree import ElementTree as ET

from raygeo.formats.svg import filter_svg_by_color
from raygeo.formats.svg.color import ColorAttr
from raygeo.geo.types import Rect

from ...core.vectorization_spec import LayerSource, PassthroughSpec, TraceSpec
from ..base_renderer import Renderer, RenderSpecification
from .svg_fallback import (
    SVG_LOAD_AVAILABLE,
    cairo_surface_to_vips,
    render_svg_to_cairo,
)
from .svgutil import filter_svg_layers

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    import pyvips

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ...core.source_asset_segment import SourceAssetSegment
    from ...core.workpiece import RenderContext
    from ...image.structures import ImportResult


class SvgRenderer(Renderer):
    """Renders SVG data."""

    def compute_render_spec(
        self,
        segment: Optional["SourceAssetSegment"],
        target_size: tuple[int, int],
        source_context: "RenderContext",
    ) -> "RenderSpecification":
        """
        Calculates the render specification for an SVG source. This method
        populates the kwargs with `viewbox` or `visible_layer_ids` as needed.
        """
        kwargs = {}
        target_width, target_height = target_size

        # A segment is required for any special SVG handling.
        if segment:
            # Handle layer visibility. Color-layer segments use a color key
            # (e.g. "#ff0000") as their layer id, which does not correspond
            # to any top-level group, so the render is filtered by color
            # instead of by group membership.
            if segment.layer_id:
                spec = segment.import_spec.vectorization
                if (
                    isinstance(spec, PassthroughSpec)
                    and spec.layer_source == LayerSource.COLORS
                ):
                    kwargs["color_key"] = segment.layer_id
                    kwargs["color_attr"] = spec.color_attr
                else:
                    kwargs["visible_layer_ids"] = [segment.layer_id]

            # Handle viewbox cropping for direct vector imports
            if segment.crop_window_px:
                # The upscale-then-crop logic of rasters does not apply to
                # vectors. Instead, we pass a `viewbox` to the renderer, but
                # ONLY if it's a direct vector import (PassthroughSpec). If
                # it's a TraceSpec, we must render the full SVG as a bitmap,
                # so we don't pass a viewbox.
                is_vector = not isinstance(
                    segment.import_spec.vectorization, TraceSpec
                )
                if is_vector:
                    kwargs["viewbox"] = segment.crop_window_px

        return RenderSpecification(
            width=target_width,
            height=target_height,
            data=source_context.data,
            kwargs=kwargs,
            # Vector renders from SVG are pre-masked by their nature;
            # applying a secondary mask based on potentially open-path
            # geometry is incorrect and would hide the content.
            apply_mask=False,
        )

    def render_preview_image(
        self,
        import_result: "ImportResult",
        target_width: int,
        target_height: int,
    ) -> pyvips.Image | None:
        """Renders the SVG source data at the target preview dimensions."""
        if not import_result.payload:
            return None

        source = import_result.payload.source
        # For previews, use the pre-trimmed data if available.
        data_to_render = source.base_render_data or source.original_data
        if not data_to_render:
            return None

        # render_base_image correctly handles setting the width/height on the
        # SVG data before passing it to the vips loader.
        return self.render_base_image(
            data=data_to_render, width=target_width, height=target_height
        )

    def render_base_image(
        self,
        data: bytes,
        width: int,
        height: int,
        visible_layer_ids: list[str] | None = None,
        viewbox: Rect | None = None,
        **kwargs,
    ) -> pyvips.Image | None:
        """
        Renders raw SVG data to a pyvips Image by setting its pixel dimensions.
        Expects data to be pre-trimmed for content.
        Can optionally filter by layer IDs if 'visible_layer_ids' is passed.
        Can optionally override the viewBox if 'viewbox' is passed
        (x, y, w, h).
        """
        if not data:
            return None

        render_data = data
        if visible_layer_ids:
            render_data = filter_svg_layers(data, visible_layer_ids)
        elif kwargs.get("color_key"):
            render_data = filter_svg_by_color(
                data.decode("utf-8", errors="replace"),
                kwargs["color_key"],
                kwargs.get("color_attr") or ColorAttr.ANY,
            ).encode("utf-8")

        if not render_data:
            return None

        try:
            # Modify SVG dimensions for the loader to render at target size
            root = ET.fromstring(render_data)
            root.set("width", f"{width}px")
            root.set("height", f"{height}px")
            root.set("preserveAspectRatio", "none")

            # Allow overriding the viewBox (used for rendering split/cropped
            # vector segments)
            if viewbox:
                vb_x, vb_y, vb_w, vb_h = viewbox
                root.set("viewBox", f"{vb_x} {vb_y} {vb_w} {vb_h}")

            # This causes the content to stretch to fill the width/height
            # instead of scaling proportionally. This is REQUIRED for tracing
            # non-uniformly scaled objects correctly.
            root.set("style", "overflow: visible")

            svg_bytes = ET.tostring(root)

            if SVG_LOAD_AVAILABLE:
                image = pyvips.Image.svgload_buffer(svg_bytes)
            else:
                surface = render_svg_to_cairo(svg_bytes, width, height)
                if not surface:
                    return None
                image = cairo_surface_to_vips(surface)
                if not image:
                    return None

            return image
        except (pyvips.Error, ET.ParseError, ValueError, TypeError):
            return None


SVG_RENDERER = SvgRenderer()
