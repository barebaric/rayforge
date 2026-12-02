import logging
import math
import re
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

# CSS unit conversion to user units. One user unit equals one CSS pixel
# inside an SVG document.
_UNIT_TO_USER = {
    "": 1.0,
    "px": 1.0,
    "pt": 96.0 / 72.0,
    "pc": 16.0,
    "in": 96.0,
    "cm": 96.0 / 2.54,
    "mm": 96.0 / 25.4,
}

_LENGTH_RE = re.compile(
    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Z]*)\s*"
)
_TRANSFORM_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")


def _parse_length(raw: str) -> float | None:
    """Parses an SVG length into user units, or returns None."""
    match = _LENGTH_RE.fullmatch(raw)
    if not match:
        return None
    factor = _UNIT_TO_USER.get(match.group(2).lower())
    if factor is None:
        return None
    return float(match.group(1)) * factor


def _style_property(element: ET.Element, name: str) -> str | None:
    """Returns a property from the element's inline style attribute."""
    style = element.get("style")
    if not style:
        return None
    for declaration in style.split(";"):
        key, separator, value = declaration.partition(":")
        if separator and key.strip().lower() == name:
            return value.strip()
    return None


def _set_style_property(element: ET.Element, name: str, value: str) -> bool:
    """Rewrites a property in the inline style, if it is declared."""
    style = element.get("style")
    if not style:
        return False
    declarations = style.split(";")
    for index, declaration in enumerate(declarations):
        key, separator, _ = declaration.partition(":")
        if separator and key.strip().lower() == name:
            declarations[index] = f"{key.strip()}:{value}"
            element.set("style", ";".join(declarations))
            return True
    return False


def _read_stroke_width(element: ET.Element) -> tuple[float | None, bool]:
    """
    Reads the element's own stroke width.

    Returns ``(value, declared)``. ``declared`` is false when the element
    has no stroke width of its own and inherits the parent's. ``value``
    is None when a declared length uses a unit that cannot be compared
    with user units.
    """
    raw = _style_property(element, "stroke-width")
    if raw is None:
        raw = element.get("stroke-width")
    if raw is None:
        return None, False
    return _parse_length(raw), True


def _write_stroke_width(element: ET.Element, value: float) -> None:
    """Writes a stroke width without changing how it is declared."""
    text = f"{value:.6g}"
    if not _set_style_property(element, "stroke-width", text):
        element.set("stroke-width", text)


def _transform_scale(transform: str | None) -> float:
    """Approximates the uniform scale factor of an SVG transform list."""
    if not transform:
        return 1.0
    scale = 1.0
    for raw_name, raw_args in _TRANSFORM_RE.findall(transform):
        try:
            args = [
                float(part)
                for part in re.split(r"[\s,]+", raw_args.strip())
                if part
            ]
        except ValueError:
            continue
        name = raw_name.lower()
        if name == "scale" and args:
            sx = args[0]
            sy = args[1] if len(args) > 1 else sx
            scale *= math.sqrt(abs(sx * sy))
        elif name == "matrix" and len(args) == 6:
            a, b, c, d = args[:4]
            scale *= math.sqrt(abs(a * d - b * c))
    return scale


def _viewbox_size(root: ET.Element) -> tuple[float, float] | None:
    """Returns the root viewBox size in user units, if present."""
    raw = root.get("viewBox")
    if not raw:
        return None
    try:
        values = [float(part) for part in re.split(r"[\s,]+", raw.strip())]
    except ValueError:
        return None
    if len(values) != 4 or values[2] <= 0 or values[3] <= 0:
        return None
    return values[2], values[3]


def _clamp_stroke_widths(
    root: ET.Element,
    width_px: int,
    height_px: int,
    min_stroke_px: float,
) -> None:
    """
    Raises stroke widths so that none renders below *min_stroke_px*.

    The image is rasterized at the given pixel size, so the minimum is
    converted from output pixels to root user units. Nested transforms
    are taken into account approximately, using the scale part of each
    transform.
    """
    viewbox = _viewbox_size(root)
    units_per_px = 1.0
    if viewbox is not None:
        factors = []
        if width_px > 0:
            factors.append(viewbox[0] / width_px)
        if height_px > 0:
            factors.append(viewbox[1] / height_px)
        if factors:
            units_per_px = max(factors)
    min_width = min_stroke_px * units_per_px

    def walk(
        element: ET.Element, inherited: float | None, parent_scale: float
    ) -> None:
        scale = parent_scale * _transform_scale(element.get("transform"))
        safe_scale = scale if scale > 1e-9 else 1.0
        value, declared = _read_stroke_width(element)
        if declared:
            if value is not None:
                clamped = max(value, min_width / safe_scale)
                if clamped > value:
                    _write_stroke_width(element, clamped)
                inherited = clamped
            else:
                inherited = None
        elif inherited is not None and inherited * safe_scale < min_width:
            inherited = min_width / safe_scale
            _write_stroke_width(element, inherited)
        for child in element:
            walk(child, inherited, scale)

    walk(root, 1.0, 1.0)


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
                spec = segment.vectorization_spec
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
                    segment.vectorization_spec, TraceSpec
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
        min_stroke_px: float = 0.0,
        **kwargs,
    ) -> pyvips.Image | None:
        """
        Renders raw SVG data to a pyvips Image by setting its pixel dimensions.
        Expects data to be pre-trimmed for content.
        Can optionally filter by layer IDs if 'visible_layer_ids' is passed.
        Can optionally override the viewBox if 'viewbox' is passed
        (x, y, w, h).
        If 'min_stroke_px' is positive, stroke widths are raised so that
        no stroke renders thinner than that many output pixels.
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

            # Run after the root style replacement above, so clamped
            # widths survive when the root declares them inline.
            if min_stroke_px > 0:
                _clamp_stroke_widths(root, width, height, min_stroke_px)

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
