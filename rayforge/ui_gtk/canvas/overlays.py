from __future__ import annotations

import math
from typing import (
    TYPE_CHECKING,
    Any,
)

import cairo
from gi.repository import Gdk
from raygeo.geo import Matrix

from ...core.color import ColorRGBA
from ..icons import get_icon_pixbuf
from .region import (
    CORNER_RESIZE_HANDLES,
    MIDDLE_RESIZE_HANDLES,
    MOVE_HANDLES,
    RESIZE_HANDLES,
    ROTATE_HANDLES,
    ROTATE_SHEAR_HANDLES,
    ElementRegion,
)

if TYPE_CHECKING:
    from .canvas import CanvasElement, MultiSelectionGroup, SelectionMode

_DEFAULT_HANDLE_COLOR: ColorRGBA = (0.2, 0.5, 0.8, 1.0)
_DEFAULT_HANDLE_COLOR_HOVER: ColorRGBA = (0.3, 0.6, 0.9, 1.0)

#: Color and dash pattern of the frame that marks a hovered item.
_HOVER_FRAME_COLOR: ColorRGBA = (0.5, 0.7, 1.0, 0.9)
_HOVER_FRAME_DASH: tuple[float, float] = (4.0, 2.0)

#: How far outside its bounds a selected item's hover frame is drawn, so
#: the frame stays visible beside the selection frame at the bounds.
_HOVER_FRAME_SELECTED_OUTSET_PX = 3.0

_move_gizmo_pixbuf = None


def _get_move_gizmo_pixbuf(size: int = 24):
    """Returns a cached pixbuf for the move-symbolic icon."""
    global _move_gizmo_pixbuf
    if _move_gizmo_pixbuf is None:
        _move_gizmo_pixbuf = get_icon_pixbuf("move-symbolic", size)
    return _move_gizmo_pixbuf


def _handle_colors(
    base_color: ColorRGBA | None,
    is_hovered: bool,
) -> ColorRGBA:
    if base_color:
        r, g, b, _ = base_color
        if is_hovered:
            return (
                min(r + 0.15, 1.0),
                min(g + 0.15, 1.0),
                min(b + 0.15, 1.0),
                0.9,
            )
        return (r, g, b, 0.7)
    if is_hovered:
        return (*_DEFAULT_HANDLE_COLOR_HOVER[:3], 0.9)
    return (*_DEFAULT_HANDLE_COLOR[:3], 0.7)


def _draw_quad_handle(
    ctx: cairo.Context,
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
    is_hovered: bool,
    color: ColorRGBA | None = None,
):
    """Draws a quadrilateral handle given four screen-space points."""
    ctx.set_source_rgba(*_handle_colors(color, is_hovered))

    ctx.move_to(*p1)
    ctx.line_to(*p2)
    ctx.line_to(*p3)
    ctx.line_to(*p4)
    ctx.close_path()
    ctx.fill()


def _draw_square_handle(
    ctx: cairo.Context,
    width: float,
    height: float,
    is_hovered: bool,
    color: ColorRGBA | None = None,
):
    """Draws a square handle. Uses the smaller of width/height for size."""
    size = min(width, height)
    ctx.set_source_rgba(*_handle_colors(color, is_hovered))

    half_size = size / 2
    ctx.rectangle(-half_size, -half_size, size, size)
    ctx.fill()


def _draw_rectangle_handle(
    ctx: cairo.Context,
    width: float,
    height: float,
    is_hovered: bool,
    color: ColorRGBA | None = None,
):
    """Draws a rectangular handle, perfect for stretched edge handles."""
    ctx.set_source_rgba(*_handle_colors(color, is_hovered))

    ctx.rectangle(-width / 2, -height / 2, width, height)
    ctx.fill()


def _draw_arc_handle(
    ctx: cairo.Context,
    width: float,
    height: float,
    is_hovered: bool,
    color: ColorRGBA | None = None,
):
    """Draws a rotation arc handle. Uses average of width/height for size."""
    size = (width + height) / 2.0
    c = _handle_colors(color, is_hovered)
    if not color:
        c = (*c[:3], 0.95 if is_hovered else 0.8)

    ctx.set_source_rgba(*c)
    ctx.set_line_width(2.0)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    radius = size * 0.5
    start_angle, end_angle = math.radians(45), math.radians(-45)
    ctx.arc_negative(0, 0, radius, start_angle, end_angle)

    def draw_arrowhead(point_angle: float, is_start_arrow: bool):
        arrow_len, arrow_width = size * 0.18, size * 0.2
        ctx.save()
        px = radius * math.cos(point_angle)
        py = radius * math.sin(point_angle)
        ctx.translate(px, py)
        tangent = point_angle - math.pi / 2.0
        ctx.rotate(tangent + (math.pi if is_start_arrow else 0))
        ctx.move_to(0, 0)

        if is_start_arrow:
            ctx.line_to(-arrow_len, -arrow_width * 0.9)
            ctx.move_to(0, 0)
            ctx.line_to(-arrow_len * 0.9, arrow_width * 1.2)
        else:
            ctx.line_to(-arrow_len * 0.9, -arrow_width * 1.2)
            ctx.move_to(0, 0)
            ctx.line_to(-arrow_width, arrow_len * 0.9)
        ctx.restore()

    draw_arrowhead(start_angle, True)
    draw_arrowhead(end_angle, False)
    ctx.stroke()


def _draw_arrow_handle(
    ctx: cairo.Context,
    width: float,
    height: float,
    is_hovered: bool,
    color: ColorRGBA | None = None,
):
    """Draws a bidirectional arrow. Uses average of width/height for size."""
    size = (width + height) / 2.0
    ctx.set_source_rgba(*_handle_colors(color, is_hovered))

    ctx.set_line_width(2.0)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    length, arrow_size = size * 0.4, size * 0.25

    ctx.move_to(-length, 0)
    ctx.line_to(length, 0)
    ctx.move_to(length, 0)
    ctx.line_to(length - arrow_size, -arrow_size * 0.7)
    ctx.move_to(length, 0)
    ctx.line_to(length - arrow_size, arrow_size * 0.7)
    ctx.move_to(-length, 0)
    ctx.line_to(-length + arrow_size, -arrow_size * 0.7)
    ctx.move_to(-length, 0)
    ctx.line_to(-length + arrow_size, arrow_size * 0.7)
    ctx.stroke()


def _draw_move_gizmo(
    ctx: cairo.Context,
    width: float,
    height: float,
    is_hovered: bool,
    color: ColorRGBA | None = None,
):
    """Draws a rounded square rotated 45 degrees (diamond) with the
    move-symbolic icon centered on it, axis-aligned."""
    size = min(width, height)
    diamond_side = size / math.sqrt(2)
    radius = diamond_side * 0.2

    ctx.save()
    ctx.rotate(math.radians(45))
    ctx.set_source_rgba(*_handle_colors(color, is_hovered))
    half = diamond_side / 2
    path_rounded_square(ctx, -half, -half, diamond_side, diamond_side, radius)
    ctx.fill()
    ctx.restore()

    pixbuf = _get_move_gizmo_pixbuf()
    if pixbuf is not None:
        icon_size = size * 0.65
        pb_w = pixbuf.get_width()
        pb_h = pixbuf.get_height()
        ctx.save()
        ctx.scale(icon_size / pb_w, icon_size / pb_h)
        Gdk.cairo_set_source_pixbuf(ctx, pixbuf, -pb_w / 2, -pb_h / 2)
        ctx.get_source().set_filter(cairo.FILTER_BILINEAR)
        ctx.set_operator(cairo.OPERATOR_DEST_OUT)
        ctx.paint()
        ctx.restore()


def path_rounded_square(
    ctx: cairo.Context,
    x: float,
    y: float,
    w: float,
    h: float,
    r: float,
):
    """Draws a rounded-rectangle path centered at origin coordinates."""
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


_ARC_HANDLE_BASE_ANGLES_DEG = {
    ElementRegion.ROTATE_TOP_RIGHT: 315,
    ElementRegion.ROTATE_TOP_LEFT: 225,
    ElementRegion.ROTATE_BOTTOM_LEFT: 135,
    ElementRegion.ROTATE_BOTTOM_RIGHT: 45,
}

HANDLE_DRAW_INFO: dict[ElementRegion, dict[str, Any]] = {
    region: {
        "draw": _draw_square_handle,
        "get_angle": lambda t, r: t.get_x_axis_angle(),
    }
    for region in CORNER_RESIZE_HANDLES
}
HANDLE_DRAW_INFO.update(
    {
        ElementRegion.TOP_MIDDLE: {
            "draw": _draw_rectangle_handle,
            "get_angle": lambda t, r: t.get_x_axis_angle(),
        },
        ElementRegion.BOTTOM_MIDDLE: {
            "draw": _draw_rectangle_handle,
            "get_angle": lambda t, r: t.get_x_axis_angle(),
        },
        ElementRegion.MIDDLE_LEFT: {
            "draw": _draw_rectangle_handle,
            "get_angle": lambda t, r: t.get_y_axis_angle(),
            "swap_dims": True,
        },
        ElementRegion.MIDDLE_RIGHT: {
            "draw": _draw_rectangle_handle,
            "get_angle": lambda t, r: t.get_y_axis_angle(),
            "swap_dims": True,
        },
    }
)
HANDLE_DRAW_INFO.update(
    {
        region: {
            "draw": _draw_arc_handle,
            "get_angle": lambda t, r: (
                t.get_rotation() + _ARC_HANDLE_BASE_ANGLES_DEG[r]
            ),
        }
        for region in ROTATE_HANDLES
    }
)
HANDLE_DRAW_INFO.update(
    {
        ElementRegion.SHEAR_TOP: {
            "draw": _draw_arrow_handle,
            "get_angle": lambda t, r: t.get_x_axis_angle(),
        },
        ElementRegion.SHEAR_BOTTOM: {
            "draw": _draw_arrow_handle,
            "get_angle": lambda t, r: t.get_x_axis_angle(),
        },
        ElementRegion.SHEAR_LEFT: {
            "draw": _draw_arrow_handle,
            "get_angle": lambda t, r: t.get_y_axis_angle(),
            "swap_dims": True,
        },
        ElementRegion.SHEAR_RIGHT: {
            "draw": _draw_arrow_handle,
            "get_angle": lambda t, r: t.get_y_axis_angle(),
            "swap_dims": True,
        },
        ElementRegion.MOVE: {
            "draw": _draw_move_gizmo,
            "get_angle": lambda t, r: 0.0,
        },
    }
)


def render_hover_frame(
    ctx: cairo.Context,
    transform_to_screen: Matrix,
    selected: bool = False,
) -> None:
    """
    Draws the dashed frame that marks a hovered canvas item.

    The frame is drawn in screen space, so it keeps a constant
    one-pixel width at any zoom. A selected item already carries its own
    selection frame at its bounds, so its hover frame is drawn just
    outside that frame rather than landing on top of it.

    Args:
        ctx: The cairo context. It may be transformed; the frame is
            drawn in screen space regardless.
        transform_to_screen: Transforms the item's local unit square to
            screen space.
        selected: Whether the item is selected, which moves the frame
            outside its bounds.
    """
    if transform_to_screen.has_zero_scale():
        return

    # Expanding the local square before transforming keeps the frame the
    # same distance outside the item however the item is rotated.
    outset = _HOVER_FRAME_SELECTED_OUTSET_PX if selected else 0.0
    abs_scale_x, abs_scale_y = transform_to_screen.get_abs_scale()
    avg_scale = max((abs_scale_x + abs_scale_y) / 2.0, 1e-9)
    low = -outset / avg_scale
    high = 1.0 + outset / avg_scale
    local_corners = [(low, low), (high, low), (high, high), (low, high)]
    screen_corners = [
        transform_to_screen.transform_point(p) for p in local_corners
    ]

    ctx.save()
    ctx.identity_matrix()
    ctx.set_source_rgba(*_HOVER_FRAME_COLOR)
    ctx.set_line_width(1.0)
    ctx.set_dash(_HOVER_FRAME_DASH)

    # For crisp lines, it is best to draw on the half-pixel grid.
    start_x, start_y = screen_corners[0]
    ctx.move_to(round(start_x) + 0.5, round(start_y) + 0.5)
    for x, y in screen_corners[1:]:
        ctx.line_to(round(x) + 0.5, round(y) + 0.5)

    ctx.close_path()
    ctx.stroke()
    ctx.restore()


def render_selection_frame(
    ctx: cairo.Context,
    target: CanvasElement | MultiSelectionGroup,
    transform_to_screen: Matrix,
):
    """
    Draws the dashed selection frame for a target.

    Args:
        ctx: The cairo context (in screen space).
        target: The CanvasElement or MultiSelectionGroup to draw frame for.
        transform_to_screen: The matrix to transform from local to screen.
    """
    ctx.save()
    # Use the body region so flat elements get the same minimum-thickness
    # frame that their handles and hit area use.
    sx, sy = transform_to_screen.get_abs_scale()
    is_flipped = transform_to_screen.is_flipped()
    scale_compensation = (sx, -sy if is_flipped else sy)
    bx, by, w, h = target.get_region_rect(
        ElementRegion.BODY, 0.0, scale_compensation
    )
    corners_local = [(bx, by), (bx + w, by), (bx + w, by + h), (bx, by + h)]
    corners_screen = [
        transform_to_screen.transform_point(p) for p in corners_local
    ]

    # Draw the dashed outline connecting the screen-space corners.
    # Line width and dash pattern are now in fixed pixels.
    ctx.set_source_rgb(0.4, 0.4, 0.4)
    ctx.set_line_width(1.0)
    ctx.set_dash((5, 5))

    ctx.move_to(*corners_screen[0])
    ctx.line_to(*corners_screen[1])
    ctx.line_to(*corners_screen[2])
    ctx.line_to(*corners_screen[3])
    ctx.close_path()
    ctx.stroke()
    ctx.restore()


def _render_handles(
    ctx: cairo.Context,
    target: CanvasElement | MultiSelectionGroup,
    transform_to_screen: Matrix,
    regions: list[ElementRegion],
    hovered_region: ElementRegion,
    base_handle_size: float,
    scale_compensation: tuple[float, float],
    color: ColorRGBA | None = None,
):
    sx_abs, sy_abs = transform_to_screen.get_abs_scale()

    for region in regions:
        # Resize handles must be drawn as transformed quads to
        # account for shear. Rotate/Shear handles are glyphs that are only
        # rotated to align with the frame.
        if region in RESIZE_HANDLES:
            lx, ly, lw, lh = target.get_region_rect(
                region, base_handle_size, scale_compensation
            )
            if lw <= 0 or lh <= 0:
                continue

            # Get the 4 corners of the handle's rectangle in local space
            corners_local = [
                (lx, ly),
                (lx + lw, ly),
                (lx + lw, ly + lh),
                (lx, ly + lh),
            ]
            # Transform them to screen space to get the final skewed quad
            corners_screen = [
                transform_to_screen.transform_point(p) for p in corners_local
            ]
            _draw_quad_handle(
                ctx,
                *corners_screen,
                is_hovered=(region == hovered_region),
                color=color,
            )
        else:  # Rotate or Shear handles
            draw_info = HANDLE_DRAW_INFO.get(region)
            if not draw_info:
                continue

            lx, ly, lw, lh = target.get_region_rect(
                region, base_handle_size, scale_compensation
            )
            if lw <= 0 or lh <= 0:
                continue

            center_local = (lx + lw / 2, ly + lh / 2)
            screen_x, screen_y = transform_to_screen.transform_point(
                center_local
            )
            angle_rad = math.radians(
                draw_info["get_angle"](transform_to_screen, region)
            )

            screen_width = lw * sx_abs
            screen_height = lh * sy_abs

            draw_w, draw_h = screen_width, screen_height
            if draw_info.get("swap_dims", False):
                draw_w, draw_h = screen_height, screen_width

            ctx.save()
            ctx.translate(screen_x, screen_y)
            ctx.rotate(angle_rad)
            draw_info["draw"](
                ctx,
                draw_w,
                draw_h,
                is_hovered=(region == hovered_region),
                color=color,
            )
            ctx.restore()


def render_selection_handles(
    ctx: cairo.Context,
    target: CanvasElement | MultiSelectionGroup,
    transform_to_screen: Matrix,
    mode: SelectionMode,
    hovered_region: ElementRegion,
    base_handle_size: float,
    with_labels: bool = False,
    color: ColorRGBA | None = None,
):
    """
    Renders selection handles for a target based on the current interaction
    mode.

    This function understands the application logic (modes, regions) but is
    "dumb" regarding transformations; it requires a pre-computed matrix to
    map the target's local coordinates to the screen.

    Args:
        ctx: The cairo context (in screen space).
        target: The CanvasElement or MultiSelectionGroup to draw handles for.
        transform_to_screen: The matrix to transform from local to screen.
        mode: The current SelectionMode.
        hovered_region: The currently hovered region, for hover effects.
        base_handle_size: The base pixel size for the handles.
        with_labels: If True, draws debug text labels on the handles.
        color: Optional ColorRGBA to color handles. Defaults to blue.
    """
    from .canvas import SelectionMode  # Avoid circular import at module level

    sx_abs, sy_abs = transform_to_screen.get_abs_scale()
    is_view_flipped = transform_to_screen.is_flipped()
    scale_compensation = (sx_abs, -sy_abs if is_view_flipped else sy_abs)

    # Determine regions to draw
    regions_to_draw = []
    if mode == SelectionMode.RESIZE:
        regions_to_draw.extend(CORNER_RESIZE_HANDLES)
        if hovered_region in MIDDLE_RESIZE_HANDLES:
            regions_to_draw.append(hovered_region)

    elif mode == SelectionMode.ROTATE_SHEAR:
        regions_to_draw.extend(ROTATE_SHEAR_HANDLES)

    # The move gizmo is always drawn regardless of the selection mode.
    if mode != SelectionMode.NONE:
        regions_to_draw.extend(MOVE_HANDLES)

    if regions_to_draw:
        _render_handles(
            ctx,
            target,
            transform_to_screen,
            regions_to_draw,
            hovered_region,
            base_handle_size,
            scale_compensation,
            color=color,
        )

    if with_labels:
        _render_debug_labels(
            ctx,
            target,
            transform_to_screen,
            regions_to_draw,
            base_handle_size,
            scale_compensation,
        )


def _render_debug_labels(
    ctx, target, transform, regions, base_size, scale_comp
):
    """Helper to draw debug text labels on handles."""
    _region_letters = {
        r: chr(ord("A") + i)
        for i, r in enumerate(RESIZE_HANDLES | ROTATE_SHEAR_HANDLES)
    }
    ctx.save()
    ctx.set_source_rgb(1, 0, 0)
    ctx.select_font_face(
        "Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD
    )
    ctx.set_font_size(10)
    for region in regions:
        letter = _region_letters.get(region)
        if not letter:
            continue
        lx, ly, lw, lh = target.get_region_rect(region, base_size, scale_comp)
        sx, sy = transform.transform_point((lx + lw / 2, ly + lh / 2))
        ext = ctx.text_extents(letter)
        ctx.move_to(
            sx - (ext.width / 2 + ext.x_bearing),
            sy - (ext.height / 2 + ext.y_bearing),
        )
        ctx.show_text(letter)
    ctx.restore()
