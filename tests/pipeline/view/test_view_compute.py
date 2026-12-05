import numpy as np
from raygeo.ops import Ops

from rayforge.core.color import ColorSet
from rayforge.pipeline.artifact import (
    RenderContext,
    WorkPieceArtifact,
)
from rayforge.pipeline.view.view_compute import (
    _get_content_bbox,
    calculate_render_dimensions,
    render_workpiece_view_in_process,
)


def create_test_color_set(spec: dict) -> ColorSet:
    """Creates a mock resolved ColorSet for testing without GTK."""
    resolved_data = {}
    for key in spec:
        lut = np.zeros((256, 4), dtype=np.float32)
        if key == "cut":
            lut[:, 0] = np.linspace(0, 1, 256)
            lut[:, 3] = 1.0
        elif key == "engrave":
            lut[:, 0] = np.linspace(0, 1, 256)
            lut[:, 1] = np.linspace(0, 1, 256)
            lut[:, 2] = np.linspace(0, 1, 256)
            lut[:, 3] = 1.0
        resolved_data[key] = lut
    return ColorSet(_data=resolved_data)


def _make_vector_artifact():
    ops = Ops()
    ops.set_power(1.0)
    ops.move_to(5.0, 5.0, 0.0)
    ops.line_to(15.0, 5.0, 0.0)
    ops.line_to(15.0, 15.0, 0.0)
    ops.line_to(5.0, 15.0, 0.0)
    ops.line_to(5.0, 5.0, 0.0)
    return WorkPieceArtifact(
        ops=ops,
        is_scalable=True,
        generation_size=(20, 20),
        generation_id=0,
    )


def _make_texture_artifact():
    ops = Ops()
    for mm_y in range(1, 51):
        power_values = bytearray([128] * 50)
        ops.move_to(0.0, float(mm_y), 0.0)
        ops.scan_to(50.0, float(mm_y), 0.0, power_values=power_values)
    return WorkPieceArtifact(
        ops=ops,
        is_scalable=False,
        generation_size=(50, 50),
        generation_id=0,
    )


# ──────────────────────────────────────────────────────────────────
# render_workpiece_view_in_process
# ──────────────────────────────────────────────────────────────────


def test_render_workpiece_view_vector():
    """Render a vector-only workpiece."""
    artifact = _make_vector_artifact()
    color_set = create_test_color_set({"cut": ("#000", "#F00")})
    context = RenderContext(
        pixels_per_mm=(1.0, 1.0),
        show_travel_moves=False,
        margin_px=1,
        color_set_dict=color_set.to_dict(),
    )

    result = render_workpiece_view_in_process(artifact, context)

    assert result is not None
    bitmap, bbox, wp_size = result
    assert bbox == (5.0, 5.0, 10.0, 10.0)
    assert wp_size == (20, 20)
    assert bitmap.shape[2] == 4
    assert bitmap.shape[0] > 0
    assert bitmap.shape[1] > 0


def test_render_workpiece_view_texture():
    """Render a texture (raster) workpiece."""
    artifact = _make_texture_artifact()
    color_set = create_test_color_set({"engrave": ("#000", "#FFF")})
    context = RenderContext(
        pixels_per_mm=(1.0, 1.0),
        show_travel_moves=False,
        margin_px=0,
        color_set_dict=color_set.to_dict(),
    )

    result = render_workpiece_view_in_process(artifact, context)

    assert result is not None
    bitmap, bbox, wp_size = result
    assert bbox == (0.0, 0.0, 50.0, 50.0)
    assert wp_size == (50, 50)
    assert bitmap.shape[2] == 4
    assert bitmap.shape[0] > 0
    assert bitmap.shape[1] > 0


def test_render_workpiece_view_empty_ops():
    """Empty ops with no texture returns None."""
    ops = Ops()
    artifact = WorkPieceArtifact(
        ops=ops,
        is_scalable=True,
        generation_size=(20.0, 20.0),
        generation_id=0,
    )

    color_set = create_test_color_set({"cut": ("#000", "#F00")})
    context = RenderContext(
        pixels_per_mm=(1.0, 1.0),
        show_travel_moves=False,
        margin_px=0,
        color_set_dict=color_set.to_dict(),
    )

    result = render_workpiece_view_in_process(artifact, context)
    assert result is None


def test_render_workpiece_view_travel_moves_shown():
    """Travel moves are rendered when enabled."""
    ops = Ops()
    ops.set_power(0.0)
    ops.move_to(0.0, 0.0, 0.0)
    ops.line_to(10.0, 0.0, 0.0)
    ops.set_power(1.0)
    ops.line_to(10.0, 10.0, 0.0)
    artifact = WorkPieceArtifact(
        ops=ops,
        is_scalable=True,
        generation_size=(20.0, 20.0),
        generation_id=0,
    )

    color_set = create_test_color_set({"cut": ("#000", "#F00")})
    context = RenderContext(
        pixels_per_mm=(1.0, 1.0),
        show_travel_moves=True,
        margin_px=0,
        color_set_dict=color_set.to_dict(),
    )

    result = render_workpiece_view_in_process(artifact, context)

    assert result is not None
    bitmap, _bbox, _wp_size = result
    assert bitmap.shape[2] == 4


# ──────────────────────────────────────────────────────────────────
# _get_content_bbox
# ──────────────────────────────────────────────────────────────────


def test_get_content_bbox_vector():
    """Content bbox of a vector-only workpiece."""
    artifact = _make_vector_artifact()
    bbox = _get_content_bbox(artifact, show_travel=False)
    assert bbox is not None
    x, y, w, h = bbox
    assert x == 5.0
    assert y == 5.0
    assert w == 10.0
    assert h == 10.0


def test_get_content_bbox_texture():
    """Content bbox of a texture workpiece covers generation_size."""
    artifact = _make_texture_artifact()
    bbox = _get_content_bbox(artifact, show_travel=False)
    assert bbox is not None
    x, y, w, h = bbox
    assert x == 0.0
    assert y == 0.0
    assert w == 50.0
    assert h == 50.0


def test_get_content_bbox_empty():
    """Empty ops with scalable artifact returns None."""
    ops = Ops()
    artifact = WorkPieceArtifact(
        ops=ops,
        is_scalable=True,
        generation_size=(20.0, 20.0),
        generation_id=0,
    )
    bbox = _get_content_bbox(artifact, show_travel=False)
    assert bbox is None


# ──────────────────────────────────────────────────────────────────
# calculate_render_dimensions
# ──────────────────────────────────────────────────────────────────


def test_calculate_render_dimensions():
    """Valid bbox produces valid dimensions."""
    bbox = (0.0, 0.0, 10.0, 10.0)
    color_set = create_test_color_set({"cut": ("#000", "#F00")})
    context = RenderContext(
        pixels_per_mm=(1.0, 1.0),
        show_travel_moves=False,
        margin_px=0,
        color_set_dict=color_set.to_dict(),
    )

    result = calculate_render_dimensions(bbox, context)

    assert result is not None
    width_px, height_px, eff_ppm_x, eff_ppm_y = result
    assert width_px == 10
    assert height_px == 10
    assert eff_ppm_x == 1.0
    assert eff_ppm_y == 1.0


def test_calculate_render_dimensions_invalid():
    """Degenerate bbox returns None."""
    bbox = (0.0, 0.0, 0.0, 0.0)
    color_set = create_test_color_set({"cut": ("#000", "#F00")})
    context = RenderContext(
        pixels_per_mm=(1.0, 1.0),
        show_travel_moves=False,
        margin_px=0,
        color_set_dict=color_set.to_dict(),
    )

    result = calculate_render_dimensions(bbox, context)

    assert result is None


# ──────────────────────────────────────────────────────────────────
# _resolve_color_set precedence
# ──────────────────────────────────────────────────────────────────


def _cut_color_set(hex_color: str) -> dict:
    """A color set whose cut lookup is filled with *hex_color*."""
    from rayforge.core.color import hex_to_rgba
    from rayforge.image.util.srgb import create_lut_from_color

    return ColorSet(
        _data={"cut": create_lut_from_color(hex_to_rgba(hex_color))}
    ).to_dict()


def _color_context(ops_color_mode, *, step=None, workflow=None, laser=None):
    """A render context carrying one color set per uid given."""
    base = create_test_color_set({"travel": ("#FF6600", 0.7)})
    return RenderContext(
        pixels_per_mm=(10.0, 10.0),
        show_travel_moves=False,
        margin_px=0,
        color_set_dict=base.to_dict(),
        laser_color_sets={
            uid: _cut_color_set(color) for uid, color in (laser or {}).items()
        },
        workflow_color_sets={
            uid: _cut_color_set(color)
            for uid, color in (workflow or {}).items()
        },
        step_color_sets={
            uid: _cut_color_set(color) for uid, color in (step or {}).items()
        },
        ops_color_mode=ops_color_mode,
    )


def _cut_of(color_set) -> float:
    """The red channel of the cut lookup's bright end."""
    return float(color_set.get_lut("cut")[255][0])


def test_a_step_color_outranks_its_workflow_color():
    """A step that names a color is drawn in it, not its workflow's."""
    from rayforge.core.config import OpsColorMode
    from rayforge.pipeline.view.view_compute import _resolve_color_set

    context = _color_context(
        OpsColorMode.WORKFLOW,
        step={"step-1": "#ff0000"},
        workflow={"wf-1": "#00ff00"},
    )

    resolved = _resolve_color_set(context, None, "wf-1", "step-1")

    assert _cut_of(resolved) > 0.9


def test_a_step_without_a_color_uses_its_workflow():
    """The workflow's color is the fallback for an uncolored step."""
    from rayforge.core.config import OpsColorMode
    from rayforge.pipeline.view.view_compute import _resolve_color_set

    context = _color_context(
        OpsColorMode.WORKFLOW,
        step={"step-2": "#ff0000"},
        workflow={"wf-1": "#00ff00"},
    )

    resolved = _resolve_color_set(context, None, "wf-1", "step-1")

    assert _cut_of(resolved) < 0.1


def test_the_laser_preference_beats_both_colors():
    """Laser mode is the user asking for laser colors, so it wins.

    A step color must not override an explicit preference, which is what
    makes this a display choice rather than a property of the step.
    """
    from rayforge.core.config import OpsColorMode
    from rayforge.pipeline.view.view_compute import _resolve_color_set

    context = _color_context(
        OpsColorMode.LASER,
        step={"step-1": "#ff0000"},
        workflow={"wf-1": "#00ff00"},
        laser={"laser-1": "#0000ff"},
    )

    resolved = _resolve_color_set(context, "laser-1", "wf-1", "step-1")

    cut = resolved.get_lut("cut")
    assert float(cut[255][2]) > 0.9, "the laser color did not win"
    assert float(cut[255][0]) < 0.1, "the step color leaked through"
