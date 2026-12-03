"""
Tests for :mod:`rayforge.pipeline.intent_builder`.

These tests build a small :class:`~rayforge.core.doc.Doc` with a
single step (and two workpieces) and verify the keys, version tokens,
and the position-sensitive folding rule.
"""

import math
from unittest.mock import MagicMock

import numpy as np
import pytest
from raygeo.cnc.execution.specs import (
    AggregateGroup,
    AggregateInput,
    AggregateSpec,
    ComputePayload,
    EncodeSpec,
    MachineParams,
    MachineTransformSpec,
    Marker,
    RotaryMappingSpec,
)
from raygeo.geo import Geometry
from raygeo.ops.assembly import Assembler
from raygeo.ops.assembly.contour import ContourSpec
from raygeo.ops.axis import Axis
from raygeo.ops.convert import Encoder, GcodeSpec
from raygeo.ops.part import Part
from raygeo.pipeline.execute import execute_stages
from raygeo.pipeline.request import NodeRequest
from raygeo.pipeline.stage import StageSpec

from rayforge.core.workpiece import WorkPiece
from rayforge.machine.models.dialect.grbl import GRBL_DIALECT
from rayforge.machine.models.machine import Origin
from rayforge.machine.models.machine_panel import PanelOrientation
from rayforge.machine.models.rotary_module import RotaryMode, RotaryModule
from rayforge.pipeline.encode_inputs import dialect_to_spec
from rayforge.pipeline.intent.keys import (
    job_encode_key,
    job_key,
    job_machinexform_key,
)
from rayforge.pipeline.intent_builder import IntentBuilder
from tests.pipeline.intent.helpers import _make_doc, _TestStep


def test_machine_transform_node_present(
    contour_step_class, test_machine_and_config
):
    """The IntentBuilder emits a MachineTransformSpec node between the
    job aggregate and the encoder."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = WorkPiece(name="wp")
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine).build(doc)
    keys = [n.key for n in nodes]
    job_idx = keys.index(job_key())
    mx_idx = keys.index(job_machinexform_key())
    enc_idx = keys.index(job_encode_key())
    assert job_idx < mx_idx < enc_idx


def test_machine_transform_ignores_panel_rotation(isolated_machine):
    """The output stage is native: the panel rotation never reaches the
    encoder, because the document lives in WORLD space."""
    isolated_machine.set_axis_extents(400.0, 800.0)
    isolated_machine.set_panel_orientation(PanelOrientation.ROTATED_RIGHT)
    doc = _make_doc(_TestStep())

    spec = IntentBuilder(
        machine=isolated_machine
    )._build_machine_transform_stage(doc)

    assert spec.world_to_machine == [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def test_panel_rotation_keeps_machine_transform_token(
    contour_step_class, test_machine_and_config
):
    """Changing the panel orientation does not invalidate cached
    machine-space output."""
    machine, context = test_machine_and_config
    doc = _make_doc(
        contour_step_class.create(context, name="cut"),
        WorkPiece(name="wp"),
    )
    before = IntentBuilder(machine=machine).build(doc)

    machine.set_panel_orientation(PanelOrientation.ROTATED_LEFT)
    after = IntentBuilder(machine=machine).build(doc)

    before_token = next(
        node.version_token
        for node in before
        if node.key == job_machinexform_key()
    )
    after_token = next(
        node.version_token
        for node in after
        if node.key == job_machinexform_key()
    )
    assert before_token == after_token


def test_machine_transform_linearizes_curves(
    contour_step_class, test_machine_and_config
):
    """The machine-transform stage linearizes Bezier curves when the
    machine does not support curves."""
    machine, context = test_machine_and_config
    machine.set_supports_curves(False)
    step = contour_step_class.create(context, name="cut")

    geo = Geometry()
    geo.move_to(0.0, 0.0)
    geo.bezier_to(0.0, 10.0, 10.0, 0.0, 10.0, 10.0)
    geo.close_path()

    wp = WorkPiece(name="curve")
    wp._edited_boundaries = geo
    wp.set_size(50.0, 30.0)
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine, generation_id=1).build(doc)
    ek = job_encode_key()
    completed = []
    execute_stages(nodes, lambda n: completed.append(n))

    enc_result = next(c for c in completed if c.key == ek)
    assert enc_result.error is None, enc_result.error
    assert enc_result.output is not None
    gcode = enc_result.output.text
    assert "G5 " not in gcode
    cut_lines = [ln for ln in gcode.split("\n") if ln.startswith("G1")]
    assert len(cut_lines) > 0


def test_machine_transform_true_4th_axis_rotary():
    """TRUE_4TH_AXIS rotary mapping converts world-space Y to A-axis
    degrees.  A 10 mm Y movement at 25 mm diameter produces
    45.837 degrees."""
    part = Part.from_polygons(
        [(0, 0), (10, 0), (10, 10), (0, 10)], size_mm=(10, 10)
    )
    completed = _build_rotary_pipeline(
        part, 25.0, axis="A", mode="true_4th_axis"
    )

    enc = completed.get("enc")
    assert enc is not None
    assert enc.error is None, enc.error
    text = enc.output.text

    degrees = (10.0 / (25.0 * math.pi)) * 360.0
    formatted = f"{degrees:.3f}".rstrip("0").rstrip(".")
    assert f"A{formatted}" in text


def test_machine_transform_rotary_extra_axes(
    contour_step_class, test_machine_and_config
):
    """The machine transform stage stores rotary degree values in
    extra_axes for TRUE_4TH_AXIS mode."""
    machine, context = test_machine_and_config
    machine.hydrate()

    rm = RotaryModule()
    rm.set_mode(RotaryMode.TRUE_4TH_AXIS)
    rm.set_axis(Axis.A)
    machine.add_rotary_module(rm)

    step = contour_step_class.create(context, name="cut")
    geo = Geometry()
    geo.move_to(0.0, 0.0)
    geo.line_to(10.0, 10.0)
    geo.line_to(0.0, 10.0)
    geo.close_path()
    wp = WorkPiece(name="wp")
    wp._edited_boundaries = geo
    wp.set_size(50.0, 30.0)
    doc = _make_doc(step, wp)

    layer = doc.setups[0]
    layer.set_rotary_enabled(True)
    layer.set_rotary_diameter(25.0)
    layer.set_rotary_module_uid(rm.uid)

    nodes = IntentBuilder(machine=machine, generation_id=1).build(doc)
    completed = {}
    execute_stages(nodes, lambda n: completed.__setitem__(n.key, n))

    mx_node = completed.get(job_machinexform_key())
    assert mx_node is not None
    assert mx_node.error is None, mx_node.error
    assert mx_node.output is not None
    ops = mx_node.output.ops

    # At least one moving command should have A-axis extra_axes.
    found_a = False
    for i in range(ops.len()):
        ea = ops.extra_axes(i)
        if ea is not None:
            for axis in ea:
                if axis.name == "A":
                    found_a = True
                    assert abs(ea[axis]) > 0.0
    assert found_a, "expected A-axis extra_axes in machine transform output"


def _build_rotary_pipeline(
    part, diameter, axis="A", mode="true_4th_axis", mm_per_rotation=0.0
):
    """Helper: create a 4-node pipeline (compute → aggregate → mxform
    → encode) that feeds known geometry through the machine-transform
    stage with a rotary module and encodes the result."""
    cs = ContourSpec(
        cut_side="centerline",
        cut_order="inside_outside",
        offset_mm=0.0,
        overcut=0.0,
    )
    assembler = Assembler(cs)
    payload = ComputePayload(assembler=assembler)

    compute_node = NodeRequest(
        key="src",
        generation_id=1,
        stage=StageSpec.Compute(part=part, params=payload),
        version_token=0,
    )

    agg_spec = AggregateSpec(
        wrap_start=[Marker.JobStart(_tag=True)],
        groups=[
            AggregateGroup(
                start_markers=[Marker.LayerStart(uid="test", _tag=True)],
                inputs=[
                    AggregateInput(
                        source_key="src",
                        placement_matrix=[
                            [1, 0, 0, 0],
                            [0, 1, 0, 0],
                            [0, 0, 1, 0],
                            [0, 0, 0, 1],
                        ],
                    )
                ],
                end_markers=[Marker.LayerEnd(uid="test", _tag=True)],
            )
        ],
        wrap_end=[Marker.JobEnd(_tag=True)],
        machine=MachineParams(),
    )
    agg_node = NodeRequest(
        key="agg",
        generation_id=1,
        stage=StageSpec.Aggregate(spec=agg_spec),
        version_token=0,
    )

    rotary = RotaryMappingSpec(
        layer_uid="test",
        diameter=diameter,
        gear_ratio=1.0,
        reverse=False,
        axis_position_3d=[0, 0, 0],
        cylinder_dir=[1, 0, 0],
        rotary_axis=axis,
        replaced_axis=None if mode == "true_4th_axis" else axis,
        mm_per_rotation=mm_per_rotation,
    )

    mt_spec = MachineTransformSpec(
        source_key="agg",
        linearize_curves=False,
        world_to_machine=[
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        default_wcs_offset=[0, 0, 0],
        layer_wcs_offsets=[],
        reverse_z=False,
        rotary_mappings=[rotary],
    )
    mt_node = NodeRequest(
        key="mx",
        generation_id=1,
        stage=mt_spec,
        version_token=0,
    )

    mm = MagicMock()
    mm.gcode_precision = 3
    dialect_spec = dialect_to_spec(GRBL_DIALECT, mm)
    context_json = "{}"
    gcode_spec = GcodeSpec(dialect=dialect_spec, context_json=context_json)
    encoder = Encoder(gcode_spec)

    enc_node = NodeRequest(
        key="enc",
        generation_id=1,
        stage=EncodeSpec(source_key="mx", encoder=encoder),
        version_token=0,
    )

    completed = {}
    execute_stages(
        [compute_node, agg_node, mt_node, enc_node],
        lambda n: completed.__setitem__(n.key, n),
    )
    return completed


def test_machine_transform_rotary_replaces_y_for_axis_replacement(
    contour_step_class, test_machine_and_config
):
    """For AXIS_REPLACEMENT, the machine transform stage clears
    extra_axes and writes scaled-mu values into the endpoint Y."""
    machine, context = test_machine_and_config
    machine.hydrate()

    rm = RotaryModule()
    rm.set_mode(RotaryMode.AXIS_REPLACEMENT)
    rm.set_mm_per_rotation(100.0)
    rm.set_axis(Axis.A)
    machine.add_rotary_module(rm)

    step = contour_step_class.create(context, name="cut")
    geo = Geometry()
    geo.move_to(0.0, 0.0)
    geo.line_to(10.0, 10.0)
    geo.line_to(0.0, 10.0)
    geo.close_path()
    wp = WorkPiece(name="wp")
    wp._edited_boundaries = geo
    wp.set_size(50.0, 30.0)
    doc = _make_doc(step, wp)

    layer = doc.setups[0]
    layer.set_rotary_enabled(True)
    layer.set_rotary_diameter(25.0)
    layer.set_rotary_module_uid(rm.uid)

    nodes = IntentBuilder(machine=machine, generation_id=1).build(doc)
    completed = {}
    execute_stages(nodes, lambda n: completed.__setitem__(n.key, n))

    mx_node = completed.get(job_machinexform_key())
    assert mx_node is not None
    assert mx_node.error is None, mx_node.error
    assert mx_node.output is not None
    ops = mx_node.output.ops

    # For AXIS_REPLACEMENT, extra_axes should be cleared after
    # the downstream pass.  Each moving command's Y position is
    # the scaled-mu value.
    for i in range(ops.len()):
        ea = ops.extra_axes(i)
        if ea is not None:
            for axis in ea:
                assert axis.name not in ("A", "Y"), (
                    f"unexpected extra_axes after AXIS_REPLACEMENT: "
                    f"{axis.name}={ea[axis]}"
                )


def test_machine_transform_axis_replacement():
    """AXIS_REPLACEMENT converts world-space Y to scaled-mu.  A 10 mm
    Y movement at 25 mm diameter with 100 mu/rotation produces
    Y=12.732 in the G-code output."""
    part = Part.from_polygons(
        [(0, 0), (10, 0), (10, 10), (0, 10)], size_mm=(10, 10)
    )
    completed = _build_rotary_pipeline(
        part,
        25.0,
        axis="Y",
        mode="axis_replacement",
        mm_per_rotation=100.0,
    )

    enc = completed.get("enc")
    assert enc is not None
    assert enc.error is None, enc.error
    text = enc.output.text

    degrees = (10.0 / (25.0 * math.pi)) * 360.0
    scaled = degrees * 100.0 / 360.0
    formatted = f"{scaled:.3f}".rstrip("0").rstrip(".")
    assert f"Y{formatted}" in text


# ----------------------------------------------------------------------
# Machine transform E2E tests
# ----------------------------------------------------------------------


def _run_full_pipeline(machine, context, contour_step_class):
    """Build a doc with a 10×10 square workpiece, run the full
    IntentBuilder pipeline, and return the G-code text."""
    step = contour_step_class.create(context, name="cut")
    step.set_cut_speed(3000)
    step.set_power(0.5)

    geo = Geometry()
    geo.move_to(0.0, 0.0)
    geo.line_to(10.0, 0.0)
    geo.line_to(10.0, 10.0)
    geo.line_to(0.0, 10.0)
    geo.close_path()

    wp = WorkPiece(name="square")
    wp._edited_boundaries = geo
    wp.set_size(10.0, 10.0)
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine, generation_id=1).build(doc)
    completed = []
    execute_stages(nodes, lambda n: completed.append(n))

    ek = job_encode_key()
    enc = next(c for c in completed if c.key == ek)
    assert enc.error is None, enc.error
    assert enc.output is not None
    return enc.output.text


def _extract_cut_coords(gcode):
    """Return a list of (x, y) tuples from G0/G1 motion lines in the
    G-code, tracking the current position across lines.

    The first entry is the rapid-move starting position (G0), followed
    by each cut move (G1).
    """
    coords = []
    x = y = 0.0
    for line in gcode.split("\n"):
        line = line.split(";")[0].strip()
        if not (line.startswith(("G0", "G1"))):
            continue
        # Skip the final return-to-origin G0.
        if "Return to origin" in line:
            continue
        for token in line.split():
            if token.startswith("X"):
                x = float(token[1:])
            elif token.startswith("Y"):
                y = float(token[1:])
        coords.append((x, y))
    return coords


@pytest.mark.parametrize(
    "origin,expected_x,expected_y",
    [
        # 10×10 square workpiece at world (0,0).  With kerf offset the
        # actual cut starts at approximately (-4.5, -4.5) in world space.
        # Machine extents 200×150.
        (Origin.BOTTOM_LEFT, -4.5, -4.5),
        (Origin.TOP_LEFT, -4.5, 154.5),
        (Origin.TOP_RIGHT, 204.5, 154.5),
        (Origin.BOTTOM_RIGHT, 204.5, -4.5),
    ],
)
def test_machine_transform_origin_in_gcode(
    contour_step_class, test_machine_and_config, origin, expected_x, expected_y
):
    """The machine-transform stage flips coordinates according to the
    machine origin corner.  A square at world (0,0) should appear at
    the opposite corner for non-bottom-left origins."""
    machine, context = test_machine_and_config
    machine.set_origin(origin)

    gcode = _run_full_pipeline(machine, context, contour_step_class)
    coords = _extract_cut_coords(gcode)
    assert len(coords) >= 4

    # coords[0] is the G0 rapid to the first corner of the square.
    assert coords[0][0] == pytest.approx(expected_x, abs=0.1)
    assert coords[0][1] == pytest.approx(expected_y, abs=0.1)


def test_machine_transform_wcs_offset_in_gcode(
    contour_step_class, test_machine_and_config
):
    """The machine-transform stage subtracts the active WCS offset from
    the G-code coordinates."""
    machine, context = test_machine_and_config
    machine.set_origin(Origin.BOTTOM_LEFT)
    machine.set_active_wcs("G54")
    machine.update_wcs_offset("G54", (50.0, 30.0, 0.0))

    gcode = _run_full_pipeline(machine, context, contour_step_class)
    coords = _extract_cut_coords(gcode)
    assert len(coords) >= 4

    # G0 rapid to first corner: world (-4.5, -4.5) minus WCS (50, 30)
    # = (-54.5, -34.5).
    assert coords[0][0] == pytest.approx(-54.5, abs=0.1)
    assert coords[0][1] == pytest.approx(-34.5, abs=0.1)

    # First G1 cut: world (95.5, -4.5) minus WCS (50, 30) = (45.5, -34.5).
    assert coords[1][0] == pytest.approx(45.5, abs=0.1)


@pytest.mark.parametrize("origin", list(Origin))
@pytest.mark.parametrize("reverse_x", [False, True])
@pytest.mark.parametrize("reverse_y", [False, True])
def test_machine_transform_wcs_with_axis_reversal(
    contour_step_class,
    test_machine_and_config,
    origin,
    reverse_x,
    reverse_y,
):
    """WCS offset must be subtracted in machine space (after w2m), not
    in world space (before w2m).

    A 10x10 square at world (0,0) is zeroed at world (10,20) via WCS.
    The G-code for the first corner must equal the machine-space
    distance from the WCS origin to that corner — regardless of origin
    corner or axis reversal settings.
    """
    machine, context = test_machine_and_config
    machine.set_axis_extents(200, 150)
    machine.set_origin(origin)
    machine.set_reverse_x_axis(reverse_x)
    machine.set_reverse_y_axis(reverse_y)
    machine.set_active_wcs("G54")

    # WCS zeroed at world (10, 20): stores the machine coordinate.
    space = machine.get_coordinate_space()
    wcs_machine = space.world_point_to_machine(10.0, 20.0)
    machine.update_wcs_offset("G54", (wcs_machine[0], wcs_machine[1], 0.0))

    gcode = _run_full_pipeline(machine, context, contour_step_class)
    coords = _extract_cut_coords(gcode)
    assert len(coords) >= 4

    # Independently compute expected G-code for the first corner
    # (world point after kerf offset ≈ (-4.5, -4.5)).
    w2m = space.get_world_to_machine_matrix()
    cmd = space.get_command_offset(
        wcs_offset=(wcs_machine[0], wcs_machine[1], 0.0),
        wcs_is_workarea_origin=False,
    )
    # The kerf offset shifts the first point to approximately (-4.5, -4.5)
    first_world = np.array([-4.5, -4.5, 0.0, 1.0])
    first_machine = w2m @ first_world
    expected_x = first_machine[0] - cmd[0]
    expected_y = first_machine[1] - cmd[1]

    assert coords[0][0] == pytest.approx(expected_x, abs=0.5)
    assert coords[0][1] == pytest.approx(expected_y, abs=0.5)


@pytest.mark.parametrize(
    "orientation",
    [
        PanelOrientation.ROTATED_RIGHT,
        PanelOrientation.ROTATED_LEFT,
    ],
)
def test_panel_rotation_does_not_change_gcode(
    contour_step_class,
    test_machine_and_config,
    orientation,
):
    """The panel rotation is display-only: it never reaches G-code."""
    machine, context = test_machine_and_config
    machine.set_origin(Origin.BOTTOM_LEFT)

    native_gcode = _run_full_pipeline(machine, context, contour_step_class)
    native_coords = _extract_cut_coords(native_gcode)

    machine.set_panel_orientation(orientation)
    rotated_gcode = _run_full_pipeline(machine, context, contour_step_class)
    rotated_coords = _extract_cut_coords(rotated_gcode)

    assert len(native_coords) >= 4
    assert rotated_coords == native_coords
